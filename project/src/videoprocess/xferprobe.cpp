#include "src/videoprocess/xferprobe.h"
#include "src/main/apicheck.h"

#include <QDebug>
#include <QString>
#include <algorithm>

#include "nvcomp/native/bitcomp.h"   // 3rdparty/nvcomp
#include "nvcomp/ans.h"

// cuda_kernels/xfer_compress.cu
extern "C" cudaError_t xfer_rgb_pack(const uint8_t* src, size_t pitch, int w, int h, int bps, int mode,
                                     uint8_t* dst, cudaStream_t st);

namespace {
constexpr size_t kChunk = 64 * 1024;   // XferCodec と同じ
const char* const kModeName[XferProbe::kModes] = { "R・G・B そのまま", "G・R−G・B−G ＋ 左との差" };
const char* const kAlgoName[XferProbe::kAlgos] = { "Bitcomp", "ANS" };

nvcompBatchedANSCompressOpts_t ansOpts()
{
    nvcompBatchedANSCompressOpts_t o = nvcompBatchedANSCompressDefaultOpts;
    o.data_type = NVCOMP_TYPE_UCHAR;
    return o;
}
} // namespace

bool XferProbe::init(int dev, Gpu& g)
{
    total_ = size_t(w_) * h_ * 3 * bps_;
    nChunks_ = int((total_ + kChunk - 1) / kChunk);
    bool ok = true;
    auto ck = [&](cudaError_t e) { if (e != cudaSuccess) ok = false; };
    ck(cudaSetDevice(dev));
    ck(cudaMalloc(&g.tight, total_));
    // Bitcomp（XferCodec と同じ: 全体を 1 本で）
    bitcompHandle_t h = nullptr;
    if (bitcompCreatePlan(&h, total_, bps_ == 2 ? BITCOMP_UNSIGNED_16BIT : BITCOMP_UNSIGNED_8BIT,
                          BITCOMP_LOSSLESS, BITCOMP_DEFAULT_ALGO) != BITCOMP_SUCCESS) ok = false;
    g.bcPlan = h;
    ck(cudaMalloc(&g.bcOut, bitcompMaxBuflen(total_)));
    ck(cudaMalloc(&g.bcSize, sizeof(size_t)));
    // ANS（バッチ。64KB チャンク）
    size_t maxc = 0, temp = 0;
    if (nvcompBatchedANSCompressGetMaxOutputChunkSize(kChunk, ansOpts(), &maxc) != nvcompSuccess
        || nvcompBatchedANSCompressGetTempSize(nChunks_, kChunk, ansOpts(), &temp, total_, 0) != nvcompSuccess) ok = false;
    maxc = (maxc + 15) & ~size_t(15);
    g.tempBytes = temp;
    ck(cudaMalloc(&g.inPtrs, sizeof(void*) * nChunks_));
    ck(cudaMalloc(&g.inBytes, sizeof(size_t) * nChunks_));
    ck(cudaMalloc(&g.outPtrs, sizeof(void*) * nChunks_));
    ck(cudaMalloc(&g.outBuf, maxc * nChunks_));
    ck(cudaMalloc(&g.outBytes, sizeof(size_t) * nChunks_));
    ck(cudaMalloc(&g.statuses, sizeof(int) * nChunks_));
    if (temp) ck(cudaMalloc(&g.temp, temp));
    if (ok) {
        std::vector<void*> in(nChunks_), out(nChunks_);
        std::vector<size_t> bytes(nChunks_);
        for (int i = 0; i < nChunks_; i++) {
            in[i] = g.tight + size_t(i) * kChunk;
            out[i] = g.outBuf + size_t(i) * maxc;
            bytes[i] = std::min(kChunk, total_ - size_t(i) * kChunk);
        }
        ck(cudaMemcpy(g.inPtrs, in.data(), sizeof(void*) * nChunks_, cudaMemcpyHostToDevice));
        ck(cudaMemcpy(g.outPtrs, out.data(), sizeof(void*) * nChunks_, cudaMemcpyHostToDevice));
        ck(cudaMemcpy(g.inBytes, bytes.data(), sizeof(size_t) * nChunks_, cudaMemcpyHostToDevice));
    }
    for (auto& m : g.ev) for (auto& a : m) for (cudaEvent_t& e : a) ck(cudaEventCreate(&e));
    ck(cudaEventCreateWithFlags(&g.done, cudaEventDisableTiming));
    if (!hBytes_) ck(cudaHostAlloc((void**)&hBytes_, sizeof(size_t) * kModes * kAlgos * nChunks_, cudaHostAllocPortable));
    if (!ok) qWarning() << "[probe] GPU" << dev << "の測る準備に失敗";
    g.ready = ok;
    return ok;
}

bool XferProbe::measure(int dev, cudaStream_t s, const void* src, size_t pitch)
{
    if (w_ <= 0 || pendingDev_ >= 0) return false;
    auto it = gpus_.find(dev);
    if (it == gpus_.end()) {
        Gpu g;
        const bool ok = init(dev, g);
        it = gpus_.emplace(dev, g).first;
        if (!ok) return false;
        CUDA_OK(cudaSetDevice(dev));
    }
    Gpu& g = it->second;
    if (!g.ready) return false;
    bool ok = bitcompSetStream(static_cast<bitcompHandle_t>(g.bcPlan), s) == BITCOMP_SUCCESS;
    for (int m = 0; m < kModes && ok; m++) {
        ok = xfer_rgb_pack(static_cast<const uint8_t*>(src), pitch, w_, h_, bps_, m, g.tight, s) == cudaSuccess;
        // Bitcomp
        ok = ok && CUDA_OK(cudaEventRecord(g.ev[m][0][0], s))
                && bitcompCompressLossless(static_cast<bitcompHandle_t>(g.bcPlan), g.tight, g.bcOut) == BITCOMP_SUCCESS
                && bitcompGetCompressedSizeAsync(g.bcOut, g.bcSize, s) == BITCOMP_SUCCESS
                && CUDA_OK(cudaEventRecord(g.ev[m][0][1], s))
                && CUDA_OK(cudaMemcpyAsync(hBytes_ + (m * kAlgos + 0) * nChunks_, g.bcSize, sizeof(size_t),
                                           cudaMemcpyDeviceToHost, s));
        // ANS
        ok = ok && CUDA_OK(cudaEventRecord(g.ev[m][1][0], s))
                && nvcompBatchedANSCompressAsync(g.inPtrs, g.inBytes, kChunk, nChunks_, g.temp, g.tempBytes,
                                                 g.outPtrs, g.outBytes, ansOpts(), (nvcompStatus_t*)g.statuses, s) == nvcompSuccess
                && CUDA_OK(cudaEventRecord(g.ev[m][1][1], s))
                && CUDA_OK(cudaMemcpyAsync(hBytes_ + (m * kAlgos + 1) * nChunks_, g.outBytes, sizeof(size_t) * nChunks_,
                                           cudaMemcpyDeviceToHost, s));
    }
    ok = ok && CUDA_OK(cudaEventRecord(g.done, s));
    if (ok) pendingDev_ = dev;
    return ok;
}

void XferProbe::collect()
{
    if (pendingDev_ < 0) return;
    Gpu& g = gpus_[pendingDev_];
    pendingDev_ = -1;
    if (!CUDA_OK(cudaEventSynchronize(g.done))) return;
    for (int m = 0; m < kModes; m++) {
        for (int a = 0; a < kAlgos; a++) {
            const size_t* b = hBytes_ + (m * kAlgos + a) * nChunks_;
            double bytes = 0;
            if (a == 0) bytes = double(b[0]);
            else for (int i = 0; i < nChunks_; i++) bytes += double(b[i]);
            float ms = 0;
            if (cudaEventElapsedTime(&ms, g.ev[m][a][0], g.ev[m][a][1]) != cudaSuccess) { cudaGetLastError(); ms = 0; }
            sumBytes_[m][a] += bytes;
            sumMs_[m][a] += ms;
        }
    }
    if (++count_ % 120 != 0) return;
    // まとめ: 1 本あたりの平均。元 = 3 面（RGB）の大きさ。NV12 = 同じタイルの NV12 / P010 の大きさ（今送っているもの）
    const double raw = double(total_), nv12 = double(w_) * h_ * 1.5 * bps_;
    qInfo().noquote() << QString("[probe] 処理後の RGB（%1、タイル %2x%3）を %4 本測った。1 本の元 %5 MB（NV12 なら %6 MB）")
                             .arg(bps_ == 2 ? "RGBA16 の 16bit" : "RGBA8").arg(w_).arg(h_).arg(count_)
                             .arg(raw / 1e6, 0, 'f', 1).arg(nv12 / 1e6, 0, 'f', 1);
    for (int m = 0; m < kModes; m++)
        for (int a = 0; a < kAlgos; a++) {
            const double b = sumBytes_[m][a] / count_, ms = sumMs_[m][a] / count_;
            qInfo().noquote() << QString("[probe]   %1・%2: %3 MB（元の 1/%4・NV12 の %5 倍）、圧縮 %6 ms（%7 GB/s）")
                                     .arg(QString::fromUtf8(kModeName[m]), QString::fromUtf8(kAlgoName[a]))
                                     .arg(b / 1e6, 0, 'f', 2).arg(b > 0 ? raw / b : 0, 0, 'f', 2).arg(b / nv12, 0, 'f', 2)
                                     .arg(ms, 0, 'f', 2).arg(ms > 0 ? raw / (ms * 1e6) : 0, 0, 'f', 1);
        }
}

void XferProbe::freeGpu(int dev, Gpu& g)
{
    if (cudaSetDevice(dev) != cudaSuccess) { cudaGetLastError(); return; }
    cudaDeviceSynchronize();
    if (g.bcPlan) bitcompDestroyPlan(static_cast<bitcompHandle_t>(g.bcPlan));
    for (void* p : { (void*)g.tight, (void*)g.bcOut, (void*)g.bcSize, (void*)g.inPtrs, (void*)g.inBytes, (void*)g.outPtrs,
                     (void*)g.outBuf, (void*)g.outBytes, (void*)g.statuses, g.temp })
        if (p) cudaFree(p);
    for (auto& m : g.ev) for (auto& a : m) for (cudaEvent_t e : a) if (e) cudaEventDestroy(e);
    if (g.done) cudaEventDestroy(g.done);
    g = Gpu{};
}

void XferProbe::release()
{
    int cur = -1;
    if (cudaGetDevice(&cur) != cudaSuccess) { cudaGetLastError(); cur = -1; }
    for (auto& [d, g] : gpus_) freeGpu(d, g);
    gpus_.clear();
    if (hBytes_) { cudaFreeHost(hBytes_); hBytes_ = nullptr; }
    pendingDev_ = -1;
    if (cur >= 0) cudaSetDevice(cur);
}
