// ==============================================================
// bench32k xfer: GPU 間の転送の圧縮で、NV12 と RGB でどれだけ大きさが違うか（README.md の予定 2「3-0 計測」）
//   今の転送（DECODE_CORE.md 8.5）は デコード後の NV12 を「行の中で左との差 → ジグザグ」にしてから nvCOMP で縮める。
//   各 GPU で画像処理してから送る案では、処理後の RGB を送ることになる。同じ実際の 16K のコマで比べる。
//   形（どれも詰めた並び。RGB は BT.709 の limited で NV12 から作る。処理は点の処理なので中身の性質はほぼ同じ）:
//     NV12      : そのまま（1 画素 1.5 バイト）
//     NV12 diff : 今の転送と同じ（Y は 1 つ左、UV は 2 つ左との差）
//     RGBA      : そのまま（4 バイト）
//     RGBA diff : 1 つ左の画素との差（チャンネルごと）
//     RGB diff  : A を送らない（3 バイト）、1 つ左の画素との差
//     GRB diff  : G・R-G・B-G の 3 枚に分けて（色の差は 256 で巡回、可逆）、それぞれ 1 つ左との差
//   縮め方: Bitcomp（ネイティブ、全体を 1 本）・ANS・Cascaded（どちらも 64KB のチャンク）。本体の xfer_codec.cpp と同じ呼び方
//   出すもの: 圧縮後の大きさ、NV12 そのままに対する割合、圧縮・展開の時間、16K 120p で 3 台から送るときの量（GB/s）、展開して元と一致するか
// ==============================================================

#include "bench_common.cuh"

#include "nvcomp/cascaded.h"   // 3rdparty/nvcomp
#include "nvcomp/native/bitcomp.h"
#include "nvcomp/ans.h"

#include <algorithm>
#include <vector>

namespace {

constexpr size_t kChunk = 64 * 1024;
constexpr int kRuns = 5;

__device__ __forceinline__ uint8_t zz8(int d)   // 差（256 で巡回）を 0,-1,1,-2.. → 0,1,2,3.. に
{
    const int s = int(int8_t(uint8_t(d)));
    return uint8_t(((s << 1) ^ (s >> 7)) & 0xff);
}

__device__ __forceinline__ uchar3 rgbAt(const uint8_t* f, int w, int h, int x, int y)
{
    const int Y = f[size_t(y) * w + x];
    const uint8_t* uv = f + size_t(w) * h + size_t(y / 2) * w + (x & ~1);
    const float yy = 1.164f * (Y - 16), u = float(uv[0] - 128), v = float(uv[1] - 128);
    auto c = [](float t) { return (unsigned char)fminf(fmaxf(t + 0.5f, 0.f), 255.f); };
    return make_uchar3(c(yy + 1.793f * v), c(yy - 0.213f * u - 0.533f * v), c(yy + 2.112f * u));
}

// NV12 の差（今の転送と同じ）。row < h は Y（1 つ左）、それより下は UV（2 つ左）
__global__ void nv12Diff(const uint8_t* f, uint8_t* out, int w, int h)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y;
    if (x >= w || row >= h + h / 2) return;
    const int lag = row < h ? 1 : 2;
    const uint8_t* r = f + size_t(row) * w;
    out[size_t(row) * w + x] = zz8(int(r[x]) - (x >= lag ? int(r[x - lag]) : 0));
}

// RGB の形（form: 2 = RGBA、3 = RGBA diff、4 = RGB diff、5 = GRB diff）
__global__ void makeRgb(const uint8_t* f, uint8_t* out, int w, int h, int form)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y;
    if (x >= w || y >= h) return;
    const size_t i = size_t(y) * w + x;
    const uchar3 p = rgbAt(f, w, h, x, y);
    const uchar3 q = x > 0 ? rgbAt(f, w, h, x - 1, y) : make_uchar3(0, 0, 0);
    switch (form) {
    case 2: out[i * 4 + 0] = p.x; out[i * 4 + 1] = p.y; out[i * 4 + 2] = p.z; out[i * 4 + 3] = 255; break;
    case 3:
        out[i * 4 + 0] = zz8(p.x - q.x); out[i * 4 + 1] = zz8(p.y - q.y); out[i * 4 + 2] = zz8(p.z - q.z);
        out[i * 4 + 3] = x > 0 ? 0 : zz8(255);
        break;
    case 4: out[i * 3 + 0] = zz8(p.x - q.x); out[i * 3 + 1] = zz8(p.y - q.y); out[i * 3 + 2] = zz8(p.z - q.z); break;
    case 5: {
        const size_t n = size_t(w) * h;
        const int pg = p.y, pr = (p.x - p.y) & 255, pb = (p.z - p.y) & 255;
        const int qg = q.y, qr = (q.x - q.y) & 255, qb = (q.z - q.y) & 255;
        out[i]         = zz8(pg - (x > 0 ? qg : 0));
        out[n + i]     = zz8(pr - (x > 0 ? qr : 0));
        out[2 * n + i] = zz8(pb - (x > 0 ? qb : 0));
        break;
    }
    default: break;
    }
}

__global__ void countDiff(const uint8_t* a, const uint8_t* b, size_t n, unsigned long long* bad)
{
    unsigned long long local = 0;
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
        local += a[i] != b[i];
    if (local) atomicAdd(bad, local);
}

struct Result { bool ok = false; size_t comp = 0; float cms = 0, dms = 0; bool same = false; };

template <typename F>
float timeAvg(F f)
{
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    f();   // 温める
    cudaEventRecord(a);
    for (int i = 0; i < kRuns; ++i) f();
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a); cudaEventDestroy(b);
    return ms / kRuns;
}

bool same(const uint8_t* a, const uint8_t* b, size_t n)
{
    unsigned long long* d = nullptr;
    CK(cudaMalloc(&d, sizeof(*d)));
    CK(cudaMemset(d, 0, sizeof(*d)));
    countDiff<<<1024, 256>>>(a, b, n, d);
    unsigned long long h = 1;
    CK(cudaMemcpy(&h, d, sizeof(h), cudaMemcpyDeviceToHost));
    cudaFree(d);
    return h == 0;
}

bool runBitcomp(const uint8_t* in, size_t bytes, uint8_t* dec, Result& r)
{
    bitcompHandle_t h = nullptr;
    if (bitcompCreatePlan(&h, bytes, BITCOMP_UNSIGNED_8BIT, BITCOMP_LOSSLESS, BITCOMP_DEFAULT_ALGO) != BITCOMP_SUCCESS) {
        std::printf("  bitcompCreatePlan failed\n");
        return false;
    }
    void* out = nullptr;
    size_t* dSize = nullptr;
    bool ok = cudaMalloc(&out, bitcompMaxBuflen(bytes)) == cudaSuccess && cudaMalloc(&dSize, sizeof(size_t)) == cudaSuccess;
    if (ok) {
        r.cms = timeAvg([&] { bitcompCompressLossless(h, in, out); });
        ok = bitcompGetCompressedSizeAsync(out, dSize, 0) == BITCOMP_SUCCESS
          && cudaMemcpy(&r.comp, dSize, sizeof(size_t), cudaMemcpyDeviceToHost) == cudaSuccess;
    }
    if (ok) {
        r.dms = timeAvg([&] { bitcompUncompress(h, out, dec); });
        ok = cudaDeviceSynchronize() == cudaSuccess;
        r.same = ok && same(in, dec, bytes);
    }
    if (out) cudaFree(out);
    if (dSize) cudaFree(dSize);
    bitcompDestroyPlan(h);
    r.ok = ok;
    return ok;
}

nvcompBatchedCascadedCompressOpts_t cascadedOpts()
{
    nvcompBatchedCascadedCompressOpts_t o = nvcompBatchedCascadedCompressDefaultOpts;
    o.common_opts.data_type = NVCOMP_TYPE_UCHAR;
    return o;
}
nvcompBatchedCascadedDecompressOpts_t cascadedDOpts()
{
    nvcompBatchedCascadedDecompressOpts_t o = nvcompBatchedCascadedDecompressDefaultOpts;
    o.common_opts = cascadedOpts().common_opts;
    return o;
}
nvcompBatchedANSCompressOpts_t ansOpts()
{
    nvcompBatchedANSCompressOpts_t o = nvcompBatchedANSCompressDefaultOpts;
    o.data_type = NVCOMP_TYPE_UCHAR;
    return o;
}

// ANS・Cascaded（バッチ API。64KB のチャンク）
bool runBatched(bool ans, const uint8_t* in, size_t bytes, uint8_t* dec, Result& r)
{
    const int n = int((bytes + kChunk - 1) / kChunk);
    size_t maxc = 0, ctemp = 0, dtemp = 0;
    nvcompStatus_t st;
    if (ans) {
        st = nvcompBatchedANSCompressGetMaxOutputChunkSize(kChunk, ansOpts(), &maxc);
        if (st == nvcompSuccess) st = nvcompBatchedANSCompressGetTempSize(n, kChunk, ansOpts(), &ctemp, bytes, 0);
        if (st == nvcompSuccess) st = nvcompBatchedANSDecompressGetTempSize(n, kChunk, nvcompBatchedANSDecompressDefaultOpts, &dtemp, bytes, 0);
    } else {
        st = nvcompBatchedCascadedCompressGetMaxOutputChunkSize(kChunk, cascadedOpts(), &maxc);
        if (st == nvcompSuccess) st = nvcompBatchedCascadedCompressGetTempSize(n, kChunk, cascadedOpts(), &ctemp, bytes, 0);
        if (st == nvcompSuccess) st = nvcompBatchedCascadedDecompressGetTempSize(n, kChunk, cascadedDOpts(), &dtemp, bytes, 0);
    }
    if (st != nvcompSuccess) { std::printf("  nvCOMP setup failed %d\n", int(st)); return false; }
    maxc = (maxc + 15) & ~size_t(15);

    std::vector<const void*> hIn(n);
    std::vector<void*> hOut(n), hDec(n);
    std::vector<size_t> hInBytes(n);
    uint8_t* outBuf = nullptr;
    void* ctmp = nullptr;
    void* dtmp = nullptr;
    void** dIn = nullptr;
    void** dOut = nullptr;
    void** dDec = nullptr;
    size_t* dInBytes = nullptr;
    size_t* dOutBytes = nullptr;
    size_t* dDecBytes = nullptr;
    nvcompStatus_t* dStatus = nullptr;
    bool ok = cudaMalloc(&outBuf, maxc * n) == cudaSuccess
           && cudaMalloc(&ctmp, std::max<size_t>(ctemp, 1)) == cudaSuccess
           && cudaMalloc(&dtmp, std::max<size_t>(dtemp, 1)) == cudaSuccess
           && cudaMalloc(&dIn, sizeof(void*) * n) == cudaSuccess
           && cudaMalloc(&dOut, sizeof(void*) * n) == cudaSuccess
           && cudaMalloc(&dDec, sizeof(void*) * n) == cudaSuccess
           && cudaMalloc(&dInBytes, sizeof(size_t) * n) == cudaSuccess
           && cudaMalloc(&dOutBytes, sizeof(size_t) * n) == cudaSuccess
           && cudaMalloc(&dDecBytes, sizeof(size_t) * n) == cudaSuccess
           && cudaMalloc(&dStatus, sizeof(nvcompStatus_t) * n) == cudaSuccess;
    if (ok) {
        for (int i = 0; i < n; ++i) {
            hIn[i] = in + size_t(i) * kChunk;
            hOut[i] = outBuf + size_t(i) * maxc;
            hDec[i] = dec + size_t(i) * kChunk;
            hInBytes[i] = std::min(kChunk, bytes - size_t(i) * kChunk);
        }
        ok = cudaMemcpy(dIn, hIn.data(), sizeof(void*) * n, cudaMemcpyHostToDevice) == cudaSuccess
          && cudaMemcpy(dOut, hOut.data(), sizeof(void*) * n, cudaMemcpyHostToDevice) == cudaSuccess
          && cudaMemcpy(dDec, hDec.data(), sizeof(void*) * n, cudaMemcpyHostToDevice) == cudaSuccess
          && cudaMemcpy(dInBytes, hInBytes.data(), sizeof(size_t) * n, cudaMemcpyHostToDevice) == cudaSuccess;
    }
    if (ok) {
        r.cms = timeAvg([&] {
            if (ans) nvcompBatchedANSCompressAsync(dIn, dInBytes, kChunk, n, ctmp, ctemp, dOut, dOutBytes, ansOpts(), dStatus, 0);
            else     nvcompBatchedCascadedCompressAsync(dIn, dInBytes, kChunk, n, ctmp, ctemp, dOut, dOutBytes, cascadedOpts(), dStatus, 0);
        });
        std::vector<size_t> sizes(n);
        ok = cudaMemcpy(sizes.data(), dOutBytes, sizeof(size_t) * n, cudaMemcpyDeviceToHost) == cudaSuccess;
        r.comp = 0;
        for (size_t v : sizes) r.comp += v;
    }
    if (ok) {
        r.dms = timeAvg([&] {
            if (ans) nvcompBatchedANSDecompressAsync(dOut, dOutBytes, dInBytes, dDecBytes, n, dtmp, dtemp, dDec,
                                                     nvcompBatchedANSDecompressDefaultOpts, dStatus, 0);
            else     nvcompBatchedCascadedDecompressAsync(dOut, dOutBytes, dInBytes, dDecBytes, n, dtmp, dtemp, dDec,
                                                          cascadedDOpts(), dStatus, 0);
        });
        ok = cudaDeviceSynchronize() == cudaSuccess;
        r.same = ok && same(in, dec, bytes);
    }
    for (void* p : { (void*)outBuf, ctmp, dtmp, (void*)dIn, (void*)dOut, (void*)dDec, (void*)dInBytes, (void*)dOutBytes,
                     (void*)dDecBytes, (void*)dStatus })
        if (p) cudaFree(p);
    r.ok = ok;
    return ok;
}

} // namespace

bool runXfer(int gpu, const std::string& dir)
{
    CK(cudaSetDevice(gpu));
    cudaDeviceProp p{};
    CK(cudaGetDeviceProperties(&p, gpu));
    uint8_t* frame = nullptr;
    if (!loadFrame(dir, frame)) return false;
    const int w = kFrameW, h = kFrameH;
    const size_t px = size_t(w) * h;
    const size_t nv12 = px * 3 / 2;

    struct Form { const char* name; size_t bytes; };
    const Form forms[] = {
        { "NV12",      nv12 },   { "NV12 diff", nv12 },
        { "RGBA",      px * 4 }, { "RGBA diff", px * 4 },
        { "RGB diff",  px * 3 }, { "GRB diff",  px * 3 },
    };
    uint8_t* buf = nullptr;
    uint8_t* dec = nullptr;
    CK(cudaMalloc(&buf, px * 4));
    CK(cudaMalloc(&dec, px * 4 + kChunk));

    std::printf("== Transfer compression (CUDA device %d: %s, real 16K frame %dx%d 8bit; time = average of %d runs for the whole frame;\n"
                "   GB/s = compressed size x 120 fps x 3/4 (3 of 4 GPUs send their share to the display GPU))\n",
                gpu, p.name, w, h, kRuns);
    std::printf("%-10s %-9s %9s %9s %7s %8s %8s %7s %s\n", "form", "algo", "raw MB", "comp MB", "vsNV12", "comp ms", "dec ms", "GB/s", "check");
    std::vector<std::string> csv;
    for (int fi = 0; fi < 6; ++fi) {
        const Form& f = forms[fi];
        // 形を作る
        if (fi == 0) {
            CK(cudaMemcpy(buf, frame, nv12, cudaMemcpyDeviceToDevice));
        } else if (fi == 1) {
            nv12Diff<<<dim3((w + 255) / 256, h + h / 2), 256>>>(frame, buf, w, h);
        } else {
            makeRgb<<<dim3((w + 255) / 256, h), 256>>>(frame, buf, w, h, fi);
        }
        CK(cudaDeviceSynchronize());
        for (int a = 0; a < 3; ++a) {
            const char* algo = a == 0 ? "Bitcomp" : a == 1 ? "ANS" : "Cascaded";
            Result r;
            const bool ok = a == 0 ? runBitcomp(buf, f.bytes, dec, r) : runBatched(a == 1, buf, f.bytes, dec, r);
            cudaGetLastError();
            if (!ok) { std::printf("%-10s %-9s  (failed)\n", f.name, algo); continue; }
            const double gbs = double(r.comp) * 120.0 * 0.75 / 1e9;
            std::printf("%-10s %-9s %9.1f %9.1f %6.2fx %8.2f %8.2f %7.1f %s\n", f.name, algo, f.bytes / 1e6, r.comp / 1e6,
                        double(r.comp) / double(nv12), r.cms, r.dms, gbs, r.same ? "ok" : "MISMATCH");
            char line[256];
            std::snprintf(line, sizeof(line), "csv,%s,%s,%zu,%zu,%.3f,%.3f,%s", f.name, algo, f.bytes, r.comp, r.cms, r.dms, r.same ? "ok" : "mismatch");
            csv.push_back(line);
        }
    }
    std::printf("csv,form,algo,raw_bytes,comp_bytes,comp_ms,dec_ms,check\n");
    for (auto& l : csv) std::printf("%s\n", l.c_str());
    cudaFree(buf); cudaFree(dec); cudaFree(frame);
    return true;
}
