// ==============================================================
// CUDA_ImageProcess の処理パス（並び・パスの間のバッファ・トーンカーブの表・GL 版との比べ）
//   カーネルの起動は cuda_imageprocess.cpp の proc_color / proc_convolve / proc_sobel / proc_copy / proc_diff、
//   カーネルは cuda_kernels/proc_filters.cu。使う VideoEngine の流れは docs/IMG_PROCESS_CORE.md 5.5
// ==============================================================
#include "src/imageprocess/cuda_imageprocess.h"
#include "src/main/apicheck.h"

#include <QDebug>
#include <QStringList>
#include <algorithm>
#include <cstring>

namespace {
// 係数が来ていないとき（FilterTaps::size = 0）のシェーダの固定 7×7（Widgets 版と同じ）
const float kGaussian7[49] = {
    0.00000067f, 0.00002292f, 0.00019117f, 0.00038771f, 0.00019117f, 0.00002292f, 0.00000067f,
    0.00002292f, 0.00078634f, 0.00655965f, 0.01331511f, 0.00655965f, 0.00078634f, 0.00002292f,
    0.00019117f, 0.00655965f, 0.05472157f, 0.11110793f, 0.05472157f, 0.00655965f, 0.00019117f,
    0.00038771f, 0.01331511f, 0.11110793f, 0.22508352f, 0.11110793f, 0.01331511f, 0.00038771f,
    0.00019117f, 0.00655965f, 0.05472157f, 0.11110793f, 0.05472157f, 0.00655965f, 0.00019117f,
    0.00002292f, 0.00078634f, 0.00655965f, 0.01331511f, 0.00655965f, 0.00078634f, 0.00002292f,
    0.00000067f, 0.00002292f, 0.00019117f, 0.00038771f, 0.00019117f, 0.00002292f, 0.00000067f,
};

// 係数 → 畳み込みの引数。シャープ化は係数が来ているときだけ（シェーダも u_radius > 0 のときだけ）
procgpu::ConvArgs convArgs(const FilterTaps& t, bool gaussian, bool sharpen, float amount)
{
    procgpu::ConvArgs a{};
    if (t.size > 0) {
        a.radius = std::clamp(t.size / 2, 1, 4);
        const int n = 2 * a.radius + 1;
        std::copy(t.k, t.k + n * n, a.k);
        a.sharpen = sharpen ? 1 : 0;
        a.amount  = amount;
    } else {
        a.radius = 3;
        for (int i = 0; i < 49; ++i) a.k[i] = gaussian ? kGaussian7[i] : 1.0f / 49.0f;
    }
    return a;
}
} // namespace

void CUDA_ImageProcess::proc_release()
{
    for (ProcBuf& b : procBuf_) {
        if (b.ptr) CUDA_OK(cudaFree(b.ptr));
        b = ProcBuf{};
    }
    procBufW_ = procBufH_ = 0;
    if (procCurve_) CUDA_OK(cudaFree(procCurve_));
    procCurve_ = nullptr;
    procCurveSerial_ = ~0ull;
}

void CUDA_ImageProcess::proc_free_compare()
{
    for (ProcCmp& c : procCmp_) {
        if (c.dev)  cudaFree(c.dev);
        if (c.host) cudaFreeHost(c.host);
        if (c.done) cudaEventDestroy(c.done);
        c = ProcCmp{};
    }
    procCmpReady_ = false;
}

procgpu::Image CUDA_ImageProcess::proc_buf_image(int i) const
{
    procgpu::Image im;
    im.ptr   = procBuf_[i].ptr;
    im.pitch = procBuf_[i].pitch;
    return im;
}

QString CUDA_ImageProcess::proc_pass_names(const ProcParams& p)
{
    QStringList n;
    if (p.colorPass())   n << "color";
    if (p.gaussianOn)    n << (p.gaussianMode == 1 ? "sharpen" : "gaussian");
    if (p.sobelOn)       n << (p.sobelMode == 2 ? "peaking" : "sobel");
    if (p.averagingOn)   n << "averaging";
    return n.isEmpty() ? QStringLiteral("copy") : n.join(' ');
}

// i 番のバッファを w×h の大きさ・形式で用意する（大きさか形式が変わったら全部作り直す）
bool CUDA_ImageProcess::proc_ensure_buf(int i, int w, int h, bool rgba16)
{
    if (w != procBufW_ || h != procBufH_ || rgba16 != procBuf16_) {
        for (ProcBuf& b : procBuf_) {
            if (b.ptr) CUDA_OK(cudaFree(b.ptr));   // cudaFree は GPU の仕事が終わるのを待ってから放す
            b = ProcBuf{};
        }
        procBufW_ = w; procBufH_ = h; procBuf16_ = rgba16;
    }
    ProcBuf& b = procBuf_[i];
    if (b.ptr) return true;
    const size_t bpp = rgba16 ? 8 : 4;
    if (!CUDA_OK(cudaMallocPitch(&b.ptr, &b.pitch, size_t(w) * bpp, size_t(h)))) {
        b = ProcBuf{};
        qWarning().noquote() << QString("[CUDA_ImageProcess] 処理パスのバッファを確保できない（%1x%2 %3、表示用 GPU のメモリ不足）")
                                    .arg(w).arg(h).arg(rgba16 ? "RGBA16" : "RGBA8");
        return false;
    }
    return true;
}

bool CUDA_ImageProcess::proc_upload_curve(const ProcParams& p, cudaStream_t s)
{
    if (!p.curveOn || p.curve.size() != 256 * 3) return true;
    if (!procCurve_ && !CUDA_OK(cudaMalloc(&procCurve_, 256 * 3 * sizeof(float)))) { procCurve_ = nullptr; return false; }
    if (procCurveSerial_ == p.curveSerial) return true;
    // 前のコマのカーネルが読み終えてから書く（同じストリームなので順番どおり）。元はページング可能なメモリなので
    //   この呼び出しが戻った時点で写し終えている（p.curve がこの後に変わってもよい）
    if (!CUDA_OK(cudaMemcpyAsync(procCurve_, p.curve.data(), 256 * 3 * sizeof(float), cudaMemcpyHostToDevice, s))) return false;
    procCurveSerial_ = p.curveSerial;
    return true;
}

bool CUDA_ImageProcess::proc_run(const procgpu::Image& src, const procgpu::Image& dst, int w, int h, bool rgba16,
                                 const ProcParams& p, cudaStream_t s)
{
    return proc_into(src, dst, w, h, rgba16, p, s);
}

bool CUDA_ImageProcess::proc_into(const procgpu::Image& src, const procgpu::Image& dst, int w, int h, bool rgba16,
                                  const ProcParams& p, cudaStream_t s)
{
    enum Pass { Color, Gaussian, Sobel, Averaging, Copy };
    Pass passes[4];
    int n = 0;
    // 並びは GL 版と同じ: 補正 → ガウシアン → ソーベル → 平均化（補正後の画でエッジ・ぼかしを見る）
    if (p.colorPass())  passes[n++] = Color;
    if (p.gaussianOn)   passes[n++] = Gaussian;
    if (p.sobelOn)      passes[n++] = Sobel;
    if (p.averagingOn)  passes[n++] = Averaging;
    if (n == 0)         passes[n++] = Copy;

    if (p.curveOn && !proc_upload_curve(p, s)) return false;

    // 補正（color）は 1 画素ごとの計算なので、次に畳み込み・ソーベルが続くときはそのパスが読むときにかける
    //   （補正だけのパスで全解像度を 1 回読んで書く分が要らない。丸めもパスの間と同じなので結果は同じ）
    procgpu::ColorArgs color{};
    if (p.colorPass()) {
        color.toneOn = p.toneOn; color.brightness = p.brightness; color.contrast = p.contrast;
        color.shadows = p.shadows; color.highlights = p.highlights; color.gamma = p.gamma;
        color.rgbOn = p.rgbOn;
        for (int c = 0; c < 3; ++c) {
            color.wb[c] = p.wb[c]; color.gain[c] = p.gain[c]; color.offset[c] = p.offset[c]; color.rgbGamma[c] = p.rgbGamma[c];
        }
        color.saturation = p.saturation;
        color.curveOn = (p.curveOn && procCurve_) ? 1 : 0;
        color.curve   = procCurve_;
    }
    int first = 0;
    const procgpu::ColorArgs* pre = nullptr;
    if (n >= 2 && passes[0] == Color) {
        pre = &color;
        first = 1;
    }
    // パスの間のバッファ（まとめた後のパス数 m の m − 1 回の受け渡しを 0 番・1 番で交互に）
    const int m = n - first;
    for (int i = 0; i < std::min(m - 1, 2); ++i)
        if (!proc_ensure_buf(i, w, h, rgba16)) return false;

    procgpu::Image in = src;
    for (int i = first; i < n; ++i) {
        const int k = i - first;
        const procgpu::Image out = (i == n - 1) ? dst : proc_buf_image(k % 2);
        const procgpu::ColorArgs* pi = (i == first) ? pre : nullptr;
        bool ok = false;
        switch (passes[i]) {
        case Color:
            ok = proc_color(in, out, w, h, rgba16, color, s);
            break;
        case Gaussian:
            ok = proc_convolve(in, out, w, h, rgba16, convArgs(p.gaussian, true, p.gaussianMode == 1, p.sharpenAmount), pi, s);
            break;
        case Sobel: {
            procgpu::SobelArgs a{};
            a.mode = p.sobelMode;
            a.threshold = p.peakThreshold;
            for (int c = 0; c < 3; ++c) a.color[c] = p.peakColor[c];
            ok = proc_sobel(in, out, w, h, rgba16, a, pi, s);
            break;
        }
        case Averaging:
            ok = proc_convolve(in, out, w, h, rgba16, convArgs(p.averaging, false, false, 0.0f), pi, s);
            break;
        case Copy:
            ok = proc_copy(in, out, w, h, rgba16, s);
            break;
        }
        if (!ok) return false;
        in = out;
    }
    return true;
}

// ==============================================================
// 比べ（CUDA_VIEWER_PROC=compare）
// ==============================================================

bool CUDA_ImageProcess::proc_init_compare()
{
    if (procCmpReady_) return true;
    for (ProcCmp& c : procCmp_) {
        if (!CUDA_OK(cudaMalloc(&c.dev, sizeof(procgpu::DiffStats)))
            || !CUDA_OK(cudaMallocHost(&c.host, sizeof(procgpu::DiffStats)))
            || !CUDA_OK(cudaEventCreateWithFlags(&c.done, cudaEventDisableTiming)))
            return false;
    }
    procWinTimer_.start();
    procCmpReady_ = true;
    return true;
}

bool CUDA_ImageProcess::proc_compare(const procgpu::Image& src, const procgpu::Image& ref, int w, int h, bool rgba16,
                                     const ProcParams& p, cudaStream_t s)
{
    if (!proc_init_compare()) return false;
    ProcCmp& c = procCmp_[procCmpNext_];
    if (c.busy) {   // まだ前の結果を読み出せていない（待たずにこのコマは比べない）
        ++procWin_.skipped;
        return true;
    }
    if (!proc_ensure_buf(2, w, h, rgba16)) return false;
    if (!proc_into(src, proc_buf_image(2), w, h, rgba16, p, s)) return false;
    if (!CUDA_OK(cudaMemsetAsync(c.dev, 0, sizeof(procgpu::DiffStats), s))) return false;
    if (!proc_diff(ref, proc_buf_image(2), w, h, rgba16, c.dev, s)) return false;
    if (!CUDA_OK(cudaMemcpyAsync(c.host, c.dev, sizeof(procgpu::DiffStats), cudaMemcpyDeviceToHost, s))) return false;
    if (!CUDA_OK(cudaEventRecord(c.done, s))) return false;
    c.busy = true;
    c.w = w; c.h = h; c.rgba16 = rgba16;
    c.passes = proc_pass_names(p);
    procCmpNext_ = (procCmpNext_ + 1) % kProcCmp;
    return true;
}

void CUDA_ImageProcess::proc_collect_compare()
{
    if (!procCmpReady_) return;
    for (int k = 0; k < kProcCmp; ++k) {
        ProcCmp& c = procCmp_[(procCmpNext_ + k) % kProcCmp];   // 古い順
        if (!c.busy) continue;
        const cudaError_t q = cudaEventQuery(c.done);
        if (q == cudaErrorNotReady) break;      // 後のものも終わっていない
        c.busy = false;
        if (!CUDA_OK(q)) continue;
        const procgpu::DiffStats& d = *c.host;
        if (procWin_.frames > 0 && (c.w != procWin_.w || c.h != procWin_.h || c.rgba16 != procWin_.rgba16)) proc_log_compare();   // 素材が変わった
        ++procWin_.frames;
        procWin_.w = c.w; procWin_.h = c.h; procWin_.rgba16 = c.rgba16; procWin_.passes = c.passes;
        procWin_.pixels += (unsigned long long)c.w * c.h;
        for (int ch = 0; ch < 4; ++ch) {
            procWin_.maxDiff[ch] = std::max(procWin_.maxDiff[ch], d.maxDiff[ch]);
            for (int t = 0; t < 3; ++t) procWin_.atLeast[ch][t] += d.atLeast[ch][t];
        }
        procWin_.worst = std::max(procWin_.worst, d.worst);
    }
    if (procWinTimer_.isValid() && procWinTimer_.elapsed() >= 1000) {
        if (procWin_.frames > 0 || procWin_.skipped > 0) proc_log_compare();
        procWinTimer_.restart();
    }
}

// 例: [proc-compare] 60 frames 3840x2160 8bit [color gaussian] max R1 G1 B0 A0 | >=1 R 0.0123% G 0.0101% B 0% A 0% |
//     >=2 0 px | >=3 0 px | worst 1 (R) at 1920,1080
void CUDA_ImageProcess::proc_log_compare()
{
    static const char* kCh = "RGBA";
    const double px = double(std::max<unsigned long long>(1, procWin_.pixels));
    QString pct;
    for (int ch = 0; ch < 4; ++ch)
        pct += QString(" %1 %2%").arg(QLatin1Char(kCh[ch])).arg(100.0 * double(procWin_.atLeast[ch][0]) / px, 0, 'g', 3);
    unsigned long long ge2 = 0, ge3 = 0;
    for (int ch = 0; ch < 4; ++ch) { ge2 += procWin_.atLeast[ch][1]; ge3 += procWin_.atLeast[ch][2]; }
    QString worst = QStringLiteral("none");
    if (procWin_.worst) {
        const unsigned d = unsigned(procWin_.worst >> 40), ch = unsigned((procWin_.worst >> 32) & 0xff);
        const unsigned y = unsigned((procWin_.worst >> 16) & 0xffff), x = unsigned(procWin_.worst & 0xffff);
        worst = QString("%1 (%2) at %3,%4").arg(d).arg(QLatin1Char(kCh[ch & 3])).arg(x).arg(y);
    }
    qInfo().noquote() << QString("[proc-compare] %1 frames %2x%3 %4 [%5] max R%6 G%7 B%8 A%9 | >=1%10 | >=2 %11 px | >=3 %12 px | worst %13%14")
                             .arg(procWin_.frames).arg(procWin_.w).arg(procWin_.h).arg(procWin_.rgba16 ? QStringLiteral("16bit") : QStringLiteral("8bit")).arg(procWin_.passes)
                             .arg(procWin_.maxDiff[0]).arg(procWin_.maxDiff[1]).arg(procWin_.maxDiff[2]).arg(procWin_.maxDiff[3])
                             .arg(pct).arg(ge2).arg(ge3).arg(worst)
                             .arg(procWin_.skipped ? QString(" | skipped %1").arg(procWin_.skipped) : QString());
    procWin_ = ProcCmpWindow{};
}
