// ==============================================================
// CUDA_ImageProcess の処理パス（並び・パスの間のバッファ・トーンカーブの表）
//   カーネルの起動は cuda_imageprocess.cpp の proc_color / proc_convolve / proc_sobel / proc_copy、
//   カーネルは cuda_kernels/proc_filters.cu。使う VideoEngine の流れは docs/IMG_PROCESS_CORE.md 5.5
// ==============================================================
#include "src/imageprocess/cuda_imageprocess.h"
#include "src/main/apicheck.h"

#include <QDebug>
#include <algorithm>
#include <cstring>

namespace {
// 係数が来ていないとき（FilterTaps::size = 0）のシェーダの固定 7×7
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

qint64 CUDA_ImageProcess::proc_buf_bytes() const
{
    qint64 n = 0;
    for (const ProcBuf& b : procBuf_) if (b.ptr) n += qint64(b.pitch) * procBufH_;
    return n;
}

procgpu::Image CUDA_ImageProcess::proc_buf_image(int i) const
{
    procgpu::Image im;
    im.ptr   = procBuf_[i].ptr;
    im.pitch = procBuf_[i].pitch;
    return im;
}

bool CUDA_ImageProcess::proc_is_identity(const ProcParams& p)
{
    return !p.colorPass() && !p.gaussianOn && !p.sobelOn && !p.averagingOn;
}

// 要るバッファ bufs 枚のうち、これから確保する missing 枚が、表示用 GPU の空きに収まるか（確保の前に測る）。
//   空きから「全体の 1 割」を残せなければ確保しない（procShortage_ に説明）。
//   Windows（WDDM）は VRAM が足りなくても確保を失敗させず、メインメモリへ追い出して続けるので、確保してからでは遅い。
//   実測（2026-12-12、32K 10bit・1-5-5-5、34.4 GB の GPU）: 空き 6.4 GB で 1 枚 4.25 GB × 2 を確保すると、
//   再生中に GUI スレッドが 1 回 3 秒止まるまで遅くなった。1 割は PlayerController::openVramShortage と同じ残し方
bool CUDA_ImageProcess::proc_check_vram(int bufs, int missing, int w, int h, bool rgba16)
{
    constexpr double kKeepRatio = 0.10;
    procShortage_.clear();
    procFitBufs_ = kProcBufs;
    if (missing <= 0) return true;
    size_t freeB = 0, totalB = 0;
    if (cudaMemGetInfo(&freeB, &totalB) != cudaSuccess || totalB == 0) { cudaGetLastError(); return true; }   // 測れなければ止めない
    const double one   = double(w) * (rgba16 ? 8 : 4) * double(h);
    const double need  = double(missing) * one;
    const double avail = double(freeB) - double(totalB) * kKeepRatio;
    if (need <= avail) return true;
    // 持てる数 = 今あるもの（作り直さない分）＋ 空きに入る分
    procFitBufs_ = std::min(kProcBufs, (bufs - missing) + (avail > 0 ? int(avail / one) : 0));
    // 表示用の 1 行（必要 = 作業用 ＋ 残す分）
    procShortage_ = QString("必要 %1 GB／空き %2 GB（GPU 全体 %3 GB）")
                        .arg((need + double(totalB) * kKeepRatio) / 1e9, 0, 'f', 1)
                        .arg(freeB / 1e9, 0, 'f', 1).arg(totalB / 1e9, 0, 'f', 1);
    return false;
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
    // 並び: 補正 → ガウシアン → ソーベル → 平均化（補正後の画でエッジ・ぼかしを見る）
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
    const int bufs = std::min(m - 1, kProcBufs);
    int missing = 0;   // まだ無い（大きさ・形式が変わると作り直すので全部数える）
    for (int i = 0; i < bufs; ++i)
        if (!procBuf_[i].ptr || w != procBufW_ || h != procBufH_ || rgba16 != procBuf16_) ++missing;
    if (!proc_check_vram(bufs, missing, w, h, rgba16)) return false;
    for (int i = 0; i < bufs; ++i)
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
