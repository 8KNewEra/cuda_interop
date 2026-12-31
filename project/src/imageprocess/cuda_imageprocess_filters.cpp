// ==============================================================
// CUDA_ImageProcess の処理パス（並び・パスの間のバッファ・トーンカーブの表）
//   カーネルの起動は cuda_imageprocess.cpp の proc_color / proc_convolve / proc_sobel / proc_copy、
//   カーネルは cuda_kernels/proc_filters.cu。使う VideoEngine の流れは docs/IMG_PROCESS_CORE.md 5
// ==============================================================
#include "src/imageprocess/cuda_imageprocess.h"
#include "src/main/apicheck.h"
#include "src/main/vrampolicy.h"

#include <QDebug>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iterator>
#include <vector>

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

// 元画像の画素で決めた係数を、step 分の 1 に縮めた画像の画素に直す。係数 1 個ずつ、ずれ（元の画素 ÷ step）を周りの 3 画素に
//   分ける（2 次の補間。広がり = 分散が変わらない。線形補間で分けると、小さいぼかしが元より強くなる）。どんな係数でも合計は変わらない
void shrinkTaps(procgpu::ConvArgs& a, float step)
{
    if (step <= 1.0f) return;
    const int r = a.radius, n = 2 * r + 1;
    const int q = std::clamp(int(std::lround(float(r) / step)) + 1, 1, 4), m = 2 * q + 1;
    auto split = [&](int t, int idx[3], float w[3]) {
        const float d = float(t) / step;
        const int   c = std::clamp(int(std::lround(d)), 1 - q, q - 1);
        const float f = d - float(c);
        for (int k = 0; k < 3; ++k) idx[k] = c + k - 1 + q;
        w[0] = 0.5f * f * (f - 1.0f); w[1] = 1.0f - f * f; w[2] = 0.5f * f * (f + 1.0f);
    };
    float out[81] = {};
    for (int j = -r; j <= r; ++j)
        for (int i = -r; i <= r; ++i) {
            int ix[3], iy[3]; float wx[3], wy[3];
            split(i, ix, wx); split(j, iy, wy);
            const float k = a.k[(j + r) * n + i + r];
            for (int y = 0; y < 3; ++y)
                for (int x = 0; x < 3; ++x) out[iy[y] * m + ix[x]] += k * wy[y] * wx[x];
        }
    a.radius = q;
    std::copy(out, out + 81, a.k);
}

// HDR 素材のピーキングの色: 設定の色（SDR の値）→ 補正の目盛りの値。SDR と同じ色・明るさ（白 = 203 nit）に見える
void hdrPeakColor(const float sdr[3], const HdrGradeArgs& g, float out[3])
{
    const HdrRgb c = hdrPrimTo2020({ std::pow(sdr[0], 2.2f), std::pow(sdr[1], 2.2f), std::pow(sdr[2], 2.2f) }, HDR_PRIM_BT709);
    out[0] = hdrToGrade(c.r, g); out[1] = hdrToGrade(c.g, g); out[2] = hdrToGrade(c.b, g);
}
} // namespace

void CUDA_ImageProcess::proc_release()
{
    for (ProcBuf& b : procBuf_) {
        if (b.ptr) CUDA_OK(cudaFree(b.ptr));
        b = ProcBuf{};
    }
    procBufW_ = procBufH_ = 0;
    for (ProcBuf& b : viewBuf_) {
        if (b.ptr) CUDA_OK(cudaFree(b.ptr));
        b = ProcBuf{};
    }
    viewBufW_ = viewBufH_ = 0;
    if (procCurve_) CUDA_OK(cudaFree(procCurve_));
    procCurve_ = nullptr;
    procCurveSerial_ = ~0ull;
    if (procGain_) CUDA_OK(cudaFree(procGain_));
    procGain_ = nullptr;
    std::fill(std::begin(procGainKey_), std::end(procGainKey_), 0.0f);
}

qint64 CUDA_ImageProcess::proc_buf_bytes() const
{
    qint64 n = 0;
    for (const ProcBuf& b : procBuf_) if (b.ptr) n += qint64(b.pitch) * procBufH_;
    for (const ProcBuf& b : viewBuf_) if (b.ptr) n += qint64(b.pitch) * viewBufH_;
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
//   空きから全体の kVramKeepRatio を残せなければ確保しない（procShortage_ に説明）。確保してからでは遅い（vrampolicy.h）
bool CUDA_ImageProcess::proc_check_vram(int bufs, int missing, int w, int h, bool rgba16)
{
    procShortage_.clear();
    procFitBufs_ = kProcBufs;
    if (missing <= 0) return true;
    size_t freeB = 0, totalB = 0;
    if (cudaMemGetInfo(&freeB, &totalB) != cudaSuccess || totalB == 0) { cudaGetLastError(); return true; }   // 測れなければ止めない
    const double one   = double(w) * (rgba16 ? 8 : 4) * double(h);
    const double need  = double(missing) * one;
    const double avail = double(freeB) - vramKeepBytes(totalB);
    if (need <= avail) return true;
    // 持てる数 = 今あるもの（作り直さない分）＋ 空きに入る分
    procFitBufs_ = std::min(kProcBufs, (bufs - missing) + (avail > 0 ? int(avail / one) : 0));
    // 表示用の 1 行（必要 = 作業用 ＋ 残す分）
    procShortage_ = QString("必要 %1 GB／空き %2 GB（GPU 全体 %3 GB）")
                        .arg((need + vramKeepBytes(totalB)) / kShownGB, 0, 'f', 1)
                        .arg(freeB / kShownGB, 0, 'f', 1).arg(totalB / kShownGB, 0, 'f', 1);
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

// HDR の掛け算（明るさ・色温度・ゲイン）の表。gain が変わったときだけ作って送る。PQ の目盛りで、目盛りの上の計算もあるときだけ使う。
//   送れなければ gainTable は null のまま（カーネルが計算する。値は同じで遅いだけ）
void CUDA_ImageProcess::proc_upload_gain(HdrGradeArgs& a, cudaStream_t s)
{
    a.gainTable = nullptr;
    if (!a.gainOn || !a.gradeOn || a.scale != HDR_GRADE_PQ) return;
    constexpr size_t kBytes = (kHdrGainSteps + 1) * 3 * sizeof(float);
    if (!procGain_ && !CUDA_OK(cudaMalloc(&procGain_, kBytes))) { procGain_ = nullptr; return; }
    if (!std::equal(a.gain, a.gain + 3, procGainKey_)) {
        std::vector<float> t((kHdrGainSteps + 1) * 3);
        hdrGainTable(a, t.data());
        std::fill(std::begin(procGainKey_), std::end(procGainKey_), 0.0f);
        if (!CUDA_OK(cudaMemcpyAsync(procGain_, t.data(), kBytes, cudaMemcpyHostToDevice, s))) return;   // 写し方は proc_upload_curve と同じ
        std::copy(a.gain, a.gain + 3, procGainKey_);
    }
    a.gainTable = procGain_;
}

bool CUDA_ImageProcess::proc_color_args(const ProcParams& p, procgpu::ColorArgs& color, cudaStream_t s)
{
    color = procgpu::ColorArgs{};
    if (p.curveOn && !proc_upload_curve(p, s)) return false;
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
    return true;
}

bool CUDA_ImageProcess::proc_run(const procgpu::Image& src, const procgpu::Image& dst, int w, int h, bool rgba16, bool hdr,
                                 const ProcParams& p, cudaStream_t s)
{
    return proc_into(src, dst, w, h, rgba16, hdr, p, s);
}

bool CUDA_ImageProcess::proc_into(const procgpu::Image& src, const procgpu::Image& dst, int w, int h, bool rgba16, bool hdr,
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
    if (hdr && !p.gaussianOn && !p.sobelOn && !p.averagingOn) return false;   // 補正だけ・素通しは proc_color_hdr / 入力のまま

    // 補正（color）は 1 画素ごとの計算なので、次に畳み込み・ソーベルが続くときはそのパスが読むときにかける
    //   （補正だけのパスで全解像度を 1 回読んで書く分が要らない。丸めもパスの間と同じなので結果は同じ）
    procgpu::ColorArgs color;
    procgpu::HdrFilterArgs ha = {};
    if (hdr ? !hdr_grade_args(p, ha.grade, s) : !proc_color_args(p, color, s)) return false;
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
        ha.srcLinear = i == first;   // HDR: リニア ⇔ 目盛りは、最初に読むときと最後に書くときだけ（補正も最初に読むとき）
        ha.dstLinear = i == n - 1;
        auto convolve = [&](const procgpu::ConvArgs& a) {
            return hdr ? proc_filter_hdr(in, out, w, h, &a, nullptr, ha, s) : proc_convolve(in, out, w, h, rgba16, a, pi, s);
        };
        bool ok = false;
        switch (passes[i]) {
        case Color:
            ok = proc_color(in, out, w, h, rgba16, color, s);
            break;
        case Gaussian:
            ok = convolve(convArgs(p.gaussian, true, p.gaussianMode == 1, p.sharpenAmount));
            break;
        case Sobel: {
            procgpu::SobelArgs a{};
            a.mode = p.sobelMode;
            a.threshold = p.peakThreshold;
            a.gain = a.cover = 1.0f;
            for (int c = 0; c < 3; ++c) a.color[c] = p.peakColor[c];
            if (hdr) hdrPeakColor(p.peakColor, ha.grade, a.color);
            ok = hdr ? proc_filter_hdr(in, out, w, h, nullptr, &a, ha, s) : proc_sobel(in, out, w, h, rgba16, a, pi, s);
            break;
        }
        case Averaging:
            ok = convolve(convArgs(p.averaging, false, false, 0.0f));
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

bool CUDA_ImageProcess::proc_view(dispgpu::ViewArgs& a, const ProcParams& p, bool rgba16, bool hdr, cudaStream_t s)
{
    a.small = {};
    if (!p.filterPass() || a.outW <= 0 || a.outH <= 0) return true;
    procgpu::ConvArgs gauss = convArgs(p.gaussian, true, p.gaussianMode == 1, p.sharpenAmount);
    procgpu::ConvArgs avg   = convArgs(p.averaging, false, false, 0.0f);

    // 映す範囲（向きを直した画像の座標）→ 元画像の座標
    float ua, va, ub, vb;
    turnToSource(a.turn, float(a.srcW), float(a.srcH), a.sx, a.sy, ua, va);
    turnToSource(a.turn, float(a.srcW), float(a.srcH), a.sx + a.sw, a.sy + a.sh, ub, vb);
    const float u0 = std::min(ua, ub), u1 = std::max(ua, ub), v0 = std::min(va, vb), v1 = std::max(va, vb);
    const bool swap = (a.turn & kTurnSwap) != 0;
    dispgpu::ViewArgs::Small sm;
    sm.w = swap ? a.outH : a.outW;
    sm.h = swap ? a.outW : a.outH;
    sm.stepX = (u1 - u0) / float(sm.w);
    sm.stepY = (v1 - v0) / float(sm.h);
    float step = std::sqrt(sm.stepX * sm.stepY);
    if (step <= 1.0f) {
        // 等倍・拡大: 見えている所を、フィルタが周りに使う分も足して元の画素のまま切り出す（係数もそのまま = 全画素にかけたのと同じ）
        const int m = (p.gaussianOn ? gauss.radius : 0) + (p.sobelOn ? 1 : 0) + (p.averagingOn ? avg.radius : 0) + 1;
        const int l = std::max(0, int(std::floor(u0)) - m), t = std::max(0, int(std::floor(v0)) - m);
        sm.w = std::min(a.srcW, int(std::ceil(u1)) + m) - l;
        sm.h = std::min(a.srcH, int(std::ceil(v1)) + m) - t;
        sm.x0 = float(l); sm.y0 = float(t);
        sm.stepX = sm.stepY = step = 1.0f;
        sm.linear = a.nearest ? 0 : 1;
    } else {
        sm.x0 = u0; sm.y0 = v0;
        shrinkTaps(gauss, step);
        shrinkTaps(avg, step);
    }
    if (sm.w <= 0 || sm.h <= 0) return true;

    if (sm.w > viewBufW_ || sm.h > viewBufH_ || !viewBuf_[0].ptr || !viewBuf_[1].ptr) {
        viewBufW_ = std::max(viewBufW_, sm.w);
        viewBufH_ = std::max(viewBufH_, sm.h);
        for (ProcBuf& b : viewBuf_) {
            if (b.ptr) CUDA_OK(cudaFree(b.ptr));   // cudaFree は GPU の仕事が終わるのを待ってから放す
            b = ProcBuf{};
        }
        for (ProcBuf& b : viewBuf_)
            if (!CUDA_OK(cudaMallocPitch(&b.ptr, &b.pitch, size_t(viewBufW_) * 8, size_t(viewBufH_)))) { b = ProcBuf{}; return false; }
    }
    auto image = [&](int i) { procgpu::Image im; im.ptr = viewBuf_[i].ptr; im.pitch = viewBuf_[i].pitch; return im; };

    dispgpu::ViewArgs sa = a;
    sa.small = sm;
    sa.small.pitch = viewBuf_[0].pitch;
    procgpu::HdrFilterArgs ha = {};
    if (hdr) {
        ha.grade = hdrGradeInit(p.hdrGrade().scale);   // 補正はもうかけてある
        // ぼかし・平均化は目盛りの上の平均なので、縮めるときも目盛りの上で平均すると、全画素にかけてから縮めたものに近い
        //   （明るい細い線の明るさが合う）。シャープ化と輪郭は、表示と同じリニアの平均の方が近い
        sa.tapScale = (p.gaussianOn ? p.gaussianMode == 0 : !p.sobelOn) ? 1 : 0;
        if (sa.tapScale && !sa.gradeOn) sa.grade = ha.grade;
    }
    if (!display_shrink(sa, viewBuf_[0].ptr, rgba16, hdr, s)) return false;

    const int last = (p.gaussianOn ? 1 : 0) + (p.sobelOn ? 1 : 0) + (p.averagingOn ? 1 : 0) - 1;
    int cur = 0, i = 0;
    bool ok = true;
    auto convolve = [&](const procgpu::ConvArgs& c) {
        return hdr ? proc_filter_hdr(image(cur), image(1 - cur), sm.w, sm.h, &c, nullptr, ha, s)
                   : proc_convolve(image(cur), image(1 - cur), sm.w, sm.h, true, c, nullptr, s);
    };
    auto pass = [&](auto&& run) {
        if (!ok) return;
        ha.srcLinear = i == 0 && !sa.tapScale;
        ha.dstLinear = i == last;
        ok = run();
        cur = 1 - cur;
        ++i;
    };
    if (p.gaussianOn) pass([&] { return convolve(gauss); });
    if (p.sobelOn) pass([&] {
        procgpu::SobelArgs e{};
        e.mode = p.sobelMode;
        e.threshold = p.peakThreshold;
        // 縮めた画像の隣の画素は元の step 画素先。細い輪郭はそのまま、なだらかな変化は step 倍強く出るので、間を取って弱める。
        //   線の幅は縮めた画像でも 2 画素 = 元の step 倍になるので、その分だけ薄くする
        e.gain = 1.0f / std::sqrt(step);
        e.cover = 1.0f / step;
        for (int c = 0; c < 3; ++c) e.color[c] = p.peakColor[c];
        if (hdr) hdrPeakColor(p.peakColor, ha.grade, e.color);
        return hdr ? proc_filter_hdr(image(cur), image(1 - cur), sm.w, sm.h, nullptr, &e, ha, s)
                   : proc_sobel(image(cur), image(1 - cur), sm.w, sm.h, true, e, nullptr, s);
    });
    if (p.averagingOn) pass([&] { return convolve(avg); });
    if (!ok) return false;
    sm.ptr   = viewBuf_[cur].ptr;
    sm.pitch = viewBuf_[cur].pitch;
    a.small  = sm;
    return true;
}
