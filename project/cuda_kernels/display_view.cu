// ==============================================================
// 表示用の縮小と表示ツール（引数と約束は display_view.h。起動口は CUDA_ImageProcess::display_view）
//   出力 1 画素 = 1 スレッド。出力の画素が覆う元画像の範囲 [x0, x1) × [y0, y1) を決め、
//     nearest（拡大で 1 画素が画面の 1.5px 以上）: 範囲の中心の画素（Qt Quick の Nearest と同じ見え方）
//     それ以外: 範囲を縦横 n 等分（n = 範囲の幅 / 2 の切り上げ、1〜maxTaps）し、各区画の中心で線形補間を読んで平均。
//       線形補間は 1 回で 2×2 画素の平均なので、ちょうど 2 倍の縮小は 2×2 の平均、4 倍は 4×4 の平均と同じになる
//   表示ツールは旧 zebra.frag（GL の表示専用パス）と同じ式・同じ順番。違いは
//     ・全解像度ではなく出力の画素ごと（座標は出力の画素の中心が元画像のどこか）
//     ・比較表示の境目の線は、縮小表示で出力 1 画素より細くしない（消えないように）
//   読むのは texture object（点で読む・端は伸ばす）。全解像度を 1 回なめる程度の読み出しで済む
//   1 辺 16384 を超える画像は面に分かれている（SplitTex）。線形補間が継ぎ目をまたぐ読みだけ 4 点を読んで補間する
// ==============================================================
#include "display_view.h"
#include "hdr_color.h"
#include "sdr_expand.h"
#include "write_area.h"   // kCompareMargin
#include "half4.cuh"
#include <stdint.h>

namespace dispgpu {
namespace {

struct F3 { float r, g, b; };

__device__ __forceinline__ float clamp01(float v) { return fminf(fmaxf(v, 0.0f), 1.0f); }
__device__ __forceinline__ int   clampi(int v, int lo, int hi) { return min(max(v, lo), hi); }

// 出力 1 画素（RGBA16F。半精度は 0〜1 で 11bit 相当なので 10bit の表示にも足りる）。HDR で出すときは 0..1 に切らない（1.0 を超える値と負の値に意味がある）
__device__ __forceinline__ void put(const ViewArgs& a, int ox, int oy, float r, float g, float b)
{
    if (a.hdrOutScale <= 0.0f) { r = clamp01(r); g = clamp01(g); b = clamp01(b); }
    surf2Dwrite(half4(r, g, b), a.out, ox * int(sizeof(ushort4)), oy);
}

template <typename P> __device__ __forceinline__ F3 fetch(const SplitTex& t, int x, int y);
template <> __device__ __forceinline__ F3 fetch<uchar4>(const SplitTex& t, int x, int y)
{
    const uchar4 p = splitFetch<uchar4>(t, x, y);
    const float k = 1.0f / 255.0f;
    return { p.x * k, p.y * k, p.z * k };
}
template <> __device__ __forceinline__ F3 fetch<ushort4>(const SplitTex& t, int x, int y)
{
    const ushort4 p = splitFetch<ushort4>(t, x, y);
    const float k = 1.0f / 65535.0f;
    return { p.x * k, p.y * k, p.z * k };
}

template <> __device__ __forceinline__ F3 fetch<float4>(const SplitTex& t, int x, int y)
{
    const float4 p = splitFetch<float4>(t, x, y);
    return { p.x, p.y, p.z };
}

template <typename P> __device__ __forceinline__ constexpr bool isHdr() { return false; }
template <> __device__ __forceinline__ constexpr bool isHdr<float4>() { return true; }

// 読んだ値に HDR 素材の補正をかける（SDR 素材の処理後はもうかけてあるので何もしない）
template <typename P> __device__ __forceinline__ F3 graded(const ViewArgs&, bool, F3 c) { return c; }
template <> __device__ __forceinline__ F3 graded<float4>(const ViewArgs& a, bool orig, F3 c)
{
    if (orig || (!a.gradeOn && !a.tapScale)) return c;
    HdrRgb v = { c.r, c.g, c.b };
    if (a.gradeOn) v = hdrGrade(v, a.grade);
    if (a.tapScale) v = { hdrToGrade(v.r, a.grade), hdrToGrade(v.g, a.grade), hdrToGrade(v.b, a.grade) };
    return { v.r, v.g, v.b };
}

// [x0, x1) × [y0, y1)（元画像の画素）を縦横 n 等分し、各区画の中心で線形補間を読んだ平均（t は 0..1 の float の線形補間）
//   補正は平均する前に 1 読みごとにかける（全解像度にかけてから縮めるのとほぼ同じ。違うのは 1 読みの中の 2×2 画素の平均との順番だけ）
template <typename P>
__device__ F3 filtered(const ViewArgs& a, bool orig, float x0, float x1, float y0, float y1)
{
    const SplitTex& t = orig ? a.origLinear : a.procLinear;
    const bool small = !orig && a.procSmall;
    if (small) {
        const float k = 1.0f / float(a.procSmallK);
        x0 *= k; x1 *= k; y0 *= k; y1 *= k;
    }
    const float fw = x1 - x0, fh = y1 - y0;
    const int nx = min(a.maxTaps, max(1, int(ceilf(fw * 0.5f))));
    const int ny = min(a.maxTaps, max(1, int(ceilf(fh * 0.5f))));
    const float sx = fw / float(nx), sy = fh / float(ny);
    float r = 0.0f, g = 0.0f, b = 0.0f;
    for (int j = 0; j < ny; ++j) {
        const float ty = y0 + (float(j) + 0.5f) * sy;   // 画素 i の中心は i + 0.5（線形補間の座標と同じ）
        for (int i = 0; i < nx; ++i) {
            const float tx = x0 + (float(i) + 0.5f) * sx;
            const float4 v = small ? tex2D<float4>(a.procSmall, tx, ty) : splitLinear(t, tx, ty);
            F3 c = graded<P>(a, orig, { v.x, v.y, v.z });
            if (small && !isHdr<P>()) c = { hdrSrgbCurve(c.r), hdrSrgbCurve(c.g), hdrSrgbCurve(c.b) };   // 平均はいつもどおり sRGB の値で
            r += c.r; g += c.g; b += c.b;
        }
    }
    const float inv = 1.0f / float(nx * ny);
    return { r * inv, g * inv, b * inv };
}

// ---- 速さ重視のフィルタ用の小さい画像（ViewArgs::small）----
template <typename P> __device__ __forceinline__ F3 smallValue(ushort4 v) { const float k = 1.0f / 65535.0f; return { v.x * k, v.y * k, v.z * k }; }
template <> __device__ __forceinline__ F3 smallValue<float4>(ushort4 v)
{
    return { half2f(v.x), half2f(v.y), half2f(v.z) };
}
template <typename P> __device__ __forceinline__ ushort4 smallPixel(F3 c)
{
    return make_ushort4((unsigned short)__float2uint_rn(clamp01(c.r) * 65535.0f), (unsigned short)__float2uint_rn(clamp01(c.g) * 65535.0f),
                        (unsigned short)__float2uint_rn(clamp01(c.b) * 65535.0f), 65535);
}
template <> __device__ __forceinline__ ushort4 smallPixel<float4>(F3 c)
{
    return half4(c.r, c.g, c.b);
}
template <typename P> __device__ __forceinline__ F3 smallLoad(const ViewArgs::Small& s, int x, int y)
{
    const char* row = static_cast<const char*>(s.ptr) + size_t(clampi(y, 0, s.h - 1)) * s.pitch;
    return smallValue<P>(reinterpret_cast<const ushort4*>(row)[clampi(x, 0, s.w - 1)]);
}
// 元画像の位置 (u, v) の値
template <typename P> __device__ F3 smallAt(const ViewArgs::Small& s, float u, float v)
{
    const float fx = (u - s.x0) / s.stepX, fy = (v - s.y0) / s.stepY;
    if (!s.linear) return smallLoad<P>(s, int(floorf(fx)), int(floorf(fy)));
    const float gx = fx - 0.5f, gy = fy - 0.5f;
    const int   ix = int(floorf(gx)), iy = int(floorf(gy));
    const float ax = gx - float(ix), ay = gy - float(iy);
    const F3 a = smallLoad<P>(s, ix, iy), b = smallLoad<P>(s, ix + 1, iy), c = smallLoad<P>(s, ix, iy + 1), d = smallLoad<P>(s, ix + 1, iy + 1);
    auto mix = [&](float p, float q, float r, float t) { return (p + (q - p) * ax) * (1.0f - ay) + (r + (t - r) * ax) * ay; };
    return { mix(a.r, b.r, c.r, d.r), mix(a.g, b.g, c.g, d.g), mix(a.b, b.b, c.b, d.b) };
}
// 小さい画像を作る: 縮めるときは表示と同じ平均、切り出し（step = 1）は画素をそのまま
template <typename P> __device__ void shrinkBody(const ViewArgs& a, void* dst)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    const ViewArgs::Small& s = a.small;
    if (x >= s.w || y >= s.h) return;
    const float u = s.x0 + float(x) * s.stepX, v = s.y0 + float(y) * s.stepY;
    const F3 c = s.stepX == 1.0f && s.stepY == 1.0f ? graded<P>(a, false, fetch<P>(a.proc, int(u), int(v)))
                                                   : filtered<P>(a, false, u, u + s.stepX, v, v + s.stepY);
    reinterpret_cast<ushort4*>(static_cast<char*>(dst) + size_t(y) * s.pitch)[x] = smallPixel<P>(c);
}

// アルファだけを同じ読み方で（市松模様のとき）
__device__ float filteredAlpha(const SplitTex& t, float x0, float x1, float y0, float y1, int maxTaps)
{
    const float fw = x1 - x0, fh = y1 - y0;
    const int nx = min(maxTaps, max(1, int(ceilf(fw * 0.5f))));
    const int ny = min(maxTaps, max(1, int(ceilf(fh * 0.5f))));
    const float sx = fw / float(nx), sy = fh / float(ny);
    float s = 0.0f;
    for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i)
            s += splitLinear(t, x0 + (float(i) + 0.5f) * sx, y0 + (float(j) + 0.5f) * sy).w;
    return s / float(nx * ny);
}

// 読んだ値 → SDR の色（0..1）。SDR 素材（RGBA8 / RGBA16）はそのまま、HDR 素材（RGBA16F のリニア）は圧縮する。
//   縮小の平均はリニアのまま取り、その後で 1 回だけ圧縮する。ツールの判定（ゼブラ・タイル境界）は、HDR で出すときもこの色で行う
//   peak: その画像（処理後 / 処理前）の最大の明るさ
template <typename P> __device__ __forceinline__ F3 toSdr(const ViewArgs&, float, F3 c) { return c; }
template <> __device__ __forceinline__ F3 toSdr<float4>(const ViewArgs& a, float peak, F3 c)
{
    const HdrRgb s = hdrToSdr({ c.r, c.g, c.b }, peak, a.look);
    return { s.r, s.g, s.b };
}
// 読んだ値 → 画面に出す色。SDR の色と違うのは、HDR で出すとき（hdrOutScale。hdrToExt の値で、1.0 を超える・負になる）と、
//   原色が BT.709 でない SDR 素材（BT.709 に直すか、HDR の canvas に広いまま出す）、HDR 化する SDR 素材（expand）
//   SDR 素材を HDR の canvas の値にするとき（toExt）の画面のガンマは、sdrToExt・sdrExpand の中でかける
__device__ __forceinline__ bool convertsPrim(const ViewArgs& a) { return a.sdrPrim != HDR_PRIM_BT709 && a.channel < 0; }
__device__ __forceinline__ bool expands(const ViewArgs& a, bool orig) { return a.expand > 0.0f && a.channel < 0 && !orig; }
__device__ __forceinline__ bool toExt(const ViewArgs& a, bool orig) { return a.hdrOutScale > 0.0f && (convertsPrim(a) || expands(a, orig)); }
template <typename P> __device__ __forceinline__ F3 toDisplay(const ViewArgs& a, bool orig, float, F3 c)
{
    if (expands(a, orig)) {
        const HdrRgb v = sdrExpand({ c.r, c.g, c.b }, a.sdrPrim, a.outGamma, a.expand, a.expandPeak);
        return { v.r, v.g, v.b };
    }
    if (!convertsPrim(a)) return c;
    const HdrRgb v = a.hdrOutScale > 0.0f ? sdrToExt({ c.r, c.g, c.b }, a.sdrPrim, a.outGamma) : sdrTo709({ c.r, c.g, c.b }, a.sdrPrim, a.look);
    return { v.r, v.g, v.b };
}
template <> __device__ __forceinline__ F3 toDisplay<float4>(const ViewArgs& a, bool, float peak, F3 c)
{
    if (a.hdrOutScale <= 0.0f) return toSdr<float4>(a, peak, c);
    HdrRgb v = { c.r, c.g, c.b };
    if (a.hdrOutMax > 0.0f) v = hdrFit(v, peak, a.hdrOutMax, a.look.curve);
    const HdrRgb s = hdrToExt(v, a.hdrOutScale);
    return { s.r, s.g, s.b };
}
// ゼブラの判定に使う輝度。shown は画面に出す色の輝度
template <typename P> __device__ __forceinline__ float judgeLuma(const ViewArgs& a, float, F3 src, float shown)
{
    return convertsPrim(a) || a.expand > 0.0f ? 0.2126f * src.r + 0.7152f * src.g + 0.0722f * src.b : shown;
}
template <> __device__ __forceinline__ float judgeLuma<float4>(const ViewArgs& a, float peak, F3 src, float shown)
{
    if (a.hdrOutScale <= 0.0f || !a.zebraOn) return shown;
    const F3 s = toSdr<float4>(a, peak, src);
    return 0.2126f * s.r + 0.7152f * s.g + 0.0722f * s.b;
}

template <typename P> __device__ __forceinline__ float fetchAlpha(const SplitTex& t, int x, int y);
template <> __device__ __forceinline__ float fetchAlpha<uchar4>(const SplitTex& t, int x, int y)  { return splitFetch<uchar4>(t, x, y).w * (1.0f / 255.0f); }
template <> __device__ __forceinline__ float fetchAlpha<ushort4>(const SplitTex& t, int x, int y) { return splitFetch<ushort4>(t, x, y).w * (1.0f / 65535.0f); }
template <> __device__ __forceinline__ float fetchAlpha<float4>(const SplitTex& t, int x, int y)  { return splitFetch<float4>(t, x, y).w; }

// 圧縮の基準（その画像の最大の明るさ）
template <typename P> __device__ __forceinline__ float peakOf(const ViewArgs&, bool) { return 1.0f; }
template <> __device__ __forceinline__ float peakOf<float4>(const ViewArgs& a, bool orig)
{
    return a.hdrPeaks ? a.hdrPeaks[orig ? 1 : 0] : orig ? a.hdrPeakOrig : a.hdrPeak;
}

// ---- タイル境界の段差（zebra.frag の origAt / diff3 / seamScore と同じ）----
template <typename P>
__device__ __forceinline__ F3 origAt(const ViewArgs& a, int x, int y)
{
    return toSdr<P>(a, peakOf<P>(a, true), fetch<P>(a.orig, clampi(x, 0, a.srcW - 1), clampi(y, 0, a.srcH - 1)));
}

__device__ __forceinline__ float diff3(F3 p, F3 q)
{
    return fmaxf(fabsf(p.r - q.r), fmaxf(fabsf(p.g - q.g), fabsf(p.b - q.b)));
}

// 境界（(ax, ay) = 後ろ側タイルの最初の列 / 行）での「不自然な段差」。(stx, sty) は境界を横切る向き、
//   (alx, aly) は境界に沿う向き。ノイズ対策として境界に沿って前後 2 画素の平均をとる
template <typename P>
__device__ float seamScore(const ViewArgs& a, int ax, int ay, int stx, int sty, int alx, int aly)
{
    float s = 0.0f;
    for (int k = -2; k <= 2; ++k) {
        const int qx = ax + alx * k, qy = ay + aly * k;
        const F3 a2 = origAt<P>(a, qx - stx * 2, qy - sty * 2), a1 = origAt<P>(a, qx - stx, qy - sty);
        const F3 b0 = origAt<P>(a, qx, qy), b1 = origAt<P>(a, qx + stx, qy + sty);
        const float across = diff3(a1, b0);
        const float inner  = fmaxf(diff3(a2, a1), diff3(b0, b1));
        s += fmaxf(0.0f, across - inner);
    }
    return s / 5.0f;
}

// ---- VR（見回す形式。vr_view.h）----
// 片目の絵の位置（画素）→ 元画像の位置を線形補間で読む。左右がつながる絵は端をまたいで補間し、それ以外の端では隣の目の絵を拾わない
__device__ __forceinline__ void eyeToSource(const ViewArgs& a, float u, float v, float& x, float& y)
{
    turnToSource(a.turn, float(a.srcW), float(a.srcH), a.vr.ex + u, a.vr.ey + v, x, y);
}
__device__ __forceinline__ float4 vrLinearAt(const ViewArgs& a, const SplitTex& t, float u, float v)
{
    float x, y;
    eyeToSource(a, u, v, x, y);
    return splitLinear(t, x, y);
}
__device__ float4 vrLinear(const ViewArgs& a, const SplitTex& t, float u, float v)
{
    const float hi = a.vr.ew - 0.5f;
    v = fminf(fmaxf(v, 0.5f), a.vr.eh - 0.5f);
    if (!a.vr.wrap || (u >= 0.5f && u <= hi)) return vrLinearAt(a, t, fminf(fmaxf(u, 0.5f), hi), v);
    const float k = u < 0.5f ? u + 0.5f : u - hi;   // 右端の画素から左端の画素へ
    return splitLerp4(vrLinearAt(a, t, hi, v), vrLinearAt(a, t, 0.5f, v), clamp01(k));
}

// 出力 1 画素の色。u, v = 画素の中心の位置、cover = 映像のある割合（180°・魚眼の端をなめらかにする）
//   HMD: 縮小しなくても 2×2 点を読む（頭が細かく動くので、1 点だとちらつく）。SDR 素材はリニアに直して平均し、リニアのまま返す（HDR 素材はもともとリニア）
template <typename P, bool HMD = false>
__device__ F3 vrFiltered(const ViewArgs& a, bool orig, int ox, int oy, float& u, float& v, float& cover)
{
    const float px = float(ox) + 0.5f, py = float(oy) + 0.5f;
    // 隣の画素までの動きから、この画素が覆う範囲を見積もる
    float ur, vr, ud, vd;
    const bool in  = vrUnproject(a.vr, px, py, u, v);
    const bool inR = vrUnproject(a.vr, px + 1.0f, py, ur, vr), inD = vrUnproject(a.vr, px, py + 1.0f, ud, vd);
    auto step = [&](float d) { d = fabsf(d); return a.vr.wrap && d > a.vr.ew * 0.5f ? a.vr.ew - d : d; };
    const float sx = fmaxf(step(ur - u), fabsf(vr - v)), sy = fmaxf(step(ud - u), fabsf(vd - v));
    constexpr int least = HMD ? 2 : 1;
    int nx = min(a.maxTaps, max(least, int(ceilf(sx * 0.5f)))), ny = min(a.maxTaps, max(least, int(ceilf(sy * 0.5f))));
    if (a.vr.edge) {   // 映像の端
        const float near = 1.5f * fmaxf(sx, sy);
        bool atEdge = in != inR || in != inD;
        if (a.vr.proj == VR_FISHEYE) {
            const float dx = 2.0f * u / a.vr.ew - 1.0f, dy = 2.0f * v / a.vr.eh - 1.0f;
            atEdge = atEdge || fabsf(sqrtf(dx * dx + dy * dy) - 1.0f) * 0.5f * a.vr.ew < near;
        } else {
            atEdge = atEdge || fminf(fabsf(u), fabsf(a.vr.ew - u)) < near || fminf(fabsf(v), fabsf(a.vr.eh - v)) < near;
        }
        if (atEdge) nx = ny = 4;
    }
    const SplitTex& t = orig ? a.origLinear : a.procLinear;
    float r = 0.0f, g = 0.0f, b = 0.0f;
    int n = 0;
    for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i) {
            float su = u, sv = v;   // 1 個だけなら画素の中心（計算済み）
            if (nx * ny == 1 ? !in : !vrUnproject(a.vr, float(ox) + (float(i) + 0.5f) / float(nx), float(oy) + (float(j) + 0.5f) / float(ny), su, sv)) continue;
            const float4 q = vrLinear(a, t, su, sv);
            F3 c = graded<P>(a, orig, { q.x, q.y, q.z });
            if (HMD && !isHdr<P>() && !a.procIsLinear) c = { hdrSrgbToLinear(c.r), hdrSrgbToLinear(c.g), hdrSrgbToLinear(c.b) };
            r += c.r; g += c.g; b += c.b;
            ++n;
        }
    cover = float(n) / float(nx * ny);
    if (!n) return { 0.0f, 0.0f, 0.0f };
    const float inv = 1.0f / float(n);
    return { r * inv, g * inv, b * inv };
}

// HDR 化の前に平らな所をならす。(u, v): 元画像の位置（見回す形式は片目の絵の位置）、step: 出力 1 画素が覆う元画像の画素数。
//   ならし方は元画像の画素ごとに決める（1 画素を大きく見せる拡大でも、画素の中は同じ値になる）
template <typename P> __device__ __forceinline__ float debandLimit() { return 4.0f / 255.0f; }
template <> __device__ __forceinline__ float debandLimit<ushort4>() { return 2.0f / 255.0f; }   // 10bit 以上は段が細かい
template <typename P>
__device__ __forceinline__ F3 debanded(const ViewArgs& a, bool sphere, float u, float v, float step, F3 c)
{
    const int ix = int(floorf(u)), iy = int(floorf(v));
    if (a.nearest) { u = float(ix) + 0.5f; v = float(iy) + 0.5f; }
    auto at = [&](float dx, float dy) -> HdrRgb {
        if (!sphere && a.small.ptr) {
            const F3 s = smallAt<P>(a.small, u + dx, v + dy);
            return { s.r, s.g, s.b };
        }
        const float4 q = sphere ? vrLinear(a, a.procLinear, u + dx, v + dy) : splitLinear(a.procLinear, u + dx, v + dy);
        return { q.x, q.y, q.z };
    };
    float radius = fminf(kDebandRadius, float(min(a.srcW, a.srcH)) / 45.0f) * fmaxf(step, 1.0f);
    if (a.compareOn) radius = fminf(radius, fmaxf(float(kCompareMargin) - 2.0f * step, 0.0f));   // 補正後は境目の手前にここまでしか書いていないことがある（縮小の読みの分を引く）
    const HdrRgb o = debandPixel(at, { c.r, c.g, c.b }, ix, iy, radius, debandLimit<P>());
    return { o.r, o.g, o.b };
}
template <> __device__ __forceinline__ F3 debanded<float4>(const ViewArgs&, bool, float, float, float, F3 c) { return c; }

constexpr float kGridLineW = 1.5f;   // タイルの境目の線の太さ（出力の画素）

// VR = false は普通の表示（VR の分岐を持たない）
// 必ず展開する（debanded も）: 関数の呼び出しが 1 つでも残ると、コンパイラが引数 a を画素ごとにローカルメモリへ写す（RENDER_CORE.md 10）
template <typename P, bool VR = false>
__device__ __forceinline__ void viewBody(const ViewArgs& a)
{
    const int ox = blockIdx.x * blockDim.x + threadIdx.x;
    const int oy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ox >= a.outW || oy >= a.outH) return;

    // この出力の画素が覆う元画像の範囲と、その中心
    const float stepX = a.sw / float(a.outW), stepY = a.sh / float(a.outH);
    const float x0 = a.sx + float(ox) * stepX, x1 = x0 + stepX;
    const float y0 = a.sy + float(oy) * stepY, y1 = y0 + stepY;
    const float cx = 0.5f * (x0 + x1), cy = 0.5f * (y0 + y1);
    // 同じ範囲を元画像の座標で（向きを直していなければ同じ）
    const bool sphere = VR && a.vr.proj != VR_FLAT;
    float ua, va, ub, vb;
    if (VR) {   // 立体の片目（VR_FLAT）の範囲。見回す形式はこの後で画素ごとに決める
        eyeToSource(a, x0 * a.vr.kx, y0 * a.vr.ky, ua, va);
        eyeToSource(a, x1 * a.vr.kx, y1 * a.vr.ky, ub, vb);
    } else {
        turnToSource(a.turn, float(a.srcW), float(a.srcH), x0, y0, ua, va);
        turnToSource(a.turn, float(a.srcW), float(a.srcH), x1, y1, ub, vb);
    }
    const float u0 = fminf(ua, ub), u1 = fmaxf(ua, ub), v0 = fminf(va, vb), v1 = fmaxf(va, vb);
    float cu = 0.5f * (u0 + u1), cv = 0.5f * (v0 + v1);
    const int   iu = clampi(int(floorf(cu)), 0, a.srcW - 1), iv = clampi(int(floorf(cv)), 0, a.srcH - 1);

    // 1) 比較表示: 境目の片側に補正前を出し、境目に線を引く（どちら側かは中心で決める）
    bool useOrig = false;
    if (a.compareOn) {
        const float d    = a.compareDir == 0 ? cx : cy;
        const float cut  = a.comparePos * float(a.compareDir == 0 ? a.dispW : a.dispH);
        const float half = 0.5f * fmaxf(a.compareLineW, a.compareDir == 0 ? stepX : stepY);
        if (fabsf(d - cut) <= half) {
            put(a, ox, oy, 1.0f, 1.0f, 1.0f);
            return;
        }
        useOrig = d < cut;
    }
    float eu = 0.0f, ev = 0.0f, cover = 1.0f;   // 見回す形式: 片目の絵の位置と、映像のある割合
    F3 c = sphere ? vrFiltered<P>(a, useOrig, ox, oy, eu, ev, cover)
         : !useOrig && a.small.ptr ? smallAt<P>(a.small, cu, cv)
         : a.nearest ? graded<P>(a, useOrig, fetch<P>(useOrig ? a.orig : a.proc, iu, iv))
                     : filtered<P>(a, useOrig, u0, u1, v0, v1);
    if (sphere) {
        if (cover <= 0.0f) { put(a, ox, oy, 0.0f, 0.0f, 0.0f); return; }   // 映像の無い向き
        eyeToSource(a, eu, ev, cu, cv);
    }
    const F3 src = c;
    const float peak = peakOf<P>(a, useOrig);
    if (expands(a, useOrig)) c = sphere ? debanded<P>(a, true, eu, ev, 1.0f, c) : debanded<P>(a, false, cu, cv, fmaxf(u1 - u0, v1 - v0), c);
    c = toDisplay<P>(a, useOrig, peak, c);
    const float luma = 0.2126f * c.r + 0.7152f * c.g + 0.0722f * c.b;
    const float zl = judgeLuma<P>(a, peak, src, luma);

    // 1.5) 透明な所の市松模様。処理後の画像は A を持たないので、アルファは処理前から読む。チャンネル表示では足さない（値を見るため）
    bool clear = false;
    if (a.checkerOn && a.channel < 0) {
        const float A = sphere ? vrLinear(a, a.origLinear, eu, ev).w
                      : a.nearest ? fetchAlpha<P>(a.orig, iu, iv)
                                  : filteredAlpha(a.origLinear, u0, u1, v0, v1, a.maxTaps);
        const int k = (int(floorf(cx / stepX / a.checkerCell)) + int(floorf(cy / stepY / a.checkerCell))) & 1;
        const float v = (k ? 0.60f : 0.80f) * (1.0f - A);
        c = { c.r + v, c.g + v, c.b + v };
        clear = A < 0.01f;
    }

    // 2) チャンネル: R / G / B / 輝度のどれか 1 つを白黒で
    if      (a.channel == 0) c = { c.r, c.r, c.r };
    else if (a.channel == 1) c = { c.g, c.g, c.g };
    else if (a.channel == 2) c = { c.b, c.b, c.b };
    else if (a.channel == 3) c = { luma, luma, luma };

    // 3) ゼブラ: 輝度（チャンネル表示前の色）が上限以上 → 黒、下限以下 → 青の斜め縞。
    //    縞の向きは旧版（GL の y は下から数える: x + (H − y)）と同じ
    if (a.zebraOn && !clear) {   // 完全に透明な所は黒つぶれと数えない
        const float along = cx + (float(a.dispH) - cy) + (VR ? 1024.0f * a.zebraPeriod : 0.0f);   // VR は余白で負になる分をずらす
        const bool stripe = fmodf(along, a.zebraPeriod) < a.zebraPeriod * 0.5f;
        if (stripe && a.zebraHighOn && zl >= a.zebraHigh)     c = { 0.0f, 0.0f, 0.0f };
        else if (stripe && a.zebraLowOn && zl <= a.zebraLow)  c = { 0.15f, 0.45f, 1.0f };
    }

    // 4) タイル境界: 境界をまたぐ差が両側の内側の差より不自然に大きい所を色で強調（補正前で判定）
    if (a.seamOn) {
        const int px = int(floorf(cu)), py = int(floorf(cv));
        float score = 0.0f;
        if (a.tileCols > 1 && a.tileW > 0) {   // 縦の境界（列の切れ目）
            const int bx = int(floorf(float(px) / float(a.tileW) + 0.5f)) * a.tileW;   // 最寄りの切れ目
            if (bx > 0 && bx < a.srcW && abs(px - bx) < a.seamBand)
                score = fmaxf(score, seamScore<P>(a, bx, py, 1, 0, 0, 1));
        }
        if (a.tileRows > 1 && a.tileH > 0) {   // 横の境界（行の切れ目）
            const int by = int(floorf(float(py) / float(a.tileH) + 0.5f)) * a.tileH;
            if (by > 0 && by < a.srcH && abs(py - by) < a.seamBand)
                score = fmaxf(score, seamScore<P>(a, px, by, 0, 1, 1, 0));
        }
        if (score > a.seamThr) {
            const float k = clamp01((score - a.seamThr) / fmaxf(a.seamThr, 0.01f) * 0.5f + 0.5f);
            c = { c.r + (a.seamColor[0] - c.r) * k, c.g + (a.seamColor[1] - c.g) * k, c.b + (a.seamColor[2] - c.b) * k };
        }
    }

    // 5) 画面のガンマ（見え方だけ。ゼブラなどの判定はかける前の値）
    if (a.outGamma > 0.0f && !toExt(a, useOrig)) {
        c = { powf(clamp01(c.r), a.outGamma), powf(clamp01(c.g), a.outGamma), powf(clamp01(c.b), a.outGamma) };
        if (a.outSrgb) c = { hdrSrgbCurve(c.r), hdrSrgbCurve(c.g), hdrSrgbCurve(c.b) };
    }
    // 6) タイルの境目の線（VR・立体。QML の線と同じ濃さ）
    if (VR && a.gridOn && (sphere ? vrTileLine(a.vr, a.turn, float(a.srcW), float(a.srcH), a.tileCols, a.tileRows, kGridLineW, float(ox) + 0.5f, float(oy) + 0.5f, 1.0f, 1.0f)
                                  : vrTileLine(a.vr, a.turn, float(a.srcW), float(a.srcH), a.tileCols, a.tileRows, kGridLineW, cx, cy, stepX, stepY))) {
        constexpr float k = 0.85f;
        c = { c.r + (a.gridColor[0] - c.r) * k, c.g + (a.gridColor[1] - c.g) * k, c.b + (a.gridColor[2] - c.b) * k };
    }
    if (sphere && cover < 1.0f) c = { c.r * cover, c.g * cover, c.b * cover };
    put(a, ox, oy, c.r, c.g, c.b);
}

// HMD の片目（RENDER_CORE.md 10）。値はリニア（1.0 = SDR の白）。表示ツールは無い
//   viewBody と分ける: 表示ツールの分がいらず、90 Hz で両目を描くので小さく保つ
template <typename P>
__device__ __forceinline__ void hmdBody(const ViewArgs& a)
{
    const int ox = blockIdx.x * blockDim.x + threadIdx.x, oy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ox >= a.outW || oy >= a.outH) return;
    float u, v, cover;
    F3 c = vrFiltered<P, true>(a, false, ox, oy, u, v, cover);
    if (isHdr<P>() || a.sdrPrim != HDR_PRIM_BT709) {   // SDR への圧縮と原色の変換は、SDR の値（sRGB のカーブ）を返す
        if (!isHdr<P>()) c = { hdrSrgbCurve(c.r), hdrSrgbCurve(c.g), hdrSrgbCurve(c.b) };
        c = toDisplay<P>(a, false, peakOf<P>(a, false), c);
        c = { hdrSrgbToLinear(c.r), hdrSrgbToLinear(c.g), hdrSrgbToLinear(c.b) };
    }
    surf2Dwrite(half4(clamp01(c.r) * cover, clamp01(c.g) * cover, clamp01(c.b) * cover), a.out, (a.outX + ox) * int(sizeof(ushort4)), oy);
}

// HMD 用の縮めた画像（1/k）。向き・リニアの RGBA16F に書く。SDR 素材は 1 画素ずつリニアに直して平均する
//   （sRGB のカーブのまま平均すると、細かい模様が暗くなる）
template <bool HDR>
__device__ __forceinline__ void hmdShrinkBody(const SplitTex& src, cudaSurfaceObject_t out, int w, int h, int k)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    float r = 0.0f, g = 0.0f, b = 0.0f;
    // k × k 画素は 1 枚の面に収まる（面の境目は k の倍数。幅・高さは 2k で割り切れる）。番号で引くと引数がローカルメモリに写るので、分岐で選ぶ
    const int p = src.g.split() ? src.g.planeOf(x * k, y * k) : 0;
    const cudaTextureObject_t t = p == 0 ? src.t[0] : p == 1 ? src.t[1] : p == 2 ? src.t[2] : src.t[3];
    const int x0 = src.g.split() ? src.g.localX(x * k) : x * k, y0 = src.g.split() ? src.g.localY(y * k) : y * k;
    for (int j = 0; j < k; ++j)
        for (int i = 0; i < k; ++i) {
            const float4 q = tex2D<float4>(t, float(x0 + i) + 0.5f, float(y0 + j) + 0.5f);
            if (HDR) { r += q.x; g += q.y; b += q.z; }
            else { r += hdrSrgbToLinear(q.x); g += hdrSrgbToLinear(q.y); b += hdrSrgbToLinear(q.z); }
        }
    const float inv = 1.0f / float(k * k);
    surf2Dwrite(half4(r * inv, g * inv, b * inv), out, x * int(sizeof(ushort4)), y);
}

} // namespace
} // namespace dispgpu

// 8bit 経路（処理後・処理前が RGBA8）/ 10bit 経路（RGBA16）/ HDR 素材（RGBA16F）。出力はどれも RGBA16F
extern "C" __global__ void __launch_bounds__(dispgpu::kViewBX * dispgpu::kViewBY)
display_view_rgba8_kernel(dispgpu::ViewArgs a)  { dispgpu::viewBody<uchar4>(a); }

extern "C" __global__ void __launch_bounds__(dispgpu::kViewBX * dispgpu::kViewBY)
display_view_rgba16_kernel(dispgpu::ViewArgs a) { dispgpu::viewBody<ushort4>(a); }

extern "C" __global__ void __launch_bounds__(dispgpu::kViewBX * dispgpu::kViewBY)
display_view_rgba16f_kernel(dispgpu::ViewArgs a) { dispgpu::viewBody<float4>(a); }

// VR・立体（a.vr.on）
extern "C" __global__ void __launch_bounds__(dispgpu::kViewBX * dispgpu::kViewBY)
display_view_vr_rgba8_kernel(dispgpu::ViewArgs a)  { dispgpu::viewBody<uchar4, true>(a); }

extern "C" __global__ void __launch_bounds__(dispgpu::kViewBX * dispgpu::kViewBY)
display_view_vr_rgba16_kernel(dispgpu::ViewArgs a) { dispgpu::viewBody<ushort4, true>(a); }

extern "C" __global__ void __launch_bounds__(dispgpu::kViewBX * dispgpu::kViewBY)
display_view_vr_rgba16f_kernel(dispgpu::ViewArgs a) { dispgpu::viewBody<float4, true>(a); }

// HMD の片目
extern "C" __global__ void __launch_bounds__(dispgpu::kViewBX * dispgpu::kViewBY)
display_view_hmd_rgba8_kernel(dispgpu::ViewArgs a)   { dispgpu::hmdBody<uchar4>(a); }

extern "C" __global__ void __launch_bounds__(dispgpu::kViewBX * dispgpu::kViewBY)
display_view_hmd_rgba16_kernel(dispgpu::ViewArgs a)  { dispgpu::hmdBody<ushort4>(a); }

extern "C" __global__ void __launch_bounds__(dispgpu::kViewBX * dispgpu::kViewBY)
display_view_hmd_rgba16f_kernel(dispgpu::ViewArgs a) { dispgpu::hmdBody<float4>(a); }

extern "C" __global__ void __launch_bounds__(dispgpu::kViewBX * dispgpu::kViewBY)
hmd_shrink_sdr_kernel(SplitTex src, cudaSurfaceObject_t out, int w, int h, int k)  { dispgpu::hmdShrinkBody<false>(src, out, w, h, k); }

extern "C" __global__ void __launch_bounds__(dispgpu::kViewBX * dispgpu::kViewBY)
hmd_shrink_hdr_kernel(SplitTex src, cudaSurfaceObject_t out, int w, int h, int k) { dispgpu::hmdShrinkBody<true>(src, out, w, h, k); }

// 見えている画面を画像保存する: display_view の出力（RGBA16F。SDR の 0..1）→ RGBA8 / RGBA16
extern "C" __global__ void display_view_pack_kernel(cudaSurfaceObject_t src, uint8_t* dst, size_t pitch, int width, int height, int is16)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    ushort4 h;
    surf2Dread(&h, src, x * int(sizeof(ushort4)), y);
    const float r = dispgpu::clamp01(half2f(h.x)), g = dispgpu::clamp01(half2f(h.y)), b = dispgpu::clamp01(half2f(h.z));
    uint8_t* row = dst + size_t(y) * pitch;
    if (is16) reinterpret_cast<ushort4*>(row)[x] = make_ushort4((unsigned short)(r * 65535.0f + 0.5f), (unsigned short)(g * 65535.0f + 0.5f),
                                                                (unsigned short)(b * 65535.0f + 0.5f), 65535);
    else      reinterpret_cast<uchar4*>(row)[x] = make_uchar4((unsigned char)(r * 255.0f + 0.5f), (unsigned char)(g * 255.0f + 0.5f),
                                                              (unsigned char)(b * 255.0f + 0.5f), 255);
}

// 速さ重視のフィルタ用の小さい画像を作る（dst は a.small と同じ並びの線形バッファ）
extern "C" __global__ void display_shrink_rgba8_kernel(dispgpu::ViewArgs a, void* dst)   { dispgpu::shrinkBody<uchar4>(a, dst); }
extern "C" __global__ void display_shrink_rgba16_kernel(dispgpu::ViewArgs a, void* dst)  { dispgpu::shrinkBody<ushort4>(a, dst); }
extern "C" __global__ void display_shrink_rgba16f_kernel(dispgpu::ViewArgs a, void* dst) { dispgpu::shrinkBody<float4>(a, dst); }
