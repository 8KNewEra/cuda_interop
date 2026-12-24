// ==============================================================
// HDR 素材（PQ / HLG）の色の計算（docs/PLAN_HDR.md）
//   全解像度の入力（RGBA16F）に入れる値: BT.2020 のリニア。1.0 = SDR の白 = 203 nit（BT.2408）、10000 nit = 49.26
//     デコードの変換が PQ / HLG の信号からここへ直す（hdrToLinear）
//   SDR で出すとき（hdrToSdr）: 明るさの圧縮（BT.2390 の EETF を RGB の最大値にかけ、3 色に同じ倍率）
//     → BT.709 の色域（はみ出した色は 0..1 に切る）→ sRGB のカーブ → 0..1
//   HDR で出すとき（hdrToExt。「モニターに合わせる」なら、その前に hdrFit でモニターの最大まで圧縮する）: BT.709 の色で、0..1 の外まで延ばした sRGB のカーブの値にする（1.0 = UI の白。DxgiSwapChain が PQ に直す）
//   カーネル（decode_10bit / decode_cpu / display_view / hdr_view）と C++ の両方から読む。
//   ホストでも同じ式を動かせる（Qt・FFmpeg に依存しない）
// ==============================================================
#ifndef HDR_COLOR_H
#define HDR_COLOR_H

#include <math.h>

#ifdef __CUDACC__
#define HDR_HD __host__ __device__ __forceinline__
#else
#define HDR_HD inline
#endif

// 素材の伝達特性（DecodeInfo::hdr_trc。decode_thread::set_color_info が決める）
enum HdrTrc { HDR_TRC_NONE = 0, HDR_TRC_PQ = 1, HDR_TRC_HLG = 2 };

constexpr float kHdrWhiteNit   = 203.0f;     // 1.0 にする明るさ
constexpr float kHdrPqMaxNit   = 10000.0f;
constexpr float kHdrDefaultPeakNit = 1000.0f;   // 素材に最大の明るさの情報が無いとき。HLG は常にこれ（BT.2100 の基準のモニター）

struct HdrRgb { float r, g, b; };

HDR_HD float hdrClamp01(float v) { return fminf(fmaxf(v, 0.0f), 1.0f); }

// PQ（SMPTE ST 2084）: 信号 0..1 → 明るさ 0..1（1 = 10000 nit）
HDR_HD float pqToLinear(float e)
{
    const float p = powf(hdrClamp01(e), 1.0f / 78.84375f);
    const float n = fmaxf(p - 0.8359375f, 0.0f);
    return powf(n / (18.8515625f - 18.6875f * p), 1.0f / 0.1593017578125f);
}
HDR_HD float linearToPq(float y)
{
    const float p = powf(hdrClamp01(y), 0.1593017578125f);
    return powf((0.8359375f + 18.8515625f * p) / (1.0f + 18.6875f * p), 78.84375f);
}

// HLG（ARIB STD-B67）: 信号 0..1 → シーンの光 0..1
HDR_HD float hlgToScene(float e)
{
    e = hdrClamp01(e);
    return e <= 0.5f ? e * e / 3.0f : (expf((e - 0.55991073f) / 0.17883277f) + 0.28466892f) / 12.0f;
}

// 素材の信号（BT.2020 の R'G'B'、0..1）→ BT.2020 のリニア（1.0 = 203 nit）
HDR_HD HdrRgb hdrToLinear(float r, float g, float b, int trc)
{
    if (trc == HDR_TRC_HLG) {
        // OOTF（BT.2100。1000 nit のモニターなので γ = 1.2）
        const HdrRgb s = { hlgToScene(r), hlgToScene(g), hlgToScene(b) };
        const float y = 0.2627f * s.r + 0.6780f * s.g + 0.0593f * s.b;
        const float k = y > 0.0f ? powf(y, 0.2f) * (kHdrDefaultPeakNit / kHdrWhiteNit) : 0.0f;
        return { s.r * k, s.g * k, s.b * k };
    }
    const float k = kHdrPqMaxNit / kHdrWhiteNit;
    return { pqToLinear(r) * k, pqToLinear(g) * k, pqToLinear(b) * k };
}

// BT.2390 の EETF: 明るさ v（1.0 = 203 nit）を、最大 peak の素材から最大 dst の画面へ縮める（SDR は dst = 1.0）。
//   peak <= dst なら dst で切るだけ。暗い所（ks まで）は変えない
HDR_HD float hdrCompress(float v, float peak, float dst = 1.0f)
{
    if (v <= 0.0f) return 0.0f;
    if (peak <= dst) return fminf(v, dst);
    const float k     = kHdrWhiteNit / kHdrPqMaxNit;
    const float pqMax = linearToPq(peak * k);
    const float e1    = fminf(linearToPq(v * k) / pqMax, 1.0f);
    const float maxL  = linearToPq(dst * k) / pqMax;      // 画面の最大（素材の最大を 1 として）
    const float ks    = fmaxf(1.5f * maxL - 0.5f, 0.0f);  // ここまではそのまま
    if (e1 <= ks) return fminf(v, dst);
    const float t = (e1 - ks) / (1.0f - ks), t2 = t * t, t3 = t2 * t;
    const float e2 = (2.0f * t3 - 3.0f * t2 + 1.0f) * ks + (t3 - 2.0f * t2 + t) * (1.0f - ks) + (3.0f * t2 - 2.0f * t3) * maxL;
    return fminf(pqToLinear(e2 * pqMax) / k, dst);
}

// モニターの最大 dst に収める（リニアのまま。RGB の最大値を圧縮し、3 色に同じ倍率）
HDR_HD HdrRgb hdrFit(HdrRgb c, float peak, float dst)
{
    const float m = fmaxf(c.r, fmaxf(c.g, c.b));
    const float s = m > 0.0f ? hdrCompress(m, peak, dst) / m : 0.0f;
    return { c.r * s, c.g * s, c.b * s };
}

HDR_HD float hdrSrgbCurve(float v)
{
    v = hdrClamp01(v);
    return v <= 0.0031308f ? 12.92f * v : 1.055f * powf(v, 1.0f / 2.4f) - 0.055f;
}

// 0..1 の外まで延ばした sRGB のカーブ（負の値は符号を付け直す）
HDR_HD float hdrExtCurve(float v)
{
    const float a = fabsf(v);
    const float e = a <= 0.0031308f ? 12.92f * a : 1.055f * powf(a, 1.0f / 2.4f) - 0.055f;
    return v < 0.0f ? -e : e;
}

// BT.2020 のリニア（1.0 = 203 nit）→ HDR の canvas の値。scale: 203 ÷ UI の白（nit）。
//   UI の白より明るい所は 1.0 を超え、BT.709 の外の色は負の値になる
HDR_HD HdrRgb hdrToExt(HdrRgb c, float scale)
{
    const float r = c.r * scale, g = c.g * scale, b = c.b * scale;
    return { hdrExtCurve( 1.660491f * r - 0.587641f * g - 0.072850f * b),
             hdrExtCurve(-0.124550f * r + 1.132900f * g - 0.008349f * b),
             hdrExtCurve(-0.018151f * r - 0.100579f * g + 1.118730f * b) };
}

// BT.2020 のリニア（1.0 = 203 nit）→ SDR の値（BT.709、sRGB のカーブ、0..1）。peak: 素材の最大の明るさ ÷ 203
HDR_HD HdrRgb hdrToSdr(HdrRgb c, float peak)
{
    const float m = fmaxf(c.r, fmaxf(c.g, c.b));
    const float s = m > 0.0f ? hdrCompress(m, peak) / m : 0.0f;
    const float r = c.r * s, g = c.g * s, b = c.b * s;
    return { hdrSrgbCurve( 1.660491f * r - 0.587641f * g - 0.072850f * b),
             hdrSrgbCurve(-0.124550f * r + 1.132900f * g - 0.008349f * b),
             hdrSrgbCurve(-0.018151f * r - 0.100579f * g + 1.118730f * b) };
}

#endif // HDR_COLOR_H
