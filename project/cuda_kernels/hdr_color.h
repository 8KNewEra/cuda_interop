// ==============================================================
// HDR 素材（PQ / HLG）の色の計算（docs/PLAN_HDR.md）
//   全解像度の入力（RGBA16F）に入れる値: BT.2020 のリニア。1.0 = SDR の白 = 203 nit（BT.2408）、10000 nit = 49.26
//     デコードの変換が PQ / HLG の信号からここへ直す（hdrToLinear）
//   SDR で出すとき（hdrToSdr）: 1.0 まで圧縮（hdrFit）→ BT.709 の色（はみ出しは切る）→ sRGB のカーブ → 0..1
//   HDR で出すとき（hdrToExt）: BT.709 の色 → 0..1 の外まで延ばした sRGB のカーブ。1.0 = UI の白（PQ には DxgiSwapChain が直す）。
//     「モニターに合わせる」なら、その前に hdrFit でモニターの最大まで圧縮する（docs/RENDER_CORE.md 1.5）
//   HDR のまま書き出すとき（hdrFromLinear）: リニア → PQ / HLG の信号（hdrToLinear の逆）。圧縮しない
//   カーネル（decode_10bit / decode_cpu / display_view / hdr_sdr / encode_10bit）と C++ の両方から読む。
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
// 素材の原色（DecodeInfo::hdr_prim）。BT.2020 でなければ、読み込むときに BT.2020 へ直す
enum HdrPrim { HDR_PRIM_BT2020 = 0, HDR_PRIM_BT709 = 1, HDR_PRIM_P3 = 2 };   // P3 は白が D65 のもの
// デコードの変換カーネルへ渡す素材の情報
struct HdrSource { int trc, prim; };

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

HDR_HD float hlgFromScene(float s)
{
    s = hdrClamp01(s);
    return s <= 1.0f / 12.0f ? sqrtf(3.0f * s) : 0.17883277f * logf(12.0f * s - 0.28466892f) + 0.55991073f;
}

// リニアの色の原色を素材のもの → BT.2020 に
HDR_HD HdrRgb hdrPrimTo2020(HdrRgb c, int prim)
{
    if (prim == HDR_PRIM_P3)
        return { 0.753833f * c.r + 0.198597f * c.g + 0.047570f * c.b,
                 0.045744f * c.r + 0.941777f * c.g + 0.012479f * c.b,
                 fmaxf(-0.001210f * c.r + 0.017602f * c.g + 0.983609f * c.b, 0.0f) };
    if (prim == HDR_PRIM_BT709)
        return { 0.627404f * c.r + 0.329283f * c.g + 0.043313f * c.b,
                 0.069097f * c.r + 0.919540f * c.g + 0.011362f * c.b,
                 0.016391f * c.r + 0.088013f * c.g + 0.895595f * c.b };
    return c;
}

// 素材の信号（R'G'B'、0..1）→ BT.2020 のリニア（1.0 = 203 nit）
HDR_HD HdrRgb hdrToLinear(float r, float g, float b, HdrSource src)
{
    if (src.trc == HDR_TRC_HLG) {
        // OOTF（BT.2100。1000 nit のモニターなので γ = 1.2）
        const HdrRgb s = hdrPrimTo2020({ hlgToScene(r), hlgToScene(g), hlgToScene(b) }, src.prim);
        const float y = 0.2627f * s.r + 0.6780f * s.g + 0.0593f * s.b;
        const float k = y > 0.0f ? powf(y, 0.2f) * (kHdrDefaultPeakNit / kHdrWhiteNit) : 0.0f;
        return { s.r * k, s.g * k, s.b * k };
    }
    const float k = kHdrPqMaxNit / kHdrWhiteNit;
    return hdrPrimTo2020({ pqToLinear(r) * k, pqToLinear(g) * k, pqToLinear(b) * k }, src.prim);
}

// BT.2020 のリニア（1.0 = 203 nit）→ BT.2020 の信号（0..1）。trc: 書き出す伝達特性。hdrToLinear の逆
HDR_HD HdrRgb hdrFromLinear(HdrRgb c, int trc)
{
    if (trc == HDR_TRC_HLG) {
        const float k = kHdrWhiteNit / kHdrDefaultPeakNit;
        const HdrRgb d = { fmaxf(c.r, 0.0f) * k, fmaxf(c.g, 0.0f) * k, fmaxf(c.b, 0.0f) * k };   // 1.0 = 1000 nit
        const float y = 0.2627f * d.r + 0.6780f * d.g + 0.0593f * d.b;                          // = シーンの輝度の 1.2 乗
        const float s = y > 0.0f ? powf(y, -0.2f / 1.2f) : 0.0f;
        return { hlgFromScene(d.r * s), hlgFromScene(d.g * s), hlgFromScene(d.b * s) };
    }
    const float k = kHdrWhiteNit / kHdrPqMaxNit;
    return { linearToPq(c.r * k), linearToPq(c.g * k), linearToPq(c.b * k) };
}

// BT.2390 の EETF: 明るさ v を、最大 peak の素材から最大 dst の画面へ縮める（どれも 1.0 = 203 nit）。
//   peak <= dst なら dst で切るだけ。暗い所（ks まで）は変えない
HDR_HD float hdrCompress(float v, float peak, float dst)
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

// 最大 dst に収める（リニアのまま。RGB の最大値を圧縮し、3 色に同じ倍率をかけて色相を保つ）。SDR は dst = 1.0
HDR_HD HdrRgb hdrFit(HdrRgb c, float peak, float dst)
{
    const float m = fmaxf(c.r, fmaxf(c.g, c.b));
    const float s = m > 0.0f ? hdrCompress(m, peak, dst) / m : 0.0f;
    return { c.r * s, c.g * s, c.b * s };
}

// リニアの色の原色を BT.2020 → BT.709 に。BT.709 の外の色は負の値になる
HDR_HD HdrRgb hdr2020To709(HdrRgb c)
{
    return {  1.660491f * c.r - 0.587641f * c.g - 0.072850f * c.b,
             -0.124550f * c.r + 1.132900f * c.g - 0.008349f * c.b,
             -0.018151f * c.r - 0.100579f * c.g + 1.118730f * c.b };
}

HDR_HD float hdrSrgbCurve(float v)
{
    v = hdrClamp01(v);
    return v <= 0.0031308f ? 12.92f * v : 1.055f * powf(v, 1.0f / 2.4f) - 0.055f;
}

HDR_HD float hdrSrgbToLinear(float e)
{
    e = hdrClamp01(e);
    return e <= 0.04045f ? e / 12.92f : powf((e + 0.055f) / 1.055f, 2.4f);
}

// 原色が BT.709 でない SDR 素材の値（0..1）→ BT.709 の値（画面に出すときだけ。docs/RENDER_CORE.md 1.8）。BT.709 からはみ出す色は切る。
//   白・グレーは変わらない。カーブはモニターが読むもの（sRGB）とみなす
HDR_HD HdrRgb sdrTo709(HdrRgb c, int prim)
{
    const HdrRgb v = hdr2020To709(hdrPrimTo2020({ hdrSrgbToLinear(c.r), hdrSrgbToLinear(c.g), hdrSrgbToLinear(c.b) }, prim));
    return { hdrSrgbCurve(v.r), hdrSrgbCurve(v.g), hdrSrgbCurve(v.b) };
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
    const HdrRgb v = hdr2020To709({ c.r * scale, c.g * scale, c.b * scale });
    return { hdrExtCurve(v.r), hdrExtCurve(v.g), hdrExtCurve(v.b) };
}

// BT.2020 のリニア（1.0 = 203 nit）→ SDR の値（BT.709、sRGB のカーブ、0..1）。peak: 素材の最大の明るさ ÷ 203
HDR_HD HdrRgb hdrToSdr(HdrRgb c, float peak)
{
    const HdrRgb v = hdr2020To709(hdrFit(c, peak, 1.0f));
    return { hdrSrgbCurve(v.r), hdrSrgbCurve(v.g), hdrSrgbCurve(v.b) };
}

#endif // HDR_COLOR_H
