// ==============================================================
// SDR 素材の補正（画像補正・色補正・トーンカーブ）の 1 画素の式。HDR 素材は hdr_grade.h
//   読むカーネル: decode_8bit.cu / decode_10bit.cu（変換しながら補正。再生・一時停止・書き出し）、proc_filters.cu（全解像度の処理パス）
//   どこでかけても同じ値になるよう、補正の前も後も画素の形式（RGBA8 / RGBA16）へ丸める（correctPx）
// ==============================================================
#ifndef PROC_COLOR_CUH
#define PROC_COLOR_CUH

#include "proc_filters.h"   // ColorArgs

namespace procgpu {
namespace {

template <typename P> struct Px;
template <> struct Px<uchar4>  { static constexpr float kMax = 255.0f; };
template <> struct Px<ushort4> { static constexpr float kMax = 65535.0f; };

struct F3 { float r, g, b; };

__device__ __forceinline__ float clamp01(float v) { return fminf(fmaxf(v, 0.0f), 1.0f); }

template <typename P>
__device__ __forceinline__ F3 toF(P v)
{
    const float k = 1.0f / Px<P>::kMax;
    return { v.x * k, v.y * k, v.z * k };
}

// GL の float → 正規化整数と同じ（0..1 に収めて最も近い段へ）
__device__ __forceinline__ uchar4 fromF(F3 c, uchar4*)
{
    return make_uchar4((unsigned char)__float2uint_rn(clamp01(c.r) * 255.0f), (unsigned char)__float2uint_rn(clamp01(c.g) * 255.0f),
                       (unsigned char)__float2uint_rn(clamp01(c.b) * 255.0f), 255);
}
__device__ __forceinline__ ushort4 fromF(F3 c, ushort4*)
{
    return make_ushort4((unsigned short)__float2uint_rn(clamp01(c.r) * 65535.0f), (unsigned short)__float2uint_rn(clamp01(c.g) * 65535.0f),
                        (unsigned short)__float2uint_rn(clamp01(c.b) * 65535.0f), 65535);
}

// GLSL の smoothstep / mix
__device__ __forceinline__ float smoothstepf(float e0, float e1, float x)
{
    const float t = clamp01((x - e0) / (e1 - e0));
    return t * t * (3.0f - 2.0f * t);
}
__device__ __forceinline__ float mixf(float a, float b, float t) { return a * (1.0f - t) + b * t; }
__device__ __forceinline__ float lumaf(F3 c) { return 0.2126f * c.r + 0.7152f * c.g + 0.0722f * c.b; }   // Rec.709

// トーンカーブ: 1D テクスチャの線形補間（テクセルの中心 (c × 255 + 0.5) / 256 で読む）と同じ = 表の c × 255 の位置を補間
__device__ __forceinline__ float curveAt(const float* t, float c, int ch)
{
    const float f  = clamp01(c) * 255.0f;
    const int   lo = min(int(f), 255), hi = min(lo + 1, 255);
    const float a  = t[lo * 3 + ch], b = t[hi * 3 + ch];
    return a + (b - a) * (f - float(lo));
}

// パスの間の形式（RGBA8 / RGBA16）へ丸めた値（GL の FBO に書いて読み直したのと同じ）
template <typename P>
__device__ __forceinline__ F3 quantize(F3 c) { return toF(fromF(c, (P*)nullptr)); }

// ---- colorcorrect（1 画素）----
__device__ __forceinline__ F3 applyColor(F3 c, const ColorArgs& a)
{
    if (a.toneOn) {
        c.r += a.brightness; c.g += a.brightness; c.b += a.brightness;
        c.r = clamp01((c.r - 0.5f) * a.contrast + 0.5f);
        c.g = clamp01((c.g - 0.5f) * a.contrast + 0.5f);
        c.b = clamp01((c.b - 0.5f) * a.contrast + 0.5f);
        // シャドウ / ハイライト: 輝度で暗部・明部を分け、その部分だけ明るさを足し引きする
        const float lum = lumaf(c);
        const float ws  = 1.0f - smoothstepf(0.0f, 0.5f, lum);
        const float wh  = smoothstepf(0.5f, 1.0f, lum);
        const float d   = (a.shadows * ws + a.highlights * wh) * 0.35f;
        c.r = clamp01(c.r + d); c.g = clamp01(c.g + d); c.b = clamp01(c.b + d);
        const float e = 1.0f / fmaxf(a.gamma, 0.01f);
        c.r = __powf(c.r, e); c.g = __powf(c.g, e); c.b = __powf(c.b, e);
    }
    if (a.rgbOn) {
        c.r = clamp01(c.r * a.wb[0] * a.gain[0] + a.offset[0]);
        c.g = clamp01(c.g * a.wb[1] * a.gain[1] + a.offset[1]);
        c.b = clamp01(c.b * a.wb[2] * a.gain[2] + a.offset[2]);
        c.r = __powf(c.r, 1.0f / fmaxf(a.rgbGamma[0], 0.01f));
        c.g = __powf(c.g, 1.0f / fmaxf(a.rgbGamma[1], 0.01f));
        c.b = __powf(c.b, 1.0f / fmaxf(a.rgbGamma[2], 0.01f));
        const float lum = lumaf(c);
        c.r = mixf(lum, c.r, a.saturation); c.g = mixf(lum, c.g, a.saturation); c.b = mixf(lum, c.b, a.saturation);
    }
    if (a.curveOn && a.curve) {
        c.r = curveAt(a.curve, c.r, 0);
        c.g = curveAt(a.curve, c.g, 1);
        c.b = curveAt(a.curve, c.b, 2);
    }
    return c;
}

// 画素（RGBA8 / RGBA16）→ 補正した画素。A は不透明
template <typename P>
__device__ __forceinline__ P correctPx(P v, const ColorArgs& a) { return fromF(applyColor(toF(v), a), (P*)nullptr); }

} // namespace
} // namespace procgpu

#endif // PROC_COLOR_CUH
