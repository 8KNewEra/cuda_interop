// ==============================================================
// HDR 化: SDR 素材を、HDR のモニターで明るい所だけ伸ばして出す（docs/RENDER_CORE.md 1.10）。表示だけに効く
//   暗い所と中間は普通の SDR の表示と同じ明るさ、白がモニターの最大になる。色の比は保つ
//   伸ばすと隣り合う段の差も広がり、空などに縞が見えやすくなるので、伸ばす前に平らな所をならす（debandPixel）
//   display_view.cu が使う。ホストでも同じ式を動かせる
// ==============================================================
#ifndef SDR_EXPAND_H
#define SDR_EXPAND_H

#include <stdint.h>
#include "hdr_color.h"

constexpr float kExpandKnee       = 4.0f;    // 大きいほど、明るい所だけを伸ばす
constexpr float kExpandSaturation = 0.05f;   // 強さ 1 のときに色を濃くする割合
constexpr float kDebandRadius     = 48.0f;   // ならすときに見る距離（元画像の画素。縮小表示では画面の画素）

// SDR の値（0..1）→ HDR の canvas の値（1.0 = UI の白）。
//   gamma: 画面のガンマ（sdrToExt と同じ）。strength: 0..1（0 なら sdrToExt と同じ）。peak: 白をどこまで明るくするか ÷ UI の白（1 以上）
HDR_HD HdrRgb sdrExpand(HdrRgb c, int prim, float gamma, float strength, float peak)
{
    const HdrRgb l = gamma > 0.0f ? HdrRgb{ powf(hdrClamp01(c.r), gamma), powf(hdrClamp01(c.g), gamma), powf(hdrClamp01(c.b), gamma) }
                                  : HdrRgb{ hdrSrgbToLinear(c.r), hdrSrgbToLinear(c.g), hdrSrgbToLinear(c.b) };
    const HdrRgb p = hdrPrimTo2020(l, prim);
    const float  y = hdrLuma2020(p);
    // 明るさは輝度が主。鮮やかな色（輝度が低い）も少し光るように、いちばん強い色を 1/4 混ぜる
    const float  v = powf(0.75f * y + 0.25f * fmaxf(l.r, fmaxf(l.g, l.b)), kExpandKnee / 2.2f);
    const float  k = powf(peak, strength * v), s = 1.0f + kExpandSaturation * strength;
    return hdrToExt({ fminf(fmaxf(y + (p.r - y) * s, 0.0f) * k, peak), fminf(fmaxf(y + (p.g - y) * s, 0.0f) * k, peak),
                      fminf(fmaxf(y + (p.b - y) * s, 0.0f) * k, peak) }, 1.0f);
}

// 画素ごとに決まった乱数（0..1）。元画像の位置で決めるので、止まった絵はちらつかない
HDR_HD float pixelNoise(int x, int y, uint32_t salt)
{
    uint32_t h = uint32_t(x) * 0x9E3779B1u ^ uint32_t(y) * 0x85EBCA77u ^ salt * 0xC2B2AE3Du;
    h ^= h >> 15; h *= 0x2C1B3C6Du;
    h ^= h >> 12; h *= 0x297A2D39u;
    h ^= h >> 15;
    return float(h >> 8) / 16777216.0f;
}

// 平らな所をならす: まわりの 4 点（画素ごとに違う向きと距離）と c の差がどれも limit の半分までなら 4 点の平均に、limit で c のまま。
//   細かい模様や輪郭は、どれかの点の差が大きくなるので残る。遠くの 4 点が使えない所（輪郭の近く）は、1/3 の距離でも試す
//   at(dx, dy): c の位置から dx, dy だけ離れた所の値
template <class At>
HDR_HD HdrRgb debandPixel(const At& at, HdrRgb c, int x, int y, float radius, float limit)
{
    HdrRgb mean = c, out = c;
    auto ring = [&](float r, uint32_t salt) {   // 戻り値: 平均をどれだけ使うか（0..1）
        const float a = 6.2831853f * pixelNoise(x, y, salt), d = r * (0.25f + 0.75f * pixelNoise(x, y, salt + 1));
        const float dx = cosf(a) * d, dy = sinf(a) * d;
        const HdrRgb p[4] = { at(dx, dy), at(-dx, -dy), at(-dy, dx), at(dy, -dx) };
        float worst = 0.0f;
        mean = { 0.0f, 0.0f, 0.0f };
        for (int i = 0; i < 4; ++i) {
            worst = fmaxf(worst, fmaxf(fabsf(p[i].r - c.r), fmaxf(fabsf(p[i].g - c.g), fabsf(p[i].b - c.b))));
            mean = { mean.r + 0.25f * p[i].r, mean.g + 0.25f * p[i].g, mean.b + 0.25f * p[i].b };
        }
        return hdrClamp01(2.0f - 2.0f * worst / limit);
    };
    auto mix = [&](float w) { out = { out.r + (mean.r - out.r) * w, out.g + (mean.g - out.g) * w, out.b + (mean.b - out.b) * w }; };
    const float far = ring(radius, 1);
    if (far < 1.0f) {
        const HdrRgb wide = mean;
        mix(ring(radius / 3.0f, 3));
        mean = wide;
    }
    mix(far);
    return out;
}

#endif // SDR_EXPAND_H
