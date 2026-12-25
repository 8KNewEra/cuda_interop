// ==============================================================
// HDR 素材の補正（画像補正・色補正・トーンカーブ）の式。入力も出力も BT.2020 のリニア（1.0 = 203 nit）
//   順番: 明るさ・色温度・ティント・ゲイン（リニアで掛ける）→ 補正の目盛りへ → コントラスト → シャドウ / ハイライト →
//         ガンマ → オフセット → R/G/B ガンマ → 彩度 → トーンカーブ → リニアへ
//   補正の目盛り: 目の感じ方に近い並び。0 = 黒、1.0 = 203 nit（SDR の白）にそろえてあり、1.0 より上も切らない（上限は 10000 nit）
//     PQ（ビューワーの既定）/ ログ（ACEScct の曲線）。黒より下（負の値）は符号を付け直して残す
//   カーネル（proc_hdr.cu）と C++（ProcParams・テスト）の両方から読む。考え方は docs/IMG_PROCESS_CORE.md 5.5
// ==============================================================
#ifndef HDR_GRADE_H
#define HDR_GRADE_H

#include "hdr_color.h"

// 値は設定（AppSettings::hdr_grade_scale）に入る。ini には名前で書く
enum HdrGradeScale { HDR_GRADE_PQ = 0, HDR_GRADE_LOG = 1 };
// アプリの既定（ビューワーは PQ。動画編集ソフトに派生させるならログ）
constexpr int kHdrGradeDefault = HDR_GRADE_PQ;

constexpr float kHdrGradeTop = kHdrPqMaxNit / kHdrWhiteNit;   // 上限（リニア）
constexpr float kHdrGradeMid = 0.2140f;                       // コントラストの中心・シャドウとハイライトの境（リニア。約 43 nit = SDR の 0.5）

constexpr float kHdrGradeHighSpan = 0.42f;                    // ハイライトが効き始めて（43 nit）から全部効くまで（約 460 nit）の幅。これより狭いと、下げたときに明暗が逆転する

// 43 nit のあたりで、SDR の値の 1 に当たる目盛りの動き（足す量・輪郭の強さを SDR に合わせる）
constexpr float kHdrGradeStep = 0.67f;

struct HdrGradeArgs
{
    int   scale;                        // HdrGradeScale
    float unit, zero;                   // 目盛り = (曲線の値 − zero) × unit
    float mid, top;                     // kHdrGradeMid・kHdrGradeTop の目盛りの値
    float gain[3];                      // 明るさ × 色温度・ティント × ゲイン（リニア）
    int   gainOn;                       // gain に 1 でないものがある
    int   gradeOn;                      // 目盛りの上の計算がある（0 なら掛けるだけ）
    float contrast, shadows, highlights, gamma;   // shadows / highlights は目盛りの上で足す量
    float offset[3], rgbGamma[3], saturation;
    int   curveOn;
    const float* curve;                 // 256 段 × RGB（横軸・縦軸とも 0..1 = 0..top）
    const float* gainTable;             // PQ の信号 → gain を掛けた後の目盛り（hdrGainTable）。null なら計算する
};

// ---- 目盛り ----
HDR_HD float hdrGradeRaw(float v, int scale)      // v: リニア 0 以上
{
    if (scale == HDR_GRADE_LOG)
        return v <= 0.0078125f ? 10.5402377416545f * v + 0.0729055341958355f : (log2f(v) + 9.72f) / 17.52f;
    return linearToPq(v * (kHdrWhiteNit / kHdrPqMaxNit));
}
HDR_HD float hdrGradeRawInv(float e, int scale)
{
    if (scale == HDR_GRADE_LOG)
        return e <= 0.155251141552511f ? (e - 0.0729055341958355f) / 10.5402377416545f : exp2f(e * 17.52f - 9.72f);
    return pqToLinear(e) * kHdrGradeTop;
}
HDR_HD float hdrToGrade(float v, const HdrGradeArgs& a)
{
    const float g = (hdrGradeRaw(fminf(fabsf(v), kHdrGradeTop), a.scale) - a.zero) * a.unit;
    return v < 0.0f ? -g : g;
}
HDR_HD float hdrFromGrade(float g, const HdrGradeArgs& a)
{
    const float v = hdrGradeRawInv(fminf(fabsf(g), a.top) / a.unit + a.zero, a.scale);
    return g < 0.0f ? -v : v;
}

// ---- 部品（目盛りの上）----
HDR_HD float hdrSmooth(float e0, float e1, float x)
{
    const float t = hdrClamp01((x - e0) / (e1 - e0));
    return t * t * (3.0f - 2.0f * t);
}
HDR_HD float hdrGradeLuma(HdrRgb c) { return 0.2627f * c.r + 0.6780f * c.g + 0.0593f * c.b; }
// ガンマ。黒と 203 nit は動かない。その上は傾きをそろえた直線（べき乗のままだと明部が跳ね上がる）、黒より下はそのまま
HDR_HD float hdrGradeGamma(float g, float gamma)
{
    if (g <= 0.0f || gamma == 1.0f) return g;
    const float e = 1.0f / fmaxf(gamma, 0.01f);
    return g < 1.0f ? powf(g, e) : 1.0f + (g - 1.0f) * e;
}
HDR_HD float hdrGradeCurve(const HdrGradeArgs& a, float g, int ch)
{
    const float f  = hdrClamp01(g / a.top) * 255.0f;
    const int   lo = f < 255.0f ? int(f) : 255, hi = lo < 255 ? lo + 1 : 255;
    const float p = a.curve[lo * 3 + ch], q = a.curve[hi * 3 + ch];
    return (p + (q - p) * (f - float(lo))) * a.top;
}

// ---- 1 画素 ----
// 目盛りの上の計算（c も戻り値も目盛りの値）。a.gradeOn のときだけ使う
HDR_HD HdrRgb hdrGradeOps(HdrRgb c, const HdrGradeArgs& a)
{
    c = { (c.r - a.mid) * a.contrast + a.mid, (c.g - a.mid) * a.contrast + a.mid, (c.b - a.mid) * a.contrast + a.mid };
    const float y = hdrGradeLuma(c);
    const float d = a.shadows * (1.0f - hdrSmooth(0.0f, a.mid, y)) + a.highlights * hdrSmooth(a.mid, a.mid + kHdrGradeHighSpan, y);
    c = { hdrGradeGamma(c.r + d, a.gamma), hdrGradeGamma(c.g + d, a.gamma), hdrGradeGamma(c.b + d, a.gamma) };
    c = { hdrGradeGamma(c.r + a.offset[0], a.rgbGamma[0]), hdrGradeGamma(c.g + a.offset[1], a.rgbGamma[1]),
          hdrGradeGamma(c.b + a.offset[2], a.rgbGamma[2]) };
    const float l = hdrGradeLuma(c);
    c = { l + (c.r - l) * a.saturation, l + (c.g - l) * a.saturation, l + (c.b - l) * a.saturation };
    if (a.curveOn && a.curve) c = { hdrGradeCurve(a, c.r, 0), hdrGradeCurve(a, c.g, 1), hdrGradeCurve(a, c.b, 2) };
    return c;
}

// 補正した値を、リニアへ戻さずに目盛りのまま返す（ぼかしなどは目盛りの上で計算する）
HDR_HD HdrRgb hdrGradeToScale(HdrRgb c, const HdrGradeArgs& a)
{
    c = { hdrToGrade(c.r * a.gain[0], a), hdrToGrade(c.g * a.gain[1], a), hdrToGrade(c.b * a.gain[2], a) };
    return a.gradeOn ? hdrGradeOps(c, a) : c;
}

HDR_HD HdrRgb hdrGrade(HdrRgb c, const HdrGradeArgs& a)
{
    c = { c.r * a.gain[0], c.g * a.gain[1], c.b * a.gain[2] };
    if (!a.gradeOn) return { fminf(c.r, kHdrGradeTop), fminf(c.g, kHdrGradeTop), fminf(c.b, kHdrGradeTop) };
    c = hdrGradeOps({ hdrToGrade(c.r, a), hdrToGrade(c.g, a), hdrToGrade(c.b, a) }, a);
    return { hdrFromGrade(c.r, a), hdrFromGrade(c.g, a), hdrFromGrade(c.b, a) };
}

// PQ の信号 → リニアで gain を掛ける → PQ の目盛り、の表（kHdrGainSteps + 1 段 × RGB）。1 画素ごとに計算すると PQ との往復が重い
//   間は直線でつなぐ。計算との差は、信号の 10bit の 1 段の約 0.1 以下（一番大きいのは上限 10000 nit に当たる所の角）
constexpr int kHdrGainSteps = 2048;
inline void hdrGainTable(const HdrGradeArgs& a, float* t)
{
    for (int i = 0; i <= kHdrGainSteps; i++) {
        const float v = pqToLinear(float(i) / float(kHdrGainSteps)) * kHdrGradeTop;
        for (int c = 0; c < 3; c++) t[i * 3 + c] = hdrToGrade(v * a.gain[c], a);
    }
}
HDR_HD float hdrGainAt(const HdrGradeArgs& a, float e, int ch)
{
    const float f  = hdrClamp01(e) * float(kHdrGainSteps);
    const int   lo = f < float(kHdrGainSteps) ? int(f) : kHdrGainSteps - 1;
    const float p = a.gainTable[lo * 3 + ch], q = a.gainTable[lo * 3 + 3 + ch];
    return p + (q - p) * (f - float(lo));
}

// 素材の信号（0..1）から補正してリニアに。hdrGrade(hdrToLinear(信号)) と同じ。素材も目盛りも PQ なら、信号がそのまま目盛りの値になり、
//   掛け算があっても表（gainTable）を引くだけで目盛りの値になる
HDR_HD HdrRgb hdrGradeFromSignal(float r, float g, float b, HdrSource src, const HdrGradeArgs& a)
{
    if (!a.gradeOn || (a.gainOn && !a.gainTable) || a.scale != HDR_GRADE_PQ || src.trc != HDR_TRC_PQ || src.prim != HDR_PRIM_BT2020)
        return hdrGrade(hdrToLinear(r, g, b, src), a);
    HdrRgb c = a.gainOn ? HdrRgb{ hdrGainAt(a, r, 0), hdrGainAt(a, g, 1), hdrGainAt(a, b, 2) }
                        : HdrRgb{ hdrClamp01(r) * a.unit, hdrClamp01(g) * a.unit, hdrClamp01(b) * a.unit };
    c = hdrGradeOps(c, a);
    return { hdrFromGrade(c.r, a), hdrFromGrade(c.g, a), hdrFromGrade(c.b, a) };
}

// 目盛りの定数を入れる（補正は何もしない値にする）
inline HdrGradeArgs hdrGradeInit(int scale)
{
    HdrGradeArgs a = {};
    a.scale = scale;
    a.zero  = scale == HDR_GRADE_LOG ? hdrGradeRaw(0.0f, scale) : 0.0f;
    a.unit  = 1.0f / (hdrGradeRaw(1.0f, scale) - a.zero);
    a.mid   = hdrToGrade(kHdrGradeMid, a);
    a.top   = (hdrGradeRaw(kHdrGradeTop, scale) - a.zero) * a.unit;
    a.contrast = a.gamma = a.saturation = 1.0f;
    for (int i = 0; i < 3; i++) a.gain[i] = a.rgbGamma[i] = 1.0f;
    return a;
}

// 補正した後の素材の最大の明るさ（リニア）。黒〜最大の灰色を通して一番明るい値（画面の圧縮に使う。色の濃い所は少し超えることがある）
inline float hdrGradePeak(float peak, const HdrGradeArgs& a)
{
    float m = 0.0f;
    for (int i = 1; i <= 64; i++) {
        const float v = peak * float(i) / 64.0f;
        const HdrRgb c = hdrGrade({ v, v, v }, a);
        m = fmaxf(m, fmaxf(c.r, fmaxf(c.g, c.b)));
    }
    return fmaxf(1.0f, fminf(m, kHdrGradeTop));
}

#endif // HDR_GRADE_H
