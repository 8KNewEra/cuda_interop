// ==============================================================
// Log 素材（カメラの Log 撮影）の色の計算（docs/PLAN_HDR.md 8）
//   LUT なし: Log の信号 → 反射率（露出を掛ける）→ BT.2020 → 見た目の明るさ（BT.2020 のリニア。1.0 = 203 nit）。以降は HDR 素材と同じ
//     反射率 100% = 203 nit、間は HLG と同じ OOTF（γ = 1.2。BT.2408 のとおり 18% グレー = 26 nit）
//   LUT あり: Log の信号（露出があれば、反射率に戻して掛けてから Log に戻す）→ .cube の表（四面体補間）→ SDR の値、または PQ / HLG の信号 → リニア
//   Log のまま書き出す: logFromLinear（LUT なしのときの逆）
//   Log を足すときは、LogCurve・logToScene・logFromScene と、LogGamut・logGamutXy、選べる組み合わせの表（kLogFormats）に足す
//   カーネル（decode_10bit / decode_cpu / encode_10bit）と C++ の両方から読む
// ==============================================================
#ifndef LOG_COLOR_H
#define LOG_COLOR_H

#include "hdr_color.h"

enum LogCurve { LOG_CURVE_NONE = 0, LOG_CURVE_SLOG3 = 1 };
enum LogGamut { LOG_GAMUT_SGAMUT3CINE = 0, LOG_GAMUT_SGAMUT3 = 1 };
// 読んだ結果（SourceColor::logOut）
enum LogOut { LOG_OUT_LINEAR = 0, LOG_OUT_LUT_SDR = 1, LOG_OUT_LUT_PQ = 2, LOG_OUT_LUT_HLG = 3 };

// 選べる形式（AppSettings::log_format はこの番号。key は ini に書く名前）
struct LogFormat { const char* key; const char* name; const char* gamutName; int curve, gamut; };
constexpr LogFormat kLogFormats[] = {
    { "slog3-cine", "S-Log3", "S-Gamut3.Cine", LOG_CURVE_SLOG3, LOG_GAMUT_SGAMUT3CINE },
    { "slog3",      "S-Log3", "S-Gamut3",      LOG_CURVE_SLOG3, LOG_GAMUT_SGAMUT3 },
};
constexpr int kLogFormatCount = int(sizeof(kLogFormats) / sizeof(kLogFormats[0]));
inline const LogFormat& logFormatAt(int i) { return kLogFormats[i >= 0 && i < kLogFormatCount ? i : 0]; }   // 範囲の外なら先頭

constexpr float kLogPeakNit = 4000.0f;    // 露出 0 のときの素材の最大（カメラが飽和するあたり。18% グレーの約 6 段上）

struct alignas(16) LogLutPx { float r, g, b, a; };

// カーネルへ渡す値
struct LogArgs
{
    int   curve;                        // LogCurve
    int   out;                          // LogOut
    float gain;                         // 露出（2 の段数乗）
    float toBt2020[9];                  // カメラの原色 → BT.2020（行ごと）
    const LogLutPx* lut;                // lutN³ 個（R が一番速く変わる）
    int   lutN;
    int   lutFull;                      // LUT の 0..1 = 10bit の 0..1023（1）、64..940（0）
    float lutMin[3], lutScale[3];       // 表の位置 = (値 − lutMin) × lutScale
};
struct LogEncodeArgs
{
    int   curve;
    float fromBt2020[9];                // BT.2020 → カメラの原色
    float kr, kb;                       // 書き出す YUV の行列
};

// ---- 曲線。v: 信号（0..1 = 10bit の 64..940。1 を超える値もある）、戻り値: 反射率（1.0 = 100%）----
HDR_HD float logToScene(int curve, float v)
{
    (void)curve;   // S-Log3 だけ
    const float c = 64.0f + 876.0f * v;
    return c >= 171.2102946929f ? exp2f((c - 420.0f) * (3.3219280949f / 261.5f)) * 0.19f - 0.01f
                                : (c - 95.0f) * (0.01125f / 76.2102946929f);
}
HDR_HD float logFromScene(int curve, float r)
{
    (void)curve;
    const float c = r >= 0.01125f ? 420.0f + 261.5f * log10f((r + 0.01f) / 0.19f) : r * (76.2102946929f / 0.01125f) + 95.0f;
    return (c - 64.0f) / 876.0f;
}

HDR_HD HdrRgb logMul(const float* m, HdrRgb c)
{
    return { m[0] * c.r + m[1] * c.g + m[2] * c.b, m[3] * c.r + m[4] * c.g + m[5] * c.b, m[6] * c.r + m[7] * c.g + m[8] * c.b };
}

// 反射率（BT.2020）⇔ 見た目の明るさ（1.0 = 203 nit）。HLG の OOTF と同じ形
HDR_HD HdrRgb logSceneToDisplay(HdrRgb s)
{
    const float k = powf(fmaxf(hdrLuma2020(s), 1e-5f), 0.2f);
    return { s.r * k, s.g * k, s.b * k };
}
HDR_HD HdrRgb logDisplayToScene(HdrRgb d)
{
    const float k = powf(fmaxf(hdrLuma2020(d), 1e-6f), -0.2f / 1.2f);
    return { d.r * k, d.g * k, d.b * k };
}

// ---- .cube の表を引く（四面体補間）----
HDR_HD HdrRgb logLut(const LogArgs& a, HdrRgb c)
{
    const float top = float(a.lutN - 1);
    const float r = fminf(fmaxf((c.r - a.lutMin[0]) * a.lutScale[0], 0.0f), top);
    const float g = fminf(fmaxf((c.g - a.lutMin[1]) * a.lutScale[1], 0.0f), top);
    const float b = fminf(fmaxf((c.b - a.lutMin[2]) * a.lutScale[2], 0.0f), top);
    int ir = int(r), ig = int(g), ib = int(b);
    if (ir > a.lutN - 2) ir = a.lutN - 2;
    if (ig > a.lutN - 2) ig = a.lutN - 2;
    if (ib > a.lutN - 2) ib = a.lutN - 2;
    const float fr = r - float(ir), fg = g - float(ig), fb = b - float(ib);
    const int sr = 1, sg = a.lutN, sb = a.lutN * a.lutN;
    const LogLutPx* p = a.lut + ir + ig * sg + ib * sb;
    // 端数の大きい軸から順に 1 つずつ進む（6 通り）
    int s1, s2;
    float f1, f2, f3;
    if (fr >= fg) {
        if (fg >= fb)      { s1 = sr; s2 = sr + sg; f1 = fr; f2 = fg; f3 = fb; }
        else if (fr >= fb) { s1 = sr; s2 = sr + sb; f1 = fr; f2 = fb; f3 = fg; }
        else               { s1 = sb; s2 = sb + sr; f1 = fb; f2 = fr; f3 = fg; }
    } else {
        if (fb >= fg)      { s1 = sb; s2 = sb + sg; f1 = fb; f2 = fg; f3 = fr; }
        else if (fb >= fr) { s1 = sg; s2 = sg + sb; f1 = fg; f2 = fb; f3 = fr; }
        else               { s1 = sg; s2 = sg + sr; f1 = fg; f2 = fr; f3 = fb; }
    }
    const LogLutPx p0 = p[0], p1 = p[s1], p2 = p[s2], p3 = p[sr + sg + sb];
    const float w0 = 1.0f - f1, w1 = f1 - f2, w2 = f2 - f3, w3 = f3;
    return { w0 * p0.r + w1 * p1.r + w2 * p2.r + w3 * p3.r,
             w0 * p0.g + w1 * p1.g + w2 * p2.g + w3 * p3.g,
             w0 * p0.b + w1 * p1.b + w2 * p2.b + w3 * p3.b };
}

// ---- 1 画素 ----
// Log の信号（R'G'B'。上のとおり 1 を超える値も）→ a.out が LOG_OUT_LUT_SDR なら SDR の値（0..1 に切る前）、ほかは BT.2020 のリニア
HDR_HD HdrRgb logConvert(HdrRgb v, const LogArgs& a)
{
    if (a.out == LOG_OUT_LINEAR || a.gain != 1.0f) {
        const HdrRgb s = { logToScene(a.curve, v.r) * a.gain, logToScene(a.curve, v.g) * a.gain, logToScene(a.curve, v.b) * a.gain };
        if (a.out == LOG_OUT_LINEAR) return logSceneToDisplay(logMul(a.toBt2020, s));
        v = { logFromScene(a.curve, s.r), logFromScene(a.curve, s.g), logFromScene(a.curve, s.b) };
    }
    const float k = 876.0f / 1023.0f, z = 64.0f / 1023.0f;
    if (a.lutFull) v = { v.r * k + z, v.g * k + z, v.b * k + z };
    v = logLut(a, v);
    if (a.lutFull) v = { (v.r - z) / k, (v.g - z) / k, (v.b - z) / k };
    if (a.out == LOG_OUT_LUT_SDR) return v;
    return hdrToLinear(v.r, v.g, v.b, { a.out == LOG_OUT_LUT_HLG ? HDR_TRC_HLG : HDR_TRC_PQ, HDR_PRIM_BT2020 });
}

// BT.2020 のリニア → Log の信号（LOG_OUT_LINEAR の逆。露出は掛かったまま）
HDR_HD HdrRgb logFromLinear(HdrRgb c, const LogEncodeArgs& a)
{
    const HdrRgb s = logMul(a.fromBt2020, logDisplayToScene(c));
    return { logFromScene(a.curve, s.r), logFromScene(a.curve, s.g), logFromScene(a.curve, s.b) };
}

// ---- 行列（C++ だけ）----
// 原色（R・G・B の x, y。白は D65）
inline const float* logGamutXy(int gamut)
{
    static const float cine[6] = { 0.766f, 0.275f, 0.225f, 0.800f, 0.089f, -0.087f };
    static const float sg3[6]  = { 0.730f, 0.280f, 0.140f, 0.855f, 0.100f, -0.050f };
    return gamut == LOG_GAMUT_SGAMUT3 ? sg3 : cine;
}
inline void logInvert3(const double* m, double* o)
{
    const double d = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6]);
    const double c[9] = { m[4] * m[8] - m[5] * m[7], m[2] * m[7] - m[1] * m[8], m[1] * m[5] - m[2] * m[4],
                          m[5] * m[6] - m[3] * m[8], m[0] * m[8] - m[2] * m[6], m[2] * m[3] - m[0] * m[5],
                          m[3] * m[7] - m[4] * m[6], m[1] * m[6] - m[0] * m[7], m[0] * m[4] - m[1] * m[3] };
    for (int i = 0; i < 9; i++) o[i] = c[i] / d;
}
// 原色 → XYZ
inline void logRgbToXyz(const float* xy, double* m)
{
    double p[9], inv[9];
    for (int i = 0; i < 3; i++) {
        const double x = xy[i * 2], y = xy[i * 2 + 1];
        p[i] = x;  p[3 + i] = y;  p[6 + i] = 1.0 - x - y;
    }
    logInvert3(p, inv);
    const double w[3] = { 0.3127 / 0.3290, 1.0, (1.0 - 0.3127 - 0.3290) / 0.3290 };
    for (int i = 0; i < 3; i++) {
        const double s = inv[i * 3] * w[0] + inv[i * 3 + 1] * w[1] + inv[i * 3 + 2] * w[2];
        for (int r = 0; r < 3; r++) m[r * 3 + i] = p[r * 3 + i] * s;
    }
}
// カメラの原色 → BT.2020（inverse なら逆）
inline void logGamutMatrix(int gamut, bool inverse, float* out)
{
    static const float bt2020[6] = { 0.708f, 0.292f, 0.170f, 0.797f, 0.131f, 0.046f };
    double a[9], b[9], bi[9];
    logRgbToXyz(inverse ? bt2020 : logGamutXy(gamut), a);
    logRgbToXyz(inverse ? logGamutXy(gamut) : bt2020, b);
    logInvert3(b, bi);
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++) out[r * 3 + c] = float(bi[r * 3] * a[c] + bi[r * 3 + 1] * a[3 + c] + bi[r * 3 + 2] * a[6 + c]);
}

#endif // LOG_COLOR_H
