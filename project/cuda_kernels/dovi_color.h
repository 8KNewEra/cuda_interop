// ==============================================================
// Dolby Vision プロファイル 5 の色の計算（docs/PLAN_HDR.md 6）
//   入力は普通の YUV ではなく、IPT-PQ-c2 という専用の色形式に、コマごとの補正をかけた値（10bit、フルレンジ）
//     補正（多項式か MMR）→ 行列 ycc2rgb → PQ → 行列 rgb2lms → BT.2020 のリニア（1.0 = 203 nit。hdr_color.h と同じ）
//   補正と行列は、映像に入っている RPU から毎コマ読む（src/videoprocess/common/dovi_rpu.h）
//   カーネル（decode_10bit.cu）と C++ の両方から読む。ホストでも同じ式を動かせる
// ==============================================================
#ifndef DOVI_COLOR_H
#define DOVI_COLOR_H

#include "hdr_color.h"

constexpr int kDoviPieces = 8;            // 補正の区間の数の上限（仕様）

// 1 成分の補正。値の範囲を区間に分け、区間ごとに式を持つ。カーネルへ値で渡す
struct DoviCurve {
    int   pieces;                         // 区間の数（1..8）
    float pivot[kDoviPieces + 1];         // 区間の境目（0..1）
    int   mmrOrder[kDoviPieces];          // 0 = 多項式、1..3 = MMR（3 成分を混ぜる式）の段数
    float poly[kDoviPieces][3];           // 多項式: c0 + c1 v + c2 v^2。MMR のときは [0] が定数
    float mmr[kDoviPieces][3][7];         // MMR: 段（1 乗・2 乗・3 乗）ごとの y, u, v, yu, yv, uv, yuv の係数。輝度では使わない
};

struct DoviParams {
    DoviCurve curve[3];
    float ycc2rgb[9], offset[3];          // rgb = ycc2rgb × (v − offset)
    float rgb2lms[9];
};

// 係数が何もしない補正と、プロファイル 5 の標準の行列（RPU の読めないコマが先頭にあったときの保険）
inline DoviParams doviDefault()
{
    DoviParams p = {};
    for (DoviCurve& c : p.curve) { c.pieces = 1; c.pivot[1] = 1.0f; c.poly[0][1] = 1.0f; }
    const float a[9] = { 8192, 799, 1681, 8192, -933, 1091, 8192, 267, -5545 };
    const float b[9] = { 17081, -349, -349, -349, 17081, -349, -349, -349, 17081 };
    for (int i = 0; i < 9; i++) { p.ycc2rgb[i] = a[i] / 8192.0f; p.rgb2lms[i] = b[i] / 16384.0f; }
    p.offset[1] = p.offset[2] = 512.0f / 1023.0f;
    return p;
}

HDR_HD float doviReshape(const DoviCurve& c, float s, const float (&v)[3])
{
    int i = 0;
    while (i + 1 < c.pieces && s >= c.pivot[i + 1]) i++;
    if (c.mmrOrder[i] == 0) return hdrClamp01((c.poly[i][2] * s + c.poly[i][1]) * s + c.poly[i][0]);
    const float t[7] = { v[0], v[1], v[2], v[0] * v[1], v[0] * v[2], v[1] * v[2], v[0] * v[1] * v[2] };
    float r = c.poly[i][0];
    for (int k = 0; k < 7; k++) {
        float q = t[k];
        for (int o = 0; o < c.mmrOrder[i]; o++) { r += c.mmr[i][o][k] * q; q *= t[k]; }
    }
    return hdrClamp01(r);
}

// 10bit の値（0..1023）→ BT.2020 のリニア（1.0 = 203 nit）。BT.2020 の外の色は 0 で切る
HDR_HD HdrRgb doviToLinear(int Y, int U, int V, const DoviParams& p)
{
    const float in[3] = { float(Y) / 1023.0f, float(U) / 1023.0f, float(V) / 1023.0f };
    float v[3];
    for (int c = 0; c < 3; c++) v[c] = doviReshape(p.curve[c], hdrClamp01(fminf(fmaxf(in[c], p.curve[c].pivot[0]), p.curve[c].pivot[p.curve[c].pieces])), in) - p.offset[c];
    const float* a = p.ycc2rgb;
    const float r = pqToLinear(a[0] * v[0] + a[1] * v[1] + a[2] * v[2]);
    const float g = pqToLinear(a[3] * v[0] + a[4] * v[1] + a[5] * v[2]);
    const float b = pqToLinear(a[6] * v[0] + a[7] * v[1] + a[8] * v[2]);
    const float* m = p.rgb2lms;
    const float L = m[0] * r + m[1] * g + m[2] * b, M = m[3] * r + m[4] * g + m[5] * b, S = m[6] * r + m[7] * g + m[8] * b;
    const float k = kHdrPqMaxNit / kHdrWhiteNit;      // LMS（HPE、D65）→ BT.2020
    return { fmaxf(( 3.064419f * L - 2.165977f * M + 0.101558f * S) * k, 0.0f),
             fmaxf((-0.656121f * L + 1.785541f * M - 0.129437f * S) * k, 0.0f),
             fmaxf(( 0.017363f * L - 0.047252f * M + 1.030043f * S) * k, 0.0f) };
}

#endif // DOVI_COLOR_H
