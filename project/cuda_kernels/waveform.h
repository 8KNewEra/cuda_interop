// ==============================================================
// 波形モニター（docs/IMG_PROCESS_CORE.md 9.2）の引数と式。waveform.cu と C++ の両方から読む
//   横 = 画面の左右の位置、縦 = 値（SDR は R'G'B' / Y' の 0..100%、HDR 素材は明るさを PQ の信号にしたもの = 0..10000 nit）
// ==============================================================
#ifndef WAVEFORM_H
#define WAVEFORM_H

#include "hdr_color.h"
#include "split_image.h"   // SplitTex

enum WaveMode { WAVE_LUMA = 0, WAVE_RGB = 1, WAVE_PARADE = 2 };   // 輝度 / RGB を重ねる / RGB を横に並べる

constexpr int kWaveW = 768, kWaveH = 512;   // 線の画像の大きさ（RGBA8、乗算済みアルファ。一番上の行が 100%）

struct WaveArgs
{
    SplitTex tex;             // 全解像度の処理後（要素のまま読む object）
    int   srcW, srcH;
    int   turn;               // 画面の向き（orientation.h）
    int   mode;               // WaveMode
    float kr, kb;             // 輝度の重み（SDR。HDR は BT.2020 のリニアの輝度）
    float step;               // 画素を縦に散らす幅（素材の 1 段が縦の何段分か。段の間の隙間が縞に見えないようにする）
    int   skip, phase;        // 8 行ずつの帯を skip 本に 1 本読む（1 = 全部）。phase = 何本目か
    unsigned int* out;        // kWaveW × kWaveH（R が下位の RGBA8）
};

// 1 回に読む帯の間隔: 高さ 4320 までは全部、超えたら 4320 行ぶんくらいになるように（止まっているときは全部。呼ぶ側で決める）
inline int waveSkipFor(int dispH) { const int s = dispH / 4320; return s < 1 ? 1 : s; }

// 画素の位置から決まる 0..1 の乱数（毎コマ同じ。線がちらつかない）
HDR_HD float waveNoise(int x, int y)
{
    unsigned int h = (unsigned int)x * 73856093u ^ (unsigned int)y * 19349663u;
    h ^= h >> 13;
    h *= 0x5bd1e995u;
    h ^= h >> 15;
    return float(h >> 8) * (1.0f / 16777216.0f);
}

// 値（0..1）→ 縦の段（0 = 下）
HDR_HD int waveLevel(float v, float noise, float step)
{
    const float p = hdrClamp01(v) * float(kWaveH - 1) + 0.5f + (noise - 0.5f) * step;
    return int(fminf(fmaxf(p, 0.0f), float(kWaveH - 1)));
}

// 列の中の数 → 線の明るさ（0..1）。一様に散らばったときの数（total / kWaveH）で 0.63。少ない画素も見えるように平方根
HDR_HD float waveGlow(unsigned int count, unsigned int total)
{
    if (count == 0 || total == 0) return 0.0f;
    return 1.0f - expf(-sqrtf(float(count) * float(kWaveH) / float(total)));
}

// HDR 素材の値（1.0 = 203 nit）→ 縦の位置（PQ の信号）
HDR_HD float waveFromLinear(float v) { return linearToPq(fmaxf(v, 0.0f) * (kHdrWhiteNit / kHdrPqMaxNit)); }

#endif // WAVEFORM_H
