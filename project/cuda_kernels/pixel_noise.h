// ==============================================================
// 画素の位置だけで決まる乱数（波形モニターで値を散らす・HDR 化で縞をならす）。毎コマ同じなので、止まった絵はちらつかない
// ==============================================================
#ifndef PIXEL_NOISE_H
#define PIXEL_NOISE_H

#include <stdint.h>
#include "hdr_color.h"   // HDR_HD

// 0..1（1 は含まない）。salt を変えると別の並びになる
HDR_HD float pixelNoise(int x, int y, uint32_t salt = 0)
{
    uint32_t h = uint32_t(x) * 0x9E3779B1u ^ uint32_t(y) * 0x85EBCA77u ^ salt * 0xC2B2AE3Du;
    h ^= h >> 15; h *= 0x2C1B3C6Du;
    h ^= h >> 12; h *= 0x297A2D39u;
    h ^= h >> 15;
    return float(h >> 8) * (1.0f / 16777216.0f);
}

#endif // PIXEL_NOISE_H
