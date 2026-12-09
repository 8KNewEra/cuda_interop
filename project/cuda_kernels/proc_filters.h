// ==============================================================
// 処理パスの CUDA カーネル（proc_filters.cu）の引数
//   画像補正・色補正・トーンカーブ（color）/ ガウシアン・平均化（convolve）/ ソーベル（sobel）/ 素通し（copy）。
//   式は Widgets 版のシェーダ（shaders/*.frag）と同じ（docs/IMG_PROCESS_CORE.md 5 節）
//   画素は RGBA8（uchar4）か RGBA16（ushort4）。値は 0..1 の float で計算し、パスごとに同じ形式へ四捨五入して書く
//   （Widgets 版の GL の FBO と同じ丸め）
//   画像の端は端の画素を伸ばす（GL の CLAMP_TO_EDGE と同じ）
//   補正（color）の後に畳み込み・ソーベルが続くときは、補正をそのパスにまとめる（pre。丸めも同じなので結果は変わらない）
//   起動口は CUDA_ImageProcess（src/imageprocess/cuda_imageprocess.cpp の proc_*。パスの並びは cuda_imageprocess_filters.cpp）
// ==============================================================
#ifndef PROC_FILTERS_H
#define PROC_FILTERS_H

#include <cuda_runtime.h>
#include <cstddef>
#include "split_image.h"   // SplitSurf

namespace procgpu {

// 1 枚の画像の置き場所。ptr があれば線形バッファ、無ければ surf（全解像度の画像の CUDA の array。
//   1 辺 16384 を超えると面に分かれる: split_image.h）。上の行が 0 行目
struct Image
{
    void*     ptr   = nullptr;
    size_t    pitch = 0;      // バイト
    SplitSurf surf;
};

// colorcorrect.frag と同じ
struct ColorArgs
{
    int   toneOn;
    float brightness, contrast, shadows, highlights, gamma;
    int   rgbOn;
    float wb[3], gain[3], offset[3], rgbGamma[3];
    float saturation;
    int   curveOn;
    const float* curve;                 // デバイスの 256 段 × RGB
};

// gaussian.frag / averaging.frag と同じ（radius 1..4、k は行優先 (2r+1)²）
struct ConvArgs
{
    int   radius;
    float k[81];
    int   sharpen;                      // 1 = アンシャープマスク（元 ＋ amount ×（元 − ぼかし））
    float amount;
};

// sobel.frag と同じ（mode 1 = エッジのみ、2 = ピーキング）
struct SobelArgs
{
    int   mode;
    float threshold;
    float color[3];
};

// 畳み込み・ソーベルのブロック: 32×8 スレッドで 32×32 画素（1 スレッドが縦に続く 4 画素）
constexpr int kTileBX = 32, kTileBY = 8, kTileRows = 4;

} // namespace procgpu

#endif // PROC_FILTERS_H
