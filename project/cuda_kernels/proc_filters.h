// ==============================================================
// 処理パスの CUDA カーネル（proc_filters.cu）の引数
//   画像補正・色補正・トーンカーブ（color）/ ガウシアン・平均化（convolve）/ ソーベル（sobel）/ 素通し（copy）、
//   GL 版との比べ（diff）。式は shaders/*.frag と同じ（docs/IMG_PROCESS_CORE.md 5 節）
//   画素は RGBA8（uchar4）か RGBA16（ushort4）。値は 0..1 の float で計算し、パスごとに同じ形式へ四捨五入して書く
//   （GL の FBO と同じ。パスの間の丸めも GL とそろう）
//   画像の端は端の画素を伸ばす（GL の CLAMP_TO_EDGE と同じ）
//   補正（color）の後に畳み込み・ソーベルが続くときは、補正をそのパスにまとめる（pre。丸めも同じなので結果は変わらない）
//   起動口は CUDA_ImageProcess（src/imageprocess/cuda_imageprocess.cpp の proc_*。パスの並びは cuda_imageprocess_filters.cpp）
// ==============================================================
#ifndef PROC_FILTERS_H
#define PROC_FILTERS_H

#include <cuda_runtime.h>
#include <cstddef>

namespace procgpu {

// 1 枚の画像の置き場所。ptr があれば線形バッファ、無ければ surf（GL テクスチャを map した array）
//   flipY = 1: 画像の上の行を一番下の行に置く（GL の FBO の向き）。0: 上の行が 0 行目（CUDA が書く入力テクスチャ）
struct Image
{
    void*               ptr   = nullptr;
    size_t              pitch = 0;      // バイト
    cudaSurfaceObject_t surf  = 0;
    int                 flipY = 0;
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

// 2 枚の差（チャンネルごと。値の単位は 1 段 = 8bit なら 1/255、16bit なら 1/65535）
struct DiffStats
{
    unsigned int       maxDiff[4];      // R / G / B / A の差の最大
    unsigned long long atLeast[4][3];   // [チャンネル][0 = 差 1 以上、1 = 2 以上、2 = 3 以上] の画素数
    unsigned long long worst;           // 一番大きい差の場所:（差 << 40）|（チャンネル << 32）|（y << 16）| x（上からの行）
};

// 畳み込み・ソーベルのブロック: 32×8 スレッドで 32×32 画素（1 スレッドが縦に続く 4 画素）
constexpr int kTileBX = 32, kTileBY = 8, kTileRows = 4;

} // namespace procgpu

#endif // PROC_FILTERS_H
