// ==============================================================
// 8bit 経路: RGBA8 の全解像度の画像からヒストグラム（R / G / B 各 256 段）
//   calc_histogram_shared_kernel: 集計（ブロック内は shared メモリ）。最小・最大・平均・縦軸の最大は VideoEngine が CPU で求める
//   注意: HistData は __global__.h の同名の構造体と同じ並びにすること
//   起動口は CUDA_ImageProcess（src/imageprocess/cuda_imageprocess.cpp）
// ==============================================================
#include "split_image.h"   // SplitTex（全解像度の画像。1 辺 16384 を超えると面に分かれる）
#include <cuda_runtime.h>
#include <texture_indirect_functions.h>

struct HistData {
    unsigned int hist_r[256];
    unsigned int hist_g[256];
    unsigned int hist_b[256];
    unsigned int max_r;
    unsigned int max_g;
    unsigned int max_b;
};

// 集計。ブロックごとに shared メモリへ数えてから全体へ足す
//   ブロックは 32×8。x は 1 ブロック 32 画素の列、y はグリッドの高さ分ずつ飛ばして画面の下まで数える（grid-stride）
//   ブロックの数は GPU が同時に動かせる分だけ（起動口の hist_grid）。以前は 1 画素 1 スレッドで、16K では 50 万個の
//   ブロックがそれぞれ全体への atomicAdd と、全体のヒストグラムを読み直す最大値の計算（atomicMax）をしていた
//   HistData の max_r/g/b は使わない（縦軸の最大は CPU で全体のヒストグラムから求める）
extern "C"
__global__ void calc_histogram_shared_kernel(
    HistData* Histdata,
    SplitTex texObj,
    int width, int height)
{
    const int tid     = threadIdx.y * blockDim.x + threadIdx.x;
    const int threads = blockDim.x * blockDim.y;

    __shared__ unsigned int block_hist_r[256];
    __shared__ unsigned int block_hist_g[256];
    __shared__ unsigned int block_hist_b[256];

    for (int i = tid; i < 256; i += threads) { block_hist_r[i] = 0; block_hist_g[i] = 0; block_hist_b[i] = 0; }
    __syncthreads();

    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < width) {
        const int ystep = gridDim.y * blockDim.y;
        for (int y = blockIdx.y * blockDim.y + threadIdx.y; y < height; y += ystep) {
            uchar4 p = splitFetch<uchar4>(texObj, x, y);
            atomicAdd(&block_hist_r[p.x], 1u);
            atomicAdd(&block_hist_g[p.y], 1u);
            atomicAdd(&block_hist_b[p.z], 1u);
        }
    }
    __syncthreads();

    for (int i = tid; i < 256; i += threads) {
        if (block_hist_r[i]) atomicAdd(&Histdata->hist_r[i], block_hist_r[i]);
        if (block_hist_g[i]) atomicAdd(&Histdata->hist_g[i], block_hist_g[i]);
        if (block_hist_b[i]) atomicAdd(&Histdata->hist_b[i], block_hist_b[i]);
    }
}
