// ==============================================================
// 10bit 経路: RGBA16 の全解像度の画像からヒストグラム（R / G / B 各 1024 段 = 10bit の値ごと）
//   calc_histogram_rgba16_kernel: 集計（ブロック内は shared メモリ）。統計は VideoEngine が CPU で求める
//   8bit 経路（histogram_8bit.cu、256 段）と仕組みは同じ。段数が違うので集計先は HistData10
//   起動口は CUDA_ImageProcess（src/imageprocess/cuda_imageprocess.cpp）
// ==============================================================
#include "split_image.h"   // SplitTex（全解像度の画像。1 辺 16384 を超えると面に分かれる）
#include <cuda_runtime.h>
#include <texture_indirect_functions.h>
#include "histogram_10bit.h"   // HistData10 / HIST10_BINS

// 16bit（0..65535）→ 10bit（0..1023）。四捨五入
__device__ __forceinline__ unsigned int to10(unsigned int v)
{
    return (v * 1023u + 32767u) / 65535u;
}

// 集計。ブロックごとに shared メモリへ数えてから全体へ足す
//   ブロックは 32×8。x は 1 ブロック 32 画素の列、y はグリッドの高さ分ずつ飛ばして画面の下まで数える（grid-stride）
//   ブロックの数は GPU が同時に動かせる分だけ（起動口の hist_grid）。以前は 1 画素 1 スレッド・16×16 のブロックで、
//   16K では 50 万個のブロックがそれぞれ 3072 段の初期化と全体への atomicAdd をしていた（同じ 3072 か所に数億回）。
//   vsync オンの 16K 10bit で表示の GPU の処理が 1.8 → 6.5ms（p90 11.5ms）に増え、vblank を逃していた
extern "C"
__global__ void calc_histogram_rgba16_kernel(
    HistData10* Histdata,
    SplitTex texObj,
    int width, int height)
{
    const int tid     = threadIdx.y * blockDim.x + threadIdx.x;
    const int threads = blockDim.x * blockDim.y;

    __shared__ unsigned int sr[HIST10_BINS];
    __shared__ unsigned int sg[HIST10_BINS];
    __shared__ unsigned int sb[HIST10_BINS];
    for (int i = tid; i < HIST10_BINS; i += threads) { sr[i] = 0; sg[i] = 0; sb[i] = 0; }
    __syncthreads();

    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < width) {
        const int ystep = gridDim.y * blockDim.y;
        for (int y = blockIdx.y * blockDim.y + threadIdx.y; y < height; y += ystep) {
            // 16bit → 10bit（0..1023 に四捨五入。スポイト（VideoEngine::pickCollect）と同じ式）
            ushort4 p = splitFetch<ushort4>(texObj, x, y);
            atomicAdd(&sr[to10(p.x)], 1u);
            atomicAdd(&sg[to10(p.y)], 1u);
            atomicAdd(&sb[to10(p.z)], 1u);
        }
    }
    __syncthreads();

    for (int i = tid; i < HIST10_BINS; i += threads) {
        if (sr[i]) atomicAdd(&Histdata->hist_r[i], sr[i]);
        if (sg[i]) atomicAdd(&Histdata->hist_g[i], sg[i]);
        if (sb[i]) atomicAdd(&Histdata->hist_b[i], sb[i]);
    }
}
