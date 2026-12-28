// ==============================================================
// 波形モニター: 全解像度の処理後 → 線の画像（RGBA8、kWaveW × kWaveH。waveform.h）
//   1 ブロック = 画像の縦 1 列（パレードは 3 色とも同じ範囲を読み、3 か所へ書く）。ブロックが受け持つ画面の縦長の範囲を
//   shared メモリに数えて、そのまま色にして書く。書く列がブロックごとに別なので、全体への atomicAdd が要らない
//   起動口は CUDA_ImageProcess::waveform（src/imageprocess/cuda_imageprocess.cpp）
// ==============================================================
#include "waveform.h"
#include "orientation.h"
#include "hdr_grade.h"
#include <cuda_runtime.h>
#include <texture_indirect_functions.h>

namespace {

struct ReadSdr8 {
    __device__ __forceinline__ HdrRgb operator()(const SplitTex& t, int x, int y) const
    {
        const uchar4 p = splitFetch<uchar4>(t, x, y);
        return { p.x / 255.0f, p.y / 255.0f, p.z / 255.0f };
    }
};
struct ReadSdr16 {
    __device__ __forceinline__ HdrRgb operator()(const SplitTex& t, int x, int y) const
    {
        const ushort4 p = splitFetch<ushort4>(t, x, y);
        return { p.x / 65535.0f, p.y / 65535.0f, p.z / 65535.0f };
    }
};
struct ReadHdr {
    int          gradeOn;   // tex は補正前。grade をかけてから数える
    HdrGradeArgs grade;
    __device__ __forceinline__ HdrRgb operator()(const SplitTex& t, int x, int y) const
    {
        const float4 p = splitFetch<float4>(t, x, y);
        const HdrRgb v = { p.x, p.y, p.z };
        return gradeOn ? hdrGrade(v, grade) : v;
    }
};

__device__ __forceinline__ unsigned int pack(float r, float g, float b)
{
    r = fminf(r, 1.0f); g = fminf(g, 1.0f); b = fminf(b, 1.0f);
    const float a = fmaxf(r, fmaxf(g, b));   // 乗算済みアルファ（重なった所は明るいほう）
    return (unsigned int)(r * 255.0f + 0.5f) | (unsigned int)(g * 255.0f + 0.5f) << 8
         | (unsigned int)(b * 255.0f + 0.5f) << 16 | (unsigned int)(a * 255.0f + 0.5f) << 24;
}

template <bool HDR, typename Read>
__device__ __forceinline__ void waveBody(const WaveArgs& a, const Read& read)
{
    __shared__ unsigned int cnt[3][kWaveH];
    __shared__ unsigned int total;
    const int tid = threadIdx.y * blockDim.x + threadIdx.x, threads = blockDim.x * blockDim.y;
    const bool luma = a.mode == WAVE_LUMA;
    for (int i = tid; i < kWaveH; i += threads) { cnt[0][i] = 0; cnt[1][i] = 0; cnt[2][i] = 0; }
    if (tid == 0) total = 0;
    __syncthreads();

    // 受け持つ範囲（画面の座標）。画面の幅が列の数より狭ければ、隣の列と同じ画素を読む
    const bool swap = (a.turn & kTurnSwap) != 0;
    const int dispW = swap ? a.srcH : a.srcW, dispH = swap ? a.srcW : a.srcH;
    const int col = blockIdx.x, cols = gridDim.x;
    const int x0 = int((long long)col * dispW / cols);
    const int x1 = max(x0 + 1, int((long long)(col + 1) * dispW / cols));
    const int sw = x1 - x0;
    // 読む行: 8 行ずつの帯を skip 本に 1 本
    const int rows = ((dispH + 7) / 8 + a.skip - 1 - a.phase) / a.skip * 8;
    const int n = sw * rows;   // 32K でも 300 万くらい
    unsigned int mine = 0;
    for (int i = tid; i < n; i += threads) {
        const int r = i / sw, dx = x0 + i - r * sw;
        const int dy = ((r >> 3) * a.skip + a.phase) * 8 + (r & 7);
        if (dy >= dispH) continue;
        int sx, sy;
        turnToSourcePixel(a.turn, a.srcW, a.srcH, dx, dy, sx, sy);
        const HdrRgb p = read(a.tex, sx, sy);
        const float u = pixelNoise(dx, dy);
        ++mine;
        if (luma) {
            const float y = HDR ? waveFromLinear(hdrLuma2020(p)) : a.kr * p.r + (1.0f - a.kr - a.kb) * p.g + a.kb * p.b;
            atomicAdd(&cnt[0][waveLevel(y, u, a.step)], 1u);
        } else {
            atomicAdd(&cnt[0][waveLevel(HDR ? waveFromLinear(p.r) : p.r, u, a.step)], 1u);
            atomicAdd(&cnt[1][waveLevel(HDR ? waveFromLinear(p.g) : p.g, u, a.step)], 1u);
            atomicAdd(&cnt[2][waveLevel(HDR ? waveFromLinear(p.b) : p.b, u, a.step)], 1u);
        }
    }
    if (mine) atomicAdd(&total, mine);
    __syncthreads();

    for (int i = tid; i < kWaveH; i += threads) {
        unsigned int* row = a.out + (kWaveH - 1 - i) * kWaveW;
        const float v0 = waveGlow(cnt[0][i], total);
        if (luma) { row[col] = pack(v0 * 0.85f, v0 * 0.95f, v0 * 0.92f); continue; }
        const float v1 = waveGlow(cnt[1][i], total), v2 = waveGlow(cnt[2][i], total);
        // 色はヒストグラムの線と同じ系統
        if (a.mode == WAVE_PARADE) {
            row[col]            = pack(v0, v0 * 0.42f, v0 * 0.42f);
            row[col + cols]     = pack(v1 * 0.36f, v1 * 0.92f, v1 * 0.56f);
            row[col + cols * 2] = pack(v2 * 0.42f, v2 * 0.68f, v2);
        } else {
            row[col] = pack(v0 + (v1 + v2) * 0.18f, v1 * 0.92f + (v0 + v2) * 0.22f, v2 + (v0 + v1) * 0.2f);
        }
    }
}

} // namespace

extern "C"
__global__ void waveform_rgba8_kernel(WaveArgs a)  { waveBody<false>(a, ReadSdr8{}); }

extern "C"
__global__ void waveform_rgba16_kernel(WaveArgs a) { waveBody<false>(a, ReadSdr16{}); }

// HDR 素材（RGBA16F）
extern "C"
__global__ void waveform_rgba16f_kernel(WaveArgs a, int gradeOn, HdrGradeArgs grade) { waveBody<true>(a, ReadHdr{ gradeOn, grade }); }
