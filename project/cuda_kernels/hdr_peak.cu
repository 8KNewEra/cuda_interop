// ==============================================================
// HDR 素材の「場面ごとの明るさ」を測る（式と約束は hdr_peak.h）
//   hdr_peak_count_kernel : 測る点の RGB の最大を数える（bins の前半 = 補正後、後半 = 補正前。補正が無ければ前半だけ）
//   hdr_peak_settle_kernel: 数えた結果から、このコマの圧縮の基準を決める（1 ブロック）。画面に出す値は shown（ピン留めしたホストメモリ）へ
//     直接書く。bins はここで 0 に戻す（次のコマ用。最初の 1 回は起動口が 0 にする）
//   どちらも変換のストリームに積むだけで、CPU は待たない。同じコマの表示・ヒストグラム・SDR への圧縮が、状態をポインタで読む
//   起動口は CUDA_ImageProcess::hdr_peak_measure
// ==============================================================
#include <cuda_runtime.h>
#include <texture_indirect_functions.h>
#include "hdr_peak.h"

extern "C"
__global__ void hdr_peak_count_kernel(unsigned int* bins, HdrPeakSource s, HdrGradeArgs grade)
{
    const int tid = threadIdx.y * blockDim.x + threadIdx.x, threads = blockDim.x * blockDim.y;
    __shared__ unsigned int n0[kHdrPeakBins], n1[kHdrPeakBins];
    for (int i = tid; i < kHdrPeakBins; i += threads) n0[i] = n1[i] = 0;
    __syncthreads();

    const HdrPeakMap& m = s.map;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m.cols) {
        for (int j = blockIdx.y * blockDim.y + threadIdx.y; j < m.rows; j += gridDim.y * blockDim.y) {
            HdrRgb c;
            if (m.px) {
                const ushort4 p = m.px[size_t(j) * m.cols + i];
                c = { __half2float(__ushort_as_half(p.x)), __half2float(__ushort_as_half(p.y)), __half2float(__ushort_as_half(p.z)) };
            } else {
                const float4 p = splitFetch<float4>(s.in, i * m.step + m.step / 2, j * m.step + m.step / 2);
                c = { p.x, p.y, p.z };
            }
            atomicAdd(&n0[hdrPeakBin(s.gradeOn ? hdrGrade(c, grade) : c)], 1u);
            if (s.gradeOn) atomicAdd(&n1[hdrPeakBin(c)], 1u);
        }
    }
    __syncthreads();
    for (int k = tid; k < kHdrPeakBins; k += threads) {
        if (n0[k]) atomicAdd(&bins[k], n0[k]);
        if (n1[k]) atomicAdd(&bins[kHdrPeakBins + k], n1[k]);
    }
}

extern "C"
__global__ void hdr_peak_settle_kernel(unsigned int* bins, HdrPeakState* state, float* shown, int gradeOn, HdrPeakStep step)
{
    __shared__ unsigned int n[kHdrPeakBins * 2];
    for (int i = threadIdx.x; i < kHdrPeakBins * 2; i += blockDim.x) { n[i] = bins[i]; bins[i] = 0; }
    __syncthreads();
    if (threadIdx.x != 0) return;
    float proc, orig, avg, avgIn;
    hdrPeakStats(n, proc, avg);
    orig = proc;
    if (gradeOn) hdrPeakStats(n + kHdrPeakBins, orig, avgIn);
    HdrPeakState s = *state;
    hdrPeakAdvance(s, proc, orig, avg, step);
    *state = s;
    *shown = s.peak[0];
}
