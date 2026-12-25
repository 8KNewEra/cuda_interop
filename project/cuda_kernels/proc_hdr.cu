// ==============================================================
// HDR 素材の処理パス（入力も出力も RGBA16F、BT.2020 のリニア）。SDR 素材の処理パスは proc_filters.cu
//   proc_color_rgba16f_kernel: 画像補正・色補正・トーンカーブ。式は hdr_grade.h
//   起動口は CUDA_ImageProcess::proc_color_hdr
//   変換と一緒に補正できないコマ（CPU デコード、一時停止中に補正前から描き直すとき）に使う（docs/IMG_PROCESS_CORE.md 5.5）
// ==============================================================
#include <cuda_runtime.h>
#include <surface_indirect_functions.h>
#include <texture_indirect_functions.h>
#include <cuda_fp16.h>
#include "split_image.h"
#include "hdr_grade.h"

extern "C"
__global__ void proc_color_rgba16f_kernel(SplitTex in, SplitSurf out, int width, int height, HdrGradeArgs a)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const float4 p = splitFetch<float4>(in, x, y);
    const HdrRgb c = hdrGrade({ p.x, p.y, p.z }, a);
    out.write(make_ushort4(__half_as_ushort(__float2half_rn(c.r)), __half_as_ushort(__float2half_rn(c.g)),
                           __half_as_ushort(__float2half_rn(c.b)), __half_as_ushort(__float2half_rn(1.0f))), x, y);
}
