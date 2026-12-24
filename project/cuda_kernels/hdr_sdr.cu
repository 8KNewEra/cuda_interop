// ==============================================================
// HDR 素材の全解像度の入力（RGBA16F、リニア）→ 処理後の画像（RGBA16、SDR）
//   画像保存・書き出し・ヒストグラム・スポイトは処理後の画像（RGBA16）を読む。HDR 素材でそれらが要るコマだけ通す
//   （ふつうの再生は通らない: 表示は display_view が入力から直接作る）。式は hdr_color.h（表示と同じ）
//   起動口は CUDA_ImageProcess::hdr_to_sdr16
// ==============================================================
#include <cuda_runtime.h>
#include <surface_indirect_functions.h>
#include <texture_indirect_functions.h>
#include "split_image.h"
#include "hdr_color.h"

extern "C"
__global__ void hdr_to_sdr16_kernel(SplitTex in, SplitSurf out, int width, int height, float peak)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const float4 p = splitFetch<float4>(in, x, y);
    const HdrRgb c = hdrToSdr({ p.x, p.y, p.z }, peak);
    out.write(make_ushort4((unsigned short)(c.r * 65535.0f + 0.5f), (unsigned short)(c.g * 65535.0f + 0.5f),
                           (unsigned short)(c.b * 65535.0f + 0.5f), 65535), x, y);
}
