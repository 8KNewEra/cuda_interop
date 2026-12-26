// ==============================================================
// HDR 素材の全解像度の処理後（RGBA16F、リニア。補正前の入力を渡し、ここで補正をかけることもできる）→ SDR の画像（RGBA16。FrameStore::sdr）
//   画像保存と SDR での書き出しのコマだけ通す（ふつうの再生は通らない: 表示は display_view、ヒストグラムは
//   histogram_10bit.cu が処理後から直接作る）。式は hdr_color.h（表示と同じ）
//   起動口は CUDA_ImageProcess::hdr_to_sdr16
// ==============================================================
#include <cuda_runtime.h>
#include <surface_indirect_functions.h>
#include <texture_indirect_functions.h>
#include "split_image.h"
#include "hdr_grade.h"

extern "C"
__global__ void hdr_to_sdr16_kernel(SplitTex in, SplitSurf out, int width, int height, float peak, const float* scenePeak, int gradeOn, HdrGradeArgs grade, HdrLook look)
{
    if (scenePeak) peak = *scenePeak;   // 場面ごとの明るさ（hdr_peak.h）
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const float4 p = splitFetch<float4>(in, x, y);
    const HdrRgb v = { p.x, p.y, p.z };
    const HdrRgb c = hdrToSdr(gradeOn ? hdrGrade(v, grade) : v, peak, look);
    out.write(make_ushort4((unsigned short)(c.r * 65535.0f + 0.5f), (unsigned short)(c.g * 65535.0f + 0.5f),
                           (unsigned short)(c.b * 65535.0f + 0.5f), 65535), x, y);
}
