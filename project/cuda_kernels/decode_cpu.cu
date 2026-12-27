// ==============================================================
// CPU デコードのプレーン → RGBA8 / RGBA16（全解像度の画像へ surface 経由で直接書く。docs/DECODE_CORE.md 4.1）
//
//   画素形式ごとのカーネルは書かない。デコーダが FFmpeg の画素形式の表から作った PlaneLayout（plane_layout.h）を
//   受け取り、成分ごとに「どのプレーンの何バイト目から何ビット」を読む。式も plane_layout.h（ホストでも同じコードを動かして
//   以前の 6 つのカーネルと全画素同じ値になることを確かめた）。
//   RGBA8 / RGBA16 のどちらに書くかは VideoEngine が素材で決める（PlaneLayout::wants16）。
//   起動口は CUDA_ImageProcess::cpu_frame_to_surf（src/imageprocess/cuda_imageprocess.cpp）
// ==============================================================
#include <cuda_runtime.h>
#include <surface_indirect_functions.h>
#include <stdint.h>
#include "orientation.h"
#include "split_image.h"
#include "plane_layout.h"
#include "hdr_color.h"
#include "log_color.h"
#include "half4.cuh"

extern "C"
__global__ void cpu_to_rgba8_kernel(SplitSurf out, PlanePtrs src, PlaneLayout L, int width, int height, YuvCoef c)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const PlRgba8 p = pl_pixel_rgba8(src, L, x, y, c);
    out.write(make_uchar4(p.r, p.g, p.b, p.a), x, y);
}

extern "C"
__global__ void cpu_to_rgba16_kernel(SplitSurf out, PlanePtrs src, PlaneLayout L, int width, int height, YuvCoef c)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const PlRgba16 p = pl_pixel_rgba16(src, L, x, y, c);
    out.write(make_ushort4(p.r, p.g, p.b, p.a), x, y);
}

// HDR 素材（PQ / HLG。整数。8bit 以下も）→ RGBA16F（BT.2020 のリニア。hdr_color.h）。信号の読み方は RGBA16 と同じ
extern "C"
__global__ void cpu_to_rgba16f_kernel(SplitSurf out, PlanePtrs src, PlaneLayout L, int width, int height, YuvCoef c, HdrSource hs)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const PlRgba16 p = pl_pixel_rgba16(src, L, x, y, c);
    const float k = 1.0f / 65535.0f;
    const HdrRgb v = hdrToLinear(p.r * k, p.g * k, p.b * k, hs);
    out.write(half4(v.r, v.g, v.b), x, y);
}

// Log 素材（log_color.h）。100% を超える信号も使うので、0..1 に切らずに読む。LUT の結果が SDR なら RGBA16、ほかは RGBA16F へ
extern "C"
__global__ void cpu_log_kernel(SplitSurf out, PlanePtrs src, PlaneLayout L, int width, int height, YuvCoef c, LogArgs a)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    HdrRgb v;
    pl_signal(src, L, x, y, c, v.r, v.g, v.b);
    v = logConvert(v, a);
    if (a.out == LOG_OUT_LUT_SDR) out.write(make_ushort4(pl_to_u16(v.r), pl_to_u16(v.g), pl_to_u16(v.b), 65535), x, y);
    else                          out.write(half4(v.r, v.g, v.b), x, y);
}

// src の A を dst の A へ（透明のまま保存するとき。処理パスは A を持ち越さないので、処理後に入力の A を戻す）
extern "C"
__global__ void alpha_copy_kernel(SplitSurf src, SplitSurf dst, int width, int height, int is16)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    if (is16) {
        ushort4 p = dst.read<ushort4>(x, y);
        p.w = src.read<ushort4>(x, y).w;
        dst.write(p, x, y);
    } else {
        uchar4 p = dst.read<uchar4>(x, y);
        p.w = src.read<uchar4>(x, y).w;
        dst.write(p, x, y);
    }
}

// 向きを直した写しを作る（画像保存）。width × height は元画像の大きさ、dst は直した後の大きさ。bpp = 1 画素のバイト数（4 / 8）
extern "C"
__global__ void turn_copy_kernel(const uint8_t* src, size_t srcPitch, uint8_t* dst, size_t dstPitch, int width, int height, int turn, int bpp)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const bool swap = (turn & kTurnSwap) != 0;
    if (x >= (swap ? height : width) || y >= (swap ? width : height)) return;
    int sx, sy;
    turnToSourcePixel(turn, width, height, x, y, sx, sy);
    const uint8_t* s = src + (size_t)sy * srcPitch;
    uint8_t*       d = dst + (size_t)y * dstPitch;
    if (bpp == 8) reinterpret_cast<ushort4*>(d)[x] = reinterpret_cast<const ushort4*>(s)[sx];
    else          reinterpret_cast<uchar4*>(d)[x]  = reinterpret_cast<const uchar4*>(s)[sx];
}

// A を不透明にする（画像保存の写し。背景が市松模様のとき、全解像度の画像の A にはアルファが入っている）
extern "C"
__global__ void alpha_opaque_kernel(uint8_t* img, size_t pitch, int width, int height, int is16)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    uint8_t* row = img + (size_t)y * pitch;
    if (is16) reinterpret_cast<uint16_t*>(row)[x * 4 + 3] = 65535;
    else      row[x * 4 + 3] = 255;
}
