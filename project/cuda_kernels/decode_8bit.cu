// ==============================================================
// 8bit 経路: デコード結果 → RGBA8（全解像度の画像へ surface 経由で直接書く）
//   8bit の素材だけが来る（9bit 以上の素材は decode_10bit.cu の RGBA16 経路。VideoEngine::wantsRgba16）
//
//   前半: NVDEC の NV12。行ごとのカーネル（decode_rows_nv12_to_rgba8_kernel、decode_rows.cuh）が本線で、
//         圧縮転送の詰めたタイルもこれで読む。画素ごとの nv12_tiles_to_rgba8_surf_kernel は先頭・pitch が 16 の倍数で
//         ないときの予備（10bit の p010_tiles_to_rgba16_surf_kernel と対。本数は tile_layout.h の 1〜16 本）。
//   後半: CPU デコード（cpudecode / avidecode）の 8bit の YUV プレーン（10bit のプレーンは decode_10bit.cu の RGBA16 経路）
//   起動口は CUDA_ImageProcess（src/imageprocess/cuda_imageprocess.cpp）
//
//   書き込みは SplitSurf::write（画素の座標で渡す。1 辺 16384 を超える画像は面に分かれる: split_image.h）。
//   色の行列とレンジは引数の YuvCoef（yuv_matrix.h。素材ごとに決める。docs/DECODE_CORE.md 5.4）。
//   どのカーネルも同じ式（yuv8_to_rgba_8bit。小数点以下は切り捨て）なので、同じ素材は NVDEC でも CPU デコードでも同じ値になる。
// ==============================================================
#include <cuda_runtime.h>
#include <surface_indirect_functions.h>
#include "decode_rows.cuh"
#include "split_image.h"
#include "yuv_matrix.h"

// ##############################################################
// NVDEC の NV12
// ##############################################################

// --------------------------------------------------------------
// 共通: 8bit の Y / U / V の 1 画素を RGBA へ（係数は YuvCoef の 8bit 用。BT.709 limited は以前の値そのまま）
// --------------------------------------------------------------
__device__ __forceinline__ uchar4 yuv8_to_rgba_8bit(int Y, int U, int V, const YuvCoef& c)
{
    float fY = (float)Y - c.yOff;
    float fU = (float)U - c.cOff;
    float fV = (float)V - c.cOff;

    float R = c.ky * fY + c.krv * fV;
    float G = c.ky * fY - c.kgu * fU - c.kgv * fV;
    float B = c.ky * fY + c.kbu * fU;

    uchar4 p;
    p.x = (uint8_t)fminf(fmaxf(R, 0.0f), 255.0f);
    p.y = (uint8_t)fminf(fmaxf(G, 0.0f), 255.0f);
    p.z = (uint8_t)fminf(fmaxf(B, 0.0f), 255.0f);
    p.w = 255;
    return p;
}

__device__ __forceinline__ uchar4 nv12_pixel_to_rgba_8bit(
    const uint8_t* Yp, size_t pitchY,
    const uint8_t* UVp, size_t pitchUV,
    int sx, int sy, const YuvCoef& c)
{
    int Y = (int)Yp[sy * pitchY + sx];

    int uv_x = sx & ~1;
    int uv_y = sy >> 1;

    int U = (int)UVp[uv_y * pitchUV + uv_x + 0];
    int V = (int)UVp[uv_y * pitchUV + uv_x + 1];
    return yuv8_to_rgba_8bit(Y, U, V, c);
}

// ==============================================================
// NVDEC の NV12 タイル → RGBA8（8bit の NVDEC 経路の本線。タイルの本数によらない）
//   行ごとの共通部（decode_rows.cuh）で読み、圧縮転送の詰めたタイルは差分を戻しながら変換する
// ==============================================================
namespace {
struct WriteRgba8 {
    SplitSurf out;
    YuvCoef   c;
    __device__ void operator()(int Y, int U, int V, int x, int y) const
    {
        out.write(yuv8_to_rgba_8bit(Y, U, V, c), x, y);
    }
};
}

extern "C"
__global__ void decode_rows_nv12_to_rgba8_kernel(
    SplitSurf out,
    P010Tiles t,
    int outW, int outH,
    YuvCoef c)
{
    decode_rows::convert<uint8_t, 8, 0>(t, outW, outH, WriteRgba8{ out, c });
}

// ==============================================================
// NVDEC の NV12 タイル → RGBA8（画素ごと。先頭・pitch が 16 の倍数でないときの予備。詰めたタイルは扱えない）
//   タイルは左上から行ごとの順（列数 t.cols）。decode_10bit.cu の p010_tiles_to_rgba16_surf_kernel と同じ形
// ==============================================================
extern "C"
__global__ void nv12_tiles_to_rgba8_surf_kernel(
    SplitSurf out,
    P010Tiles t,
    int outW, int outH,
    YuvCoef c)
{
    const int ox = blockIdx.x * blockDim.x + threadIdx.x;
    const int oy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ox >= outW || oy >= outH) return;

    const int tx = ox / t.srcW;
    const int ty = oy / t.srcH;
    const int q  = ty * t.cols + tx;
    if (tx >= t.cols || q >= t.count) return;

    const uchar4 pixel = nv12_pixel_to_rgba_8bit(t.y[q], t.yp[q], t.uv[q], t.uvp[q], ox - tx * t.srcW, oy - ty * t.srcH, c);
    out.write(pixel, ox, oy);
}

// ##############################################################
// CPU デコードの 8bit の YUV プレーン（式は NVDEC と同じ yuv8_to_rgba_8bit）
// ##############################################################

// ==============================================================
// YUV420P 8bit
// ==============================================================
extern "C"
__global__ void yuv420p_to_rgba_8bit_surf_kernel(
    SplitSurf out,
    const uint8_t* y_plane, size_t y_pitch,
    const uint8_t* u_plane, size_t u_pitch,
    const uint8_t* v_plane, size_t v_pitch,
    int width, int height,
    YuvCoef c)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int Y = y_plane[y * y_pitch + x];
    const int U = u_plane[(y >> 1) * u_pitch + (x >> 1)];
    const int V = v_plane[(y >> 1) * v_pitch + (x >> 1)];
    out.write(yuv8_to_rgba_8bit(Y, U, V, c), x, y);
}

// ==============================================================
// YUV422P 8bit
//   以前はこれだけ full range 決め打ちだった。今はほかと同じく素材の情報で決める（無ければ limited。docs/DECODE_CORE.md 5.4）
// ==============================================================
extern "C"
__global__ void yuv422p_to_rgba_8bit_surf_kernel(
    SplitSurf out,
    const uint8_t* y_plane, size_t y_pitch,
    const uint8_t* u_plane, size_t u_pitch,
    const uint8_t* v_plane, size_t v_pitch,
    int width, int height,
    YuvCoef c)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int Y = y_plane[y * y_pitch + x];
    const int U = u_plane[y * u_pitch + (x >> 1)];
    const int V = v_plane[y * v_pitch + (x >> 1)];
    out.write(yuv8_to_rgba_8bit(Y, U, V, c), x, y);
}

// ==============================================================
// UYVY422 8bit（packed）
// ==============================================================
extern "C"
__global__ void uyvy422_to_rgba_8bit_surf_kernel(
    SplitSurf out,
    const uint8_t* yuv, size_t yuv_pitch,
    int width, int height,
    YuvCoef c)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const uint8_t* row = yuv + y * yuv_pitch;
    int pair = (x >> 1) * 4;                  // U Y0 V Y1

    const int U = row[pair + 0];
    const int Y = row[pair + 1 + ((x & 1) << 1)];
    const int V = row[pair + 2];
    out.write(yuv8_to_rgba_8bit(Y, U, V, c), x, y);
}
