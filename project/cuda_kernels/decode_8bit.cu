// ==============================================================
// 8bit 経路: デコード結果 → RGBA8（全解像度の画像へ surface 経由で直接書く）
//   入力は 8bit / 10bit どちらもあるが、出力は常に RGBA8（10bit 入力も 8bit に落とす）
//
//   前半: NVDEC の NV12。行ごとのカーネル（decode_rows_nv12_to_rgba8_kernel、decode_rows.cuh）が本線で、
//         圧縮転送の詰めたタイルもこれで読む。画素ごとの nv12_tiles_to_rgba8_surf_kernel は先頭・pitch が 16 の倍数で
//         ないときの予備（10bit の p010_tiles_to_rgba16_surf_kernel と対。本数は tile_layout.h の 1〜16 本）。
//   後半: CPU デコード（cpudecode / avidecode）の YUV / RGB プレーン
//   起動口は CUDA_ImageProcess（src/imageprocess/cuda_imageprocess.cpp）
//
//   書き込みは SplitSurf::write（画素の座標で渡す。1 辺 16384 を超える画像は面に分かれる: split_image.h）。
//   色の行列は全カーネル BT.709（10bit 経路・エンコード側と同じ。HDR は非対応）。
//   レンジは limited（16-235）。yuv422p_8bit だけは旧実装どおり full range（0-255）として読む。
// ==============================================================
#include <cuda_runtime.h>
#include <surface_indirect_functions.h>
#include "decode_rows.cuh"
#include "split_image.h"

// ##############################################################
// NVDEC の NV12
// ##############################################################

// --------------------------------------------------------------
// 共通: NV12 の 1 画素を RGBA へ（BT.709 limited range）
// --------------------------------------------------------------
__device__ __forceinline__ uchar4 yuv8_to_rgba_8bit(int Y, int U, int V)
{
    float fY = (float)Y - 16.0f;
    float fU = (float)U - 128.0f;
    float fV = (float)V - 128.0f;

    float R = 1.1644f * fY + 1.7927f * fV;
    float G = 1.1644f * fY - 0.2132f * fU - 0.5329f * fV;
    float B = 1.1644f * fY + 2.1124f * fU;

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
    int sx, int sy)
{
    int Y = (int)Yp[sy * pitchY + sx];

    int uv_x = sx & ~1;
    int uv_y = sy >> 1;

    int U = (int)UVp[uv_y * pitchUV + uv_x + 0];
    int V = (int)UVp[uv_y * pitchUV + uv_x + 1];
    return yuv8_to_rgba_8bit(Y, U, V);
}

// ==============================================================
// NVDEC の NV12 タイル → RGBA8（8bit の NVDEC 経路の本線。タイルの本数によらない）
//   行ごとの共通部（decode_rows.cuh）で読み、圧縮転送の詰めたタイルは差分を戻しながら変換する
// ==============================================================
namespace {
struct WriteRgba8 {
    SplitSurf out;
    __device__ void operator()(int Y, int U, int V, int x, int y) const
    {
        out.write(yuv8_to_rgba_8bit(Y, U, V), x, y);
    }
};
}

extern "C"
__global__ void decode_rows_nv12_to_rgba8_kernel(
    SplitSurf out,
    P010Tiles t,
    int outW, int outH)
{
    decode_rows::convert<uint8_t, 8, 0>(t, outW, outH, WriteRgba8{ out });
}

// 同じ変換で、線形バッファの (offX, offY) から書く（3-3: 各 GPU がタイル 1 本を周りの縁つきの作業画像へ。
//   t は 1 本・1 列。画素の値は上の surface へ書くものと同じ）
namespace {
struct WriteRgba8Linear {
    uint8_t* out; size_t pitch; int offX, offY;
    __device__ void operator()(int Y, int U, int V, int x, int y) const
    {
        reinterpret_cast<uchar4*>(out + size_t(y + offY) * pitch)[x + offX] = yuv8_to_rgba_8bit(Y, U, V);
    }
};
}

extern "C"
__global__ void decode_rows_nv12_to_rgba8_linear_kernel(
    uint8_t* out, size_t pitch, int offX, int offY,
    P010Tiles t,
    int outW, int outH)
{
    decode_rows::convert<uint8_t, 8, 0>(t, outW, outH, WriteRgba8Linear{ out, pitch, offX, offY });
}

// ==============================================================
// NVDEC の NV12 タイル → RGBA8（画素ごと。先頭・pitch が 16 の倍数でないときの予備。詰めたタイルは扱えない）
//   タイルは左上から行ごとの順（列数 t.cols）。decode_10bit.cu の p010_tiles_to_rgba16_surf_kernel と同じ形
// ==============================================================
extern "C"
__global__ void nv12_tiles_to_rgba8_surf_kernel(
    SplitSurf out,
    P010Tiles t,
    int outW, int outH)
{
    const int ox = blockIdx.x * blockDim.x + threadIdx.x;
    const int oy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ox >= outW || oy >= outH) return;

    const int tx = ox / t.srcW;
    const int ty = oy / t.srcH;
    const int q  = ty * t.cols + tx;
    if (tx >= t.cols || q >= t.count) return;

    const uchar4 pixel = nv12_pixel_to_rgba_8bit(t.y[q], t.yp[q], t.uv[q], t.uvp[q], ox - tx * t.srcW, oy - ty * t.srcH);
    out.write(pixel, ox, oy);
}

// ##############################################################
// CPU デコードの YUV / RGB プレーン
// ##############################################################

// --------------------------------------------------------------
// 共通ヘルパ（CPU デコード用）
// --------------------------------------------------------------
__device__ __forceinline__ unsigned short load10(const unsigned short* p, int is_be)
{
    unsigned short v = *p;
    return is_be ? (unsigned short)(v >> 6) : (unsigned short)(v & 0x03FF);
}

__device__ __forceinline__ unsigned char clampu8(float v)
{
    return (unsigned char)(v < 0.f ? 0.f : (v > 255.f ? 255.f : v));
}

__device__ __forceinline__ void write_rgba(
    const SplitSurf& out, int x, int y,
    unsigned char R, unsigned char G, unsigned char B)
{
    uchar4 px = make_uchar4(R, G, B, 255);
    out.write(px, x, y);
}

// ==============================================================
// YUV420P 8bit（limited range BT.709）
// ==============================================================
extern "C"
__global__ void yuv420p_to_rgba_8bit_surf_kernel(
    SplitSurf out,
    const uint8_t* y_plane, size_t y_pitch,
    const uint8_t* u_plane, size_t u_pitch,
    const uint8_t* v_plane, size_t v_pitch,
    int width, int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    uint8_t Y = y_plane[y * y_pitch + x];

    int uv_x = x >> 1;
    int uv_y = y >> 1;

    uint8_t U = u_plane[uv_y * u_pitch + uv_x];
    uint8_t V = v_plane[uv_y * v_pitch + uv_x];

    int C = (int)Y - 16;
    int D = (int)U - 128;
    int E = (int)V - 128;

    int R = (298 * C + 459 * E + 128) >> 8;             // BT.709 limited（×256 の整数係数）
    int G = (298 * C -  55 * D - 136 * E + 128) >> 8;
    int B = (298 * C + 541 * D + 128) >> 8;

    R = min(max(R, 0), 255);
    G = min(max(G, 0), 255);
    B = min(max(B, 0), 255);

    write_rgba(out, x, y, (unsigned char)R, (unsigned char)G, (unsigned char)B);
}

// ==============================================================
// YUV420P 10bit
// ==============================================================
extern "C"
__global__ void yuv420p_to_rgba_10bit_surf_kernel(
    SplitSurf out,
    const uint8_t* y_plane, size_t y_pitch,
    const uint8_t* u_plane, size_t u_pitch,
    const uint8_t* v_plane, size_t v_pitch,
    int width, int height,
    int is_be)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const unsigned short* y_row = (const unsigned short*)(y_plane + y * y_pitch);
    const unsigned short* u_row = (const unsigned short*)(u_plane + (y >> 1) * u_pitch);
    const unsigned short* v_row = (const unsigned short*)(v_plane + (y >> 1) * v_pitch);

    unsigned short Y10 = load10(&y_row[x],      is_be);
    unsigned short U10 = load10(&u_row[x >> 1], is_be);
    unsigned short V10 = load10(&v_row[x >> 1], is_be);

    float Y = (float)(Y10 - 64)  * (1.0f / (940 - 64));
    float U = (float)(U10 - 512) * (1.0f / (960 - 64));
    float V = (float)(V10 - 512) * (1.0f / (960 - 64));

    float R = Y + 1.5748f * V;
    float G = Y - 0.1873f * U - 0.4681f * V;
    float B = Y + 1.8556f * U;

    write_rgba(out, x, y,
               clampu8(R * 255.f), clampu8(G * 255.f), clampu8(B * 255.f));
}

// ==============================================================
// YUV422P 8bit（full range BT.709。レンジは旧実装どおり full）
// ==============================================================
extern "C"
__global__ void yuv422p_to_rgba_8bit_surf_kernel(
    SplitSurf out,
    const uint8_t* y_plane, size_t y_pitch,
    const uint8_t* u_plane, size_t u_pitch,
    const uint8_t* v_plane, size_t v_pitch,
    int width, int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int Y = (int)y_plane[y * y_pitch + x];
    int U = (int)u_plane[y * u_pitch + (x >> 1)];
    int V = (int)v_plane[y * v_pitch + (x >> 1)];

    int C = Y;
    int D = U - 128;
    int E = V - 128;

    int R = C + ((1613 * E) >> 10);                     // BT.709 full（×1024 の整数係数）
    int G = C - ((192 * D + 479 * E) >> 10);
    int B = C + ((1900 * D) >> 10);

    R = min(max(R, 0), 255);
    G = min(max(G, 0), 255);
    B = min(max(B, 0), 255);

    write_rgba(out, x, y, (unsigned char)R, (unsigned char)G, (unsigned char)B);
}

// ==============================================================
// YUV422P 10bit
// ==============================================================
extern "C"
__global__ void yuv422p_to_rgba_10bit_surf_kernel(
    SplitSurf out,
    const uint8_t* y_plane, size_t y_pitch,
    const uint8_t* u_plane, size_t u_pitch,
    const uint8_t* v_plane, size_t v_pitch,
    int width, int height,
    int is_be)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const unsigned short* y_row = (const unsigned short*)(y_plane + y * y_pitch);
    const unsigned short* u_row = (const unsigned short*)(u_plane + y * u_pitch);
    const unsigned short* v_row = (const unsigned short*)(v_plane + y * v_pitch);

    unsigned short Y10 = load10(&y_row[x],      is_be);
    unsigned short U10 = load10(&u_row[x >> 1], is_be);
    unsigned short V10 = load10(&v_row[x >> 1], is_be);

    float Y = (float)(Y10 - 64)  * (1.0f / (940 - 64));
    float U = (float)(U10 - 512) * (1.0f / (960 - 64));
    float V = (float)(V10 - 512) * (1.0f / (960 - 64));

    float R = Y + 1.5748f * V;
    float G = Y - 0.1873f * U - 0.4681f * V;
    float B = Y + 1.8556f * U;

    write_rgba(out, x, y,
               clampu8(R * 255.f), clampu8(G * 255.f), clampu8(B * 255.f));
}

// ==============================================================
// UYVY422 8bit（packed）
// ==============================================================
extern "C"
__global__ void uyvy422_to_rgba_8bit_surf_kernel(
    SplitSurf out,
    const uint8_t* yuv, size_t yuv_pitch,
    int width, int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const uint8_t* row = yuv + y * yuv_pitch;
    int pair = (x >> 1) * 4;                  // U Y0 V Y1

    uint8_t U = row[pair + 0];
    uint8_t Y = row[pair + 1 + ((x & 1) << 1)];
    uint8_t V = row[pair + 2];

    int C = (int)Y - 16;
    int D = (int)U - 128;
    int E = (int)V - 128;

    int R = (298 * C + 459 * E + 128) >> 8;             // BT.709 limited（×256 の整数係数）
    int G = (298 * C -  55 * D - 136 * E + 128) >> 8;
    int B = (298 * C + 541 * D + 128) >> 8;

    R = min(max(R, 0), 255);
    G = min(max(G, 0), 255);
    B = min(max(B, 0), 255);

    write_rgba(out, x, y, (unsigned char)R, (unsigned char)G, (unsigned char)B);
}

// ==============================================================
// GBRP10 → RGBA8
//   呼び出し側が r/g/b の順で正しいプレーンを渡すこと
//   （AVFrame の data[] は G,B,R の順）
// ==============================================================
extern "C"
__global__ void rgb_to_rgba_10bit_surf_kernel(
    SplitSurf out,
    const uint8_t* r_plane, size_t r_pitch,
    const uint8_t* g_plane, size_t g_pitch,
    const uint8_t* b_plane, size_t b_pitch,
    int width, int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const unsigned short* Rp = (const unsigned short*)(r_plane + y * r_pitch);
    const unsigned short* Gp = (const unsigned short*)(g_plane + y * g_pitch);
    const unsigned short* Bp = (const unsigned short*)(b_plane + y * b_pitch);

    unsigned char R8 = (unsigned char)((Rp[x] + 2) >> 2);
    unsigned char G8 = (unsigned char)((Gp[x] + 2) >> 2);
    unsigned char B8 = (unsigned char)((Bp[x] + 2) >> 2);

    write_rgba(out, x, y, R8, G8, B8);
}
