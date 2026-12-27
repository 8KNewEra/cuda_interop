// ==============================================================
// 10bit 経路: RGBA16 の全解像度の画像からの出力変換
//
//   encode_rows_rgba16_to_nv12_kernel / encode_rows_rgba16_to_p010_kernel
//                                   : エンコード入力の NV12（8bit 出力）/ P010（10bit 出力。HEVC Main10 / AV1 10bit）へ。
//                                     行ごと（encode_rows.cuh）、タイル分割共通。圧縮転送のタイルは詰めた並びへ直接書く
//   encode_rows_rgba16f_to_p010_kernel : HDR 素材の入力（RGBA16F）→ BT.2020 の PQ / HLG の P010（HDR のまま書き出すとき）
//   encode_rows_rgba16f_to_log_p010_kernel : Log 素材の入力（RGBA16F）→ 元の Log・原色の P010（Log のまま書き出すとき）
//   rgba16_to_rgba8_tex_kernel      : 画像保存用の RGBA8 へ（JPEG / BMP、8bit を選んだ PNG / TIFF）
//
//   8bit に落とす 2 本（NV12 / RGBA8）は dither != 0 のとき、四捨五入の前に ±0.5 段階のノイズを足す
//   （なめらかなグラデーションの縞を目立たなくする）。ノイズは座標とチャンネルから決まるので毎回同じ
//   （フレーム間でちらつかない）。値をそのまま見たいとき（解析）は dither = 0
//
//   全解像度の画像（上の行が 0 行目）を texture object 経由で直接読む（面に分かれた画像は SplitTex で読む）。
//   NV12 の変換式は encode_8bit.cu と同じ（BT.709 limited range、四捨五入、色差は 2×2 の平均）。
//   P010 は decode_10bit.cu の逆変換（BT.709 limited range）。色差は 2×2 の平均。
//   起動口は CUDA_ImageProcess（src/imageprocess/cuda_imageprocess.cpp）
// ==============================================================
#include <cuda_runtime.h>
#include <texture_indirect_functions.h>
#include <stdint.h>
#include "tiles_10bit.h"   // NV12Tiles
#include "encode_rows.cuh"
#include "hdr_color.h"     // hdrFromLinear
#include "log_color.h"     // logFromLinear
#include "split_image.h"   // SplitTex（全解像度の画像。1 辺 16384 を超えると面に分かれる）

// テクスチャから 1 画素読み、0..255 の float にする（unnormalized / point sampling）
__device__ __forceinline__ float3 fetch_rgb255(const SplitTex& In, int x, int y)
{
    ushort4 p = splitFetch<ushort4>(In, x, y);
    const float k = 255.0f / 65535.0f;
    return make_float3(p.x * k, p.y * k, p.z * k);
}

// 0..255 に収めて四捨五入
__device__ __forceinline__ uint8_t round_u8(float v)
{
    return (uint8_t)(fminf(fmaxf(v, 0.0f), 255.0f) + 0.5f);
}

// ディザ用のノイズ（-0.5 .. +0.5。座標とチャンネル c から決まるハッシュ）
__device__ __forceinline__ float dither_noise(int x, int y, int c)
{
    unsigned int h = (unsigned int)x * 0x8da6b343u ^ (unsigned int)y * 0xd8163841u ^ (unsigned int)c * 0xcb1ab31fu;
    h ^= h >> 13;  h *= 0x5bd1e995u;  h ^= h >> 15;
    return (float)(h & 0xFFFFu) * (1.0f / 65536.0f) - 0.5f;
}

// ---- 色の計算 ----
// NV12（8bit 出力）: c は 0..255（fetch_rgb255）。dn = 1 ならディザ（(x, y) は画像の座標、色差は 2×2 の左上）
__device__ __forceinline__ int nv12_luma_255(float3 c, float dn, int x, int y)
{
    const float yf = 0.1826f * c.x + 0.6142f * c.y + 0.0620f * c.z + 16.0f;
    return round_u8(yf + dn * dither_noise(x, y, 0));
}
__device__ __forceinline__ void nv12_chroma_255(float3 a, float dn, int x, int y, int& u, int& v)
{
    const float uf = -0.1006f * a.x - 0.3386f * a.y + 0.4392f * a.z + 128.0f;
    const float vf =  0.4392f * a.x - 0.3989f * a.y - 0.0403f * a.z + 128.0f;
    u = round_u8(uf + dn * dither_noise(x, y, 1));
    v = round_u8(vf + dn * dither_noise(x, y, 2));
}

// P010（10bit 出力）: c は 0..1（fetch_rgb01）。戻り値は 0..1023（P010 の並びへ書くときに <<6）
__device__ __forceinline__ float3 fetch_rgb01(const SplitTex& In, int x, int fy)
{
    ushort4 p = splitFetch<ushort4>(In, x, fy);
    return make_float3(p.x / 65535.0f, p.y / 65535.0f, p.z / 65535.0f);
}
__device__ __forceinline__ float luma709(float3 c) { return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z; }
__device__ __forceinline__ int round10(float v) { return (int)(fminf(fmaxf(v, 0.0f), 1023.0f) + 0.5f); }   // 0..1023 に収めて四捨五入
__device__ __forceinline__ int p010_luma(float3 c) { return round10(64.0f + 876.0f * luma709(c)); }
__device__ __forceinline__ void p010_chroma(float3 a, int& u, int& v)
{
    const float ya = luma709(a);
    u = round10(512.0f + 896.0f * (a.z - ya) / 1.8556f);   // Cb
    v = round10(512.0f + 896.0f * (a.x - ya) / 1.5748f);   // Cr
}

// ==============================================================
// RGBA16 → NV12 / P010（行ごと。タイル分割共通。encode_rows.cuh）
// ==============================================================
namespace {
struct ConvRgba16ToNv12 {
    using T = uint8_t;
    static constexpr int BITS = 8, SHIFT = 0;
    SplitTex in;
    float dn;   // ディザ（1 / 0）
    __device__ float3 fetch(int x, int fy) const { return fetch_rgb255(in, x, fy); }
    __device__ int luma(float3 c, int x, int y) const { return nv12_luma_255(c, dn, x, y); }
    __device__ void chroma(float3 a, int x, int y, int& u, int& v) const { nv12_chroma_255(a, dn, x, y, u, v); }
};
struct ConvRgba16ToP010 {
    using T = uint16_t;
    static constexpr int BITS = 10, SHIFT = 6;
    SplitTex in;
    __device__ float3 fetch(int x, int fy) const { return fetch_rgb01(in, x, fy); }
    __device__ int luma(float3 c, int, int) const { return p010_luma(c); }
    __device__ void chroma(float3 a, int, int, int& u, int& v) const { p010_chroma(a, u, v); }
};
// HDR: 画素ごとにリニア → 信号（R'G'B'）にしてから、BT.2020（非定輝度）limited の YUV へ。色差は信号の 2×2 の平均（SDR と同じやり方）
struct ConvRgba16fToP010 {
    using T = uint16_t;
    static constexpr int BITS = 10, SHIFT = 6;
    SplitTex in;
    int trc;
    __device__ float3 fetch(int x, int fy) const
    {
        const float4 p = splitFetch<float4>(in, x, fy);
        const HdrRgb s = hdrFromLinear({ p.x, p.y, p.z }, trc);
        return make_float3(s.r, s.g, s.b);
    }
    __device__ static float luma2020(float3 c) { return hdrLuma2020({ c.x, c.y, c.z }); }
    __device__ int luma(float3 c, int, int) const { return round10(64.0f + 876.0f * luma2020(c)); }
    __device__ void chroma(float3 a, int, int, int& u, int& v) const
    {
        const float ya = luma2020(a);
        u = round10(512.0f + 896.0f * (a.z - ya) / 1.8814f);   // Cb
        v = round10(512.0f + 896.0f * (a.x - ya) / 1.4746f);   // Cr
    }
};
// Log: リニア → Log の信号にしてから、素材と同じ行列の limited の YUV へ
struct ConvRgba16fToLogP010 {
    using T = uint16_t;
    static constexpr int BITS = 10, SHIFT = 6;
    SplitTex in;
    LogEncodeArgs e;
    __device__ float3 fetch(int x, int fy) const
    {
        const float4 p = splitFetch<float4>(in, x, fy);
        const HdrRgb s = logFromLinear({ p.x, p.y, p.z }, e);
        return make_float3(s.r, s.g, s.b);
    }
    __device__ float lumaOf(float3 c) const { return e.kr * c.x + (1.0f - e.kr - e.kb) * c.y + e.kb * c.z; }
    __device__ int luma(float3 c, int, int) const { return round10(64.0f + 876.0f * lumaOf(c)); }
    __device__ void chroma(float3 a, int, int, int& u, int& v) const
    {
        const float ya = lumaOf(a);
        u = round10(512.0f + 896.0f * (a.z - ya) / (2.0f - 2.0f * e.kb));
        v = round10(512.0f + 896.0f * (a.x - ya) / (2.0f - 2.0f * e.kr));
    }
};
}

extern "C"
__global__ void encode_rows_rgba16_to_nv12_kernel(
    SplitTex In, NV12Tiles t, int srcW, int srcH, int dither)
{
    encode_rows::convert(t, srcW, srcH, ConvRgba16ToNv12{ In, dither ? 1.0f : 0.0f });
}

extern "C"
__global__ void encode_rows_rgba16_to_p010_kernel(
    SplitTex In, NV12Tiles t, int srcW, int srcH)
{
    encode_rows::convert(t, srcW, srcH, ConvRgba16ToP010{ In });
}

extern "C"
__global__ void encode_rows_rgba16f_to_p010_kernel(
    SplitTex In, NV12Tiles t, int srcW, int srcH, int trc)
{
    encode_rows::convert(t, srcW, srcH, ConvRgba16fToP010{ In, trc });
}

extern "C"
__global__ void encode_rows_rgba16f_to_log_p010_kernel(
    SplitTex In, NV12Tiles t, int srcW, int srcH, LogEncodeArgs e)
{
    encode_rows::convert(t, srcW, srcH, ConvRgba16fToLogP010{ In, e });
}

// RGBA16 → RGBA8（画像保存用。上下はそのまま。保存側で反転する）
extern "C"
__global__ void rgba16_to_rgba8_tex_kernel(
    SplitTex In,
    uint8_t* out, size_t pitch,
    int width, int height,
    int dither, int keepAlpha)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const float dn = dither ? 1.0f : 0.0f;
    const float3 c = fetch_rgb255(In, x, y);
    const uint8_t a = keepAlpha ? round_u8(splitFetch<ushort4>(In, x, y).w * (255.0f / 65535.0f)) : (uint8_t)255;
    uchar4* row = reinterpret_cast<uchar4*>(out + y * pitch);
    row[x] = make_uchar4(round_u8(c.x + dn * dither_noise(x, y, 0)),
                         round_u8(c.y + dn * dither_noise(x, y, 1)),
                         round_u8(c.z + dn * dither_noise(x, y, 2)), a);
}
