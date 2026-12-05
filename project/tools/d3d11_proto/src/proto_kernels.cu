// 試作の CUDA カーネル
//   drawPattern: 全解像度の元画像に試験用の模様（デコード結果の書き込みの代わり）
//   downscale  : 元画像 → 画面の大きさ。出力 1 画素が覆う元画像の範囲を、重なる面積で重み付けして平均する
//                （端の画素は重なった割合だけ入れる。拡大になるときは最寄りの 1 画素に近い値になる）
//                平均はガンマのかかった値のまま取る（試作。本体へ入れるときに線形で平均するか決める）
#include "proto_kernels.h"

#include <cuda_fp16.h>

namespace proto {
namespace {

struct RGBA { float r, g, b, a; };

__device__ inline void storeSrc(uchar4* p, float r, float g, float b)
{
    *p = make_uchar4((unsigned char)(r * 255.f + .5f), (unsigned char)(g * 255.f + .5f),
                     (unsigned char)(b * 255.f + .5f), 255);
}
__device__ inline void storeSrc(ushort4* p, float r, float g, float b)
{
    *p = make_ushort4((unsigned short)(r * 65535.f + .5f), (unsigned short)(g * 65535.f + .5f),
                      (unsigned short)(b * 65535.f + .5f), 65535);
}

__device__ inline RGBA loadSrc(const uchar4* p)
{
    const uchar4 v = *p;
    const float k = 1.f / 255.f;
    return { v.x * k, v.y * k, v.z * k, v.w * k };
}
__device__ inline RGBA loadSrc(const ushort4* p)
{
    const ushort4 v = *p;
    const float k = 1.f / 65535.f;
    return { v.x * k, v.y * k, v.z * k, v.w * k };
}

__device__ inline float clamp01(float v) { return fminf(fmaxf(v, 0.f), 1.f); }

__device__ inline void storeDisp(cudaSurfaceObject_t s, int x, int y, const RGBA& c, DispFormat f)
{
    if (f == DispFormat::RGBA8) {
        const uchar4 v = make_uchar4((unsigned char)(clamp01(c.r) * 255.f + .5f), (unsigned char)(clamp01(c.g) * 255.f + .5f),
                                     (unsigned char)(clamp01(c.b) * 255.f + .5f), 255);
        surf2Dwrite(v, s, x * int(sizeof(uchar4)), y);
    } else {
        const ushort4 v = make_ushort4(__half_as_ushort(__float2half(c.r)), __half_as_ushort(__float2half(c.g)),
                                       __half_as_ushort(__float2half(c.b)), __half_as_ushort(__float2half(1.f)));
        surf2Dwrite(v, s, x * int(sizeof(ushort4)), y);
    }
}

// 模様: 横は赤の濃淡・縦は緑の濃淡 / 1024 px ごとの白い格子（4 px 幅）/ 毎コマ 32 px 右へ動く赤い縦帯（96 px 幅）
//       真ん中の 1/4 は 1 px の白黒の市松（縮小後に一様な灰色 0.5 なら面積平均が効いている。縞が出たら間引きになっている）
template <typename P>
__global__ void k_pattern(char* base, size_t pitch, int w, int h, long long frame)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    float r = float(x) / float(w - 1);
    float g = float(y) / float(h - 1);
    float b = 0.25f;
    if ((x & 1023) < 4 || (y & 1023) < 4) r = g = b = 1.f;
    const long long band = (static_cast<long long>(x) + frame * 32) % 2048;
    if (band < 96) { r = 1.f; g = b = 0.1f; }
    const int cx = x - w / 2, cy = y - h / 2;
    if (abs(cx) < w / 8 && abs(cy) < h / 8) r = g = b = ((x ^ y) & 1) ? 1.f : 0.f;
    storeSrc(reinterpret_cast<P*>(base + size_t(y) * pitch) + x, r, g, b);
}

template <typename P>
__global__ void k_downscale(const char* src, size_t pitch, int sw, int sh,
                            cudaSurfaceObject_t dst, int dw, int dh, DispFormat dfmt)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dw || y >= dh) return;
    const float sx = float(sw) / float(dw), sy = float(sh) / float(dh);
    const float x0 = x * sx, x1 = x0 + sx;
    const float y0 = y * sy, y1 = y0 + sy;
    const int ix0 = int(x0), ix1 = min(sw, int(ceilf(x1)));
    const int iy0 = int(y0), iy1 = min(sh, int(ceilf(y1)));
    RGBA acc{0, 0, 0, 0};
    float wsum = 0.f;
    for (int j = iy0; j < iy1; ++j) {
        const float wy = fminf(y1, float(j + 1)) - fmaxf(y0, float(j));
        const P* row = reinterpret_cast<const P*>(src + size_t(j) * pitch);
        for (int i = ix0; i < ix1; ++i) {
            const float wgt = (fminf(x1, float(i + 1)) - fmaxf(x0, float(i))) * wy;
            const RGBA c = loadSrc(row + i);
            acc.r += c.r * wgt; acc.g += c.g * wgt; acc.b += c.b * wgt; acc.a += c.a * wgt;
            wsum += wgt;
        }
    }
    const float inv = wsum > 0.f ? 1.f / wsum : 0.f;
    storeDisp(dst, x, y, { acc.r * inv, acc.g * inv, acc.b * inv, acc.a * inv }, dfmt);
}

dim3 gridFor(int w, int h, dim3 block)
{
    return dim3((w + block.x - 1) / block.x, (h + block.y - 1) / block.y);
}

} // namespace

void drawPattern(void* src, size_t pitch, int w, int h, SrcFormat fmt, long long frame, cudaStream_t s)
{
    const dim3 block(32, 8);
    const dim3 grid = gridFor(w, h, block);
    if (fmt == SrcFormat::RGBA8) k_pattern<uchar4><<<grid, block, 0, s>>>(static_cast<char*>(src), pitch, w, h, frame);
    else                         k_pattern<ushort4><<<grid, block, 0, s>>>(static_cast<char*>(src), pitch, w, h, frame);
}

void downscale(const void* src, size_t pitch, int sw, int sh, SrcFormat sfmt,
               cudaSurfaceObject_t dst, int dw, int dh, DispFormat dfmt, cudaStream_t s)
{
    const dim3 block(16, 16);
    const dim3 grid = gridFor(dw, dh, block);
    const char* p = static_cast<const char*>(src);
    if (sfmt == SrcFormat::RGBA8) k_downscale<uchar4><<<grid, block, 0, s>>>(p, pitch, sw, sh, dst, dw, dh, dfmt);
    else                          k_downscale<ushort4><<<grid, block, 0, s>>>(p, pitch, sw, sh, dst, dw, dh, dfmt);
}

} // namespace proto
