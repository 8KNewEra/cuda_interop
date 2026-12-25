// ==============================================================
// 処理パスの CUDA カーネル（引数と約束は proc_filters.h。起動口は CUDA_ImageProcess の proc_*）
//   color   : colorcorrect.frag（明るさ → コントラスト → シャドウ / ハイライト → ガンマ →
//             色温度・ティント・ゲイン・オフセット → R/G/B ガンマ → 彩度 → トーンカーブ）
//   convolve: gaussian.frag / averaging.frag（係数の畳み込み。ガウシアンはシャープ化も）
//   sobel   : sobel.frag（エッジのみ / ピーキング）
//   copy    : 素通し（全部 OFF のとき。averaging.frag の u_filterEnabled = 0 と同じ）
//   中身は画素の型（uchar4 = RGBA8 / ushort4 = RGBA16）のテンプレート（*Body）にして、ファイルの最後で
//   8bit 経路・10bit 経路ごとに extern "C" のカーネルを並べる（他の .cu と同じく名前をそのまま公開）
//   HDR 素材（RGBA16F）の畳み込み・ソーベルも同じ本体。違うのは画素の読み書き（HdrPx）だけ。補正だけのパスは proc_hdr.cu
//   補正の 1 画素の式は proc_color.cuh（変換しながら補正するカーネルと共用）
//   計算の順番・式はシェーダと同じにしてある（足す順番も同じ。差は pow などの精度の違いだけになる）
//   速さのために:
//   ・畳み込み・ソーベルは、ブロックが使う範囲（周り R 画素込み）を 1 回だけ読んで共有メモリへ置いてから計算する
//   ・補正（color）が次のパスの前にあるときは、次のパスが読むときに補正をかける（補正だけのパスを作らない）。
//     補正の結果はパスの間と同じ形式（RGBA8 / RGBA16）へ丸めてから使うので、パスごとに書いたのと同じ値になる
// ==============================================================
#include "proc_filters.h"
#include "proc_color.cuh"   // applyColor（補正の 1 画素の式）
#include <cuda_fp16.h>

namespace procgpu {
namespace {

__device__ __forceinline__ int   clampi(int v, int lo, int hi) { return min(max(v, lo), hi); }

// ---- 読み書き ----
__device__ __forceinline__ uchar4 ldg(const uchar4* p)   { return __ldg(p); }
__device__ __forceinline__ ushort4 ldg(const ushort4* p) { return __ldg(p); }

template <typename P>
__device__ __forceinline__ P loadRaw(const Image& im, int x, int y)
{
    if (im.ptr) return ldg(reinterpret_cast<const P*>(static_cast<const char*>(im.ptr) + size_t(y) * im.pitch) + x);
    return im.surf.read<P>(x, y);
}

template <typename P>
__device__ __forceinline__ void storeRaw(const Image& im, int x, int y, P v)
{
    if (im.ptr) reinterpret_cast<P*>(static_cast<char*>(im.ptr) + size_t(y) * im.pitch)[x] = v;
    else        im.surf.write(v, x, y);
}

// 端の画素を伸ばして読む（GL の CLAMP_TO_EDGE）
template <typename P>
__device__ __forceinline__ F3 loadClamped(const Image& im, int x, int y, int w, int h)
{
    return toF(loadRaw<P>(im, clampi(x, 0, w - 1), clampi(y, 0, h - 1)));
}

// ---- 畳み込み・ソーベルの画素の読み書き（SDR / HDR で違うのはここだけ）----
//   read: 計算に使う値で読む（最初のパスは補正もかける）、gray: 輪郭の明るさ、limit: シャープ化の後の範囲、
//   edge: 輪郭の強さ（SDR の 0..1 に合わせる）、edgeValue: 輪郭だけを出すときの明るさ、write: 書く
template <typename P>
struct SdrPx
{
    using Args = ColorArgs;
    __device__ __forceinline__ static F3 read(const Image& im, int x, int y, int w, int h, int usePre, const Args& pre)
    {
        const F3 c = loadClamped<P>(im, x, y, w, h);
        return usePre ? quantize<P>(applyColor(c, pre)) : c;
    }
    __device__ __forceinline__ static float gray(F3 c, int mode) { return mode == 0 ? c.r : (0.299f * c.r + 0.587f * c.g + 0.114f * c.b); }
    __device__ __forceinline__ static float limit(float v, const Args&) { return clamp01(v); }
    __device__ __forceinline__ static float edge(float gx, float gy) { return sqrtf(gx * gx + gy * gy); }
    __device__ __forceinline__ static float edgeValue(float mag, const Args&) { return mag; }
    // p から q へ、割合 t だけ混ぜる（縮めるときの平均と同じ混ざり方: SDR は値のまま、HDR はリニア）
    __device__ __forceinline__ static F3 blend(F3 p, F3 q, float t, const Args&) { return { mixf(p.r, q.r, t), mixf(p.g, q.g, t), mixf(p.b, q.b, t) }; }
    __device__ __forceinline__ static void  write(const Image& im, int x, int y, F3 c, const Args&) { storeRaw(im, x, y, fromF(c, (P*)nullptr)); }
};

struct HdrPx
{
    using Args = HdrFilterArgs;
    __device__ __forceinline__ static float f(unsigned short v) { return __half2float(__ushort_as_half(v)); }
    __device__ __forceinline__ static unsigned short h(float v) { return __half_as_ushort(__float2half_rn(v)); }
    __device__ __forceinline__ static F3 read(const Image& im, int x, int y, int w, int hh, int, const Args& a)
    {
        const ushort4 p = loadRaw<ushort4>(im, clampi(x, 0, w - 1), clampi(y, 0, hh - 1));
        if (!a.srcLinear) return { f(p.x), f(p.y), f(p.z) };
        const HdrRgb c = hdrGradeToScale({ f(p.x), f(p.y), f(p.z) }, a.grade);
        return { c.r, c.g, c.b };
    }
    __device__ __forceinline__ static float gray(F3 c, int mode) { return mode == 0 ? c.r : hdrGradeLuma({ c.r, c.g, c.b }); }
    __device__ __forceinline__ static float limit(float v, const Args& a) { return fminf(fmaxf(v, 0.0f), a.grade.top); }
    __device__ __forceinline__ static float edge(float gx, float gy) { return sqrtf(gx * gx + gy * gy) * (1.0f / kHdrGradeStep); }
    // 輪郭だけのとき: SDR で同じ値を出したのと同じ明るさに（白 = 203 nit）
    __device__ __forceinline__ static float edgeValue(float mag, const Args& a) { return hdrToGrade(__powf(clamp01(mag), 2.2f), a.grade); }
    __device__ __forceinline__ static float blend1(float p, float q, float t, const HdrGradeArgs& g) { return hdrToGrade(mixf(hdrFromGrade(p, g), hdrFromGrade(q, g), t), g); }
    __device__ __forceinline__ static F3 blend(F3 p, F3 q, float t, const Args& a)
    {
        return { blend1(p.r, q.r, t, a.grade), blend1(p.g, q.g, t, a.grade), blend1(p.b, q.b, t, a.grade) };
    }
    __device__ __forceinline__ static void write(const Image& im, int x, int y, F3 c, const Args& a)
    {
        c = { limit(c.r, a), limit(c.g, a), limit(c.b, a) };
        if (a.dstLinear) c = { hdrFromGrade(c.r, a.grade), hdrFromGrade(c.g, a.grade), hdrFromGrade(c.b, a.grade) };
        storeRaw(im, x, y, make_ushort4(h(c.r), h(c.g), h(c.b), h(1.0f)));
    }
};

// 補正だけのパス
template <typename P>
__device__ __forceinline__ void colorBody(const Image& src, const Image& dst, int w, int h, const ColorArgs& a)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    storeRaw(dst, x, y, fromF(applyColor(toF(loadRaw<P>(src, x, y)), a), (P*)nullptr));
}

// ---- 共有メモリの窓（畳み込み・ソーベル共用）----
//   ブロック kTileBX×kTileBY スレッドで 32×32 画素を受け持つ（1 スレッドが縦に続く kTileRows 画素）。窓は周り R 画素を
//   足した (32 + 2R)×(32 + 2R)。読むときに補正（pre）をかけて丸める。w には輝度（ソーベル用。grayMode < 0 なら 0）

template <typename X, int TW, int TH>
__device__ __forceinline__ void loadTile(float4 (&tile)[TH][TW], const Image& src, int x0, int y0, int w, int h,
                                         int usePre, const typename X::Args& pre, int grayMode)
{
    const int tid = threadIdx.y * kTileBX + threadIdx.x;
    for (int i = tid; i < TW * TH; i += kTileBX * kTileBY) {
        const int lx = i % TW, ly = i / TW;
        const F3 c = X::read(src, x0 + lx, y0 + ly, w, h, usePre, pre);
        const float gray = grayMode < 0 ? 0.0f : X::gray(c, grayMode);
        tile[ly][lx] = make_float4(c.r, c.g, c.b, gray);
    }
}

// ---- gaussian / averaging ----
//   窓（loadTile）と係数を共有メモリに置いてから畳み込む（R = 1..4 ごとにカーネルを分けて展開）。
//   以前は 1 画素ごとに (2R + 1)² 画素をメモリから読み直していて、9×9 では GL より遅かった（16K で 15 ms 対 9.5 ms → 今 3.3 ms）。
//   足す順番はシェーダと同じ（係数の上の行から、行の中は左から）: 窓の行 r を上から読み、その行を使う出力 o へ
//   j = r − o の行の係数で足す。o から見ると j の小さい順・i の小さい順になる
template <typename X, int R>
__device__ __forceinline__ void convolveBody(const Image& src, const Image& dst, int w, int h, const ConvArgs& a,
                                             int usePre, const typename X::Args& pre)
{
    constexpr int N  = 2 * R + 1;
    constexpr int TW = kTileBX + 2 * R;
    constexpr int TH = kTileBY * kTileRows + 2 * R;
    __shared__ float4 tile[TH][TW];   // R = 4 で 40×40×16 バイト = 25.6KB
    __shared__ float  k[N * N];

    const int tx = threadIdx.x, ty = threadIdx.y, tid = ty * kTileBX + tx;
    const int ox = blockIdx.x * kTileBX;                    // このブロックの出力の左上
    const int oy = blockIdx.y * kTileBY * kTileRows;
    for (int i = tid; i < N * N; i += kTileBX * kTileBY) k[i] = a.k[i];
    loadTile<X>(tile, src, ox - R, oy - R, w, h, usePre, pre, -1);
    __syncthreads();

    const int x  = ox + tx;
    const int y0 = oy + ty * kTileRows;                      // このスレッドの 1 行目
    const int t0 = ty * kTileRows;                           // その行の窓の上端（窓の行）
    F3 acc[kTileRows];
#pragma unroll
    for (int o = 0; o < kTileRows; ++o) acc[o] = {0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int r = 0; r < kTileRows + 2 * R; ++r) {
#pragma unroll
        for (int i = 0; i < N; ++i) {
            const float4 v = tile[t0 + r][tx + i];
#pragma unroll
            for (int o = 0; o < kTileRows; ++o) {
                const int j = r - o;                         // 出力 o から見た係数の行
                if (j >= 0 && j < N) {
                    const float kk = k[j * N + i];
                    acc[o].r += v.x * kk; acc[o].g += v.y * kk; acc[o].b += v.z * kk;
                }
            }
        }
    }
    if (x >= w) return;
#pragma unroll
    for (int o = 0; o < kTileRows; ++o) {
        const int y = y0 + o;
        if (y >= h) break;
        F3 out = acc[o];
        if (a.sharpen) {
            const float4 c = tile[t0 + o + R][tx + R];       // 元の画素（補正をまとめたときは補正後）
            out.r = X::limit(c.x + a.amount * (c.x - out.r), pre);
            out.g = X::limit(c.y + a.amount * (c.y - out.g), pre);
            out.b = X::limit(c.z + a.amount * (c.z - out.b), pre);
        }
        X::write(dst, x, y, out, pre);
    }
}

// ---- sobel（窓は周り 1 画素。輝度は窓に置くときに求めておく）----
template <typename X>
__device__ __forceinline__ void sobelBody(const Image& src, const Image& dst, int w, int h, const SobelArgs& a,
                                          int usePre, const typename X::Args& pre)
{
    constexpr int TW = kTileBX + 2, TH = kTileBY * kTileRows + 2;
    __shared__ float4 tile[TH][TW];
    const int ox = blockIdx.x * kTileBX, oy = blockIdx.y * kTileBY * kTileRows;
    loadTile<X>(tile, src, ox - 1, oy - 1, w, h, usePre, pre, a.mode == 0 ? 0 : 1);
    __syncthreads();

    const int x = ox + threadIdx.x;
    if (x >= w) return;
    const int t0 = threadIdx.y * kTileRows;
    const float kx[3][3] = { {-1, 0, 1}, {-2, 0, 2}, {-1, 0, 1} };
    const float ky[3][3] = { {-1, -2, -1}, {0, 0, 0}, {1, 2, 1} };
#pragma unroll
    for (int o = 0; o < kTileRows; ++o) {
        const int y = oy + t0 + o;
        if (y >= h) break;
        float gx = 0.0f, gy = 0.0f;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
#pragma unroll
            for (int i = 0; i < 3; ++i) {
                const float gray = tile[t0 + o + j][threadIdx.x + i].w;
                gx += kx[j][i] * gray;
                gy += ky[j][i] * gray;
            }
        }
        const float4 cv = tile[t0 + o + 1][threadIdx.x + 1];
        const F3 center{cv.x, cv.y, cv.z};
        const float mag = X::edge(gx, gy) * a.gain;
        F3 out;
        if (a.mode == 2) {
            // しきい値を超えた分に応じて色を濃くする（ちょうど超えたところは薄め）
            const float t = clamp01((mag - a.threshold) * 4.0f + 0.35f);
            out = center;
            if (mag > a.threshold) out = { mixf(center.r, a.color[0], t), mixf(center.g, a.color[1], t), mixf(center.b, a.color[2], t) };
            if (a.cover < 1.0f && mag > a.threshold) out = X::blend(center, out, a.cover, pre);
        } else {
            const float v = X::edgeValue(mag, pre);
            out = { v, v, v };
            if (a.cover < 1.0f) out = X::blend({ 0.0f, 0.0f, 0.0f }, { fminf(v, 1.0f), fminf(v, 1.0f), fminf(v, 1.0f) }, a.cover, pre);
        }
        X::write(dst, x, y, out, pre);
    }
}

// ---- 素通し ----
template <typename P>
__device__ __forceinline__ void copyBody(const Image& src, const Image& dst, int w, int h)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    storeRaw(dst, x, y, loadRaw<P>(src, x, y));
}

} // namespace
} // namespace procgpu

// ==============================================================
// カーネル（8bit 経路 = rgba8 / 10bit 経路 = rgba16）。起動口は CUDA_ImageProcess::proc_*（cuda_imageprocess.cpp）
//   ブロック: color / copy は 32×8 で 1 画素ずつ、convolve / sobel は kTileBX×kTileBY で kTileBX×（kTileBY×kTileRows）、
//   convolve は係数の大きさ（r1..r4 = 3×3..9×9）ごとに展開した別のカーネル
// ==============================================================
#define PROC_FILTER_KERNELS(SUF, P)                                                                                         \
extern "C" __global__ void proc_color_##SUF##_kernel(procgpu::Image src, procgpu::Image dst, int w, int h,                \
                                                     procgpu::ColorArgs a)                                                \
{ procgpu::colorBody<P>(src, dst, w, h, a); }                                                                             \
extern "C" __global__ void __launch_bounds__(procgpu::kTileBX * procgpu::kTileBY)                                         \
proc_convolve_r1_##SUF##_kernel(procgpu::Image src, procgpu::Image dst, int w, int h, procgpu::ConvArgs a, int usePre,    \
                                procgpu::ColorArgs pre)                                                                   \
{ procgpu::convolveBody<procgpu::SdrPx<P>, 1>(src, dst, w, h, a, usePre, pre); }                                                          \
extern "C" __global__ void __launch_bounds__(procgpu::kTileBX * procgpu::kTileBY)                                         \
proc_convolve_r2_##SUF##_kernel(procgpu::Image src, procgpu::Image dst, int w, int h, procgpu::ConvArgs a, int usePre,    \
                                procgpu::ColorArgs pre)                                                                   \
{ procgpu::convolveBody<procgpu::SdrPx<P>, 2>(src, dst, w, h, a, usePre, pre); }                                                          \
extern "C" __global__ void __launch_bounds__(procgpu::kTileBX * procgpu::kTileBY)                                         \
proc_convolve_r3_##SUF##_kernel(procgpu::Image src, procgpu::Image dst, int w, int h, procgpu::ConvArgs a, int usePre,    \
                                procgpu::ColorArgs pre)                                                                   \
{ procgpu::convolveBody<procgpu::SdrPx<P>, 3>(src, dst, w, h, a, usePre, pre); }                                                          \
extern "C" __global__ void __launch_bounds__(procgpu::kTileBX * procgpu::kTileBY)                                         \
proc_convolve_r4_##SUF##_kernel(procgpu::Image src, procgpu::Image dst, int w, int h, procgpu::ConvArgs a, int usePre,    \
                                procgpu::ColorArgs pre)                                                                   \
{ procgpu::convolveBody<procgpu::SdrPx<P>, 4>(src, dst, w, h, a, usePre, pre); }                                                          \
extern "C" __global__ void __launch_bounds__(procgpu::kTileBX * procgpu::kTileBY)                                         \
proc_sobel_##SUF##_kernel(procgpu::Image src, procgpu::Image dst, int w, int h, procgpu::SobelArgs a, int usePre,         \
                          procgpu::ColorArgs pre)                                                                         \
{ procgpu::sobelBody<procgpu::SdrPx<P>>(src, dst, w, h, a, usePre, pre); }                                                                \
extern "C" __global__ void proc_copy_##SUF##_kernel(procgpu::Image src, procgpu::Image dst, int w, int h)                 \
{ procgpu::copyBody<P>(src, dst, w, h); }

PROC_FILTER_KERNELS(rgba8, uchar4)
PROC_FILTER_KERNELS(rgba16, ushort4)

// ---- HDR 素材（RGBA16F）の畳み込み・ソーベル ----
#define PROC_FILTER_HDR_CONVOLVE(R)                                                                                         \
extern "C" __global__ void __launch_bounds__(procgpu::kTileBX * procgpu::kTileBY)                                         \
proc_convolve_r##R##_rgba16f_kernel(procgpu::Image src, procgpu::Image dst, int w, int h, procgpu::ConvArgs a,            \
                                    procgpu::HdrFilterArgs hdr)                                                           \
{ procgpu::convolveBody<procgpu::HdrPx, R>(src, dst, w, h, a, 1, hdr); }

PROC_FILTER_HDR_CONVOLVE(1)
PROC_FILTER_HDR_CONVOLVE(2)
PROC_FILTER_HDR_CONVOLVE(3)
PROC_FILTER_HDR_CONVOLVE(4)

extern "C" __global__ void __launch_bounds__(procgpu::kTileBX * procgpu::kTileBY)
proc_sobel_rgba16f_kernel(procgpu::Image src, procgpu::Image dst, int w, int h, procgpu::SobelArgs a, procgpu::HdrFilterArgs hdr)
{ procgpu::sobelBody<procgpu::HdrPx>(src, dst, w, h, a, 1, hdr); }
