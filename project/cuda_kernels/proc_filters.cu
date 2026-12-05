// ==============================================================
// 処理パスの CUDA カーネル（引数と約束は proc_filters.h。起動口は CUDA_ImageProcess の proc_*）
//   color   : colorcorrect.frag（明るさ → コントラスト → シャドウ / ハイライト → ガンマ →
//             色温度・ティント・ゲイン・オフセット → R/G/B ガンマ → 彩度 → トーンカーブ）
//   convolve: gaussian.frag / averaging.frag（係数の畳み込み。ガウシアンはシャープ化も）
//   sobel   : sobel.frag（エッジのみ / ピーキング）
//   copy    : 素通し（全部 OFF のとき。averaging.frag の u_filterEnabled = 0 と同じ）
//   diff    : 2 枚の差の集計（GL 版と CUDA 版の比べ。CUDA_VIEWER_PROC=compare）
//   中身は画素の型（uchar4 = RGBA8 / ushort4 = RGBA16）のテンプレート（*Body）にして、ファイルの最後で
//   8bit 経路・10bit 経路ごとに extern "C" のカーネルを並べる（他の .cu と同じく名前をそのまま公開）
//   計算の順番・式はシェーダと同じにしてある（足す順番も同じ。差は pow などの精度の違いだけになる）
//   速さのために:
//   ・畳み込み・ソーベルは、ブロックが使う範囲（周り R 画素込み）を 1 回だけ読んで共有メモリへ置いてから計算する
//   ・補正（color）が次のパスの前にあるときは、次のパスが読むときに補正をかける（補正だけのパスを作らない）。
//     補正の結果はパスの間と同じ形式（RGBA8 / RGBA16）へ丸めてから使うので、GL 版（パスごとに FBO へ書く）と同じ値になる
// ==============================================================
#include "proc_filters.h"

namespace procgpu {
namespace {

template <typename P> struct Px;
template <> struct Px<uchar4>  { static constexpr float kMax = 255.0f; };
template <> struct Px<ushort4> { static constexpr float kMax = 65535.0f; };

struct F3 { float r, g, b; };

__device__ __forceinline__ float clamp01(float v) { return fminf(fmaxf(v, 0.0f), 1.0f); }
__device__ __forceinline__ int   clampi(int v, int lo, int hi) { return min(max(v, lo), hi); }

// ---- 読み書き（flipY は行を数える向き）----
__device__ __forceinline__ uchar4 ldg(const uchar4* p)   { return __ldg(p); }
__device__ __forceinline__ ushort4 ldg(const ushort4* p) { return __ldg(p); }

template <typename P>
__device__ __forceinline__ P loadRaw(const Image& im, int x, int y, int h)
{
    const int yy = im.flipY ? (h - 1 - y) : y;
    if (im.ptr) return ldg(reinterpret_cast<const P*>(static_cast<const char*>(im.ptr) + size_t(yy) * im.pitch) + x);
    P v;
    surf2Dread(&v, im.surf, x * int(sizeof(P)), yy);
    return v;
}

template <typename P>
__device__ __forceinline__ void storeRaw(const Image& im, int x, int y, int h, P v)
{
    const int yy = im.flipY ? (h - 1 - y) : y;
    if (im.ptr) reinterpret_cast<P*>(static_cast<char*>(im.ptr) + size_t(yy) * im.pitch)[x] = v;
    else        surf2Dwrite(v, im.surf, x * int(sizeof(P)), yy);
}

template <typename P>
__device__ __forceinline__ F3 toF(P v)
{
    const float k = 1.0f / Px<P>::kMax;
    return { v.x * k, v.y * k, v.z * k };
}

// GL の float → 正規化整数と同じ（0..1 に収めて最も近い段へ）
__device__ __forceinline__ uchar4 fromF(F3 c, uchar4*)
{
    return make_uchar4((unsigned char)__float2uint_rn(clamp01(c.r) * 255.0f), (unsigned char)__float2uint_rn(clamp01(c.g) * 255.0f),
                       (unsigned char)__float2uint_rn(clamp01(c.b) * 255.0f), 255);
}
__device__ __forceinline__ ushort4 fromF(F3 c, ushort4*)
{
    return make_ushort4((unsigned short)__float2uint_rn(clamp01(c.r) * 65535.0f), (unsigned short)__float2uint_rn(clamp01(c.g) * 65535.0f),
                        (unsigned short)__float2uint_rn(clamp01(c.b) * 65535.0f), 65535);
}

// 端の画素を伸ばして読む（GL の CLAMP_TO_EDGE）
template <typename P>
__device__ __forceinline__ F3 loadClamped(const Image& im, int x, int y, int w, int h)
{
    return toF(loadRaw<P>(im, clampi(x, 0, w - 1), clampi(y, 0, h - 1), h));
}

// GLSL の smoothstep / mix
__device__ __forceinline__ float smoothstepf(float e0, float e1, float x)
{
    const float t = clamp01((x - e0) / (e1 - e0));
    return t * t * (3.0f - 2.0f * t);
}
__device__ __forceinline__ float mixf(float a, float b, float t) { return a * (1.0f - t) + b * t; }
__device__ __forceinline__ float lumaf(F3 c) { return 0.2126f * c.r + 0.7152f * c.g + 0.0722f * c.b; }   // Rec.709

// トーンカーブ: 1D テクスチャの線形補間（テクセルの中心 (c × 255 + 0.5) / 256 で読む）と同じ = 表の c × 255 の位置を補間
__device__ __forceinline__ float curveAt(const float* t, float c, int ch)
{
    const float f  = clamp01(c) * 255.0f;
    const int   lo = min(int(f), 255), hi = min(lo + 1, 255);
    const float a  = t[lo * 3 + ch], b = t[hi * 3 + ch];
    return a + (b - a) * (f - float(lo));
}

// パスの間の形式（RGBA8 / RGBA16）へ丸めた値（GL の FBO に書いて読み直したのと同じ）
template <typename P>
__device__ __forceinline__ F3 quantize(F3 c) { return toF(fromF(c, (P*)nullptr)); }

// ---- colorcorrect（1 画素）----
__device__ __forceinline__ F3 applyColor(F3 c, const ColorArgs& a)
{
    if (a.toneOn) {
        c.r += a.brightness; c.g += a.brightness; c.b += a.brightness;
        c.r = clamp01((c.r - 0.5f) * a.contrast + 0.5f);
        c.g = clamp01((c.g - 0.5f) * a.contrast + 0.5f);
        c.b = clamp01((c.b - 0.5f) * a.contrast + 0.5f);
        // シャドウ / ハイライト: 輝度で暗部・明部を分け、その部分だけ明るさを足し引きする
        const float lum = lumaf(c);
        const float ws  = 1.0f - smoothstepf(0.0f, 0.5f, lum);
        const float wh  = smoothstepf(0.5f, 1.0f, lum);
        const float d   = (a.shadows * ws + a.highlights * wh) * 0.35f;
        c.r = clamp01(c.r + d); c.g = clamp01(c.g + d); c.b = clamp01(c.b + d);
        const float e = 1.0f / fmaxf(a.gamma, 0.01f);
        c.r = __powf(c.r, e); c.g = __powf(c.g, e); c.b = __powf(c.b, e);
    }
    if (a.rgbOn) {
        c.r = clamp01(c.r * a.wb[0] * a.gain[0] + a.offset[0]);
        c.g = clamp01(c.g * a.wb[1] * a.gain[1] + a.offset[1]);
        c.b = clamp01(c.b * a.wb[2] * a.gain[2] + a.offset[2]);
        c.r = __powf(c.r, 1.0f / fmaxf(a.rgbGamma[0], 0.01f));
        c.g = __powf(c.g, 1.0f / fmaxf(a.rgbGamma[1], 0.01f));
        c.b = __powf(c.b, 1.0f / fmaxf(a.rgbGamma[2], 0.01f));
        const float lum = lumaf(c);
        c.r = mixf(lum, c.r, a.saturation); c.g = mixf(lum, c.g, a.saturation); c.b = mixf(lum, c.b, a.saturation);
    }
    if (a.curveOn && a.curve) {
        c.r = curveAt(a.curve, c.r, 0);
        c.g = curveAt(a.curve, c.g, 1);
        c.b = curveAt(a.curve, c.b, 2);
    }
    return c;
}

// 補正だけのパス
template <typename P>
__device__ __forceinline__ void colorBody(const Image& src, const Image& dst, int w, int h, const ColorArgs& a)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    storeRaw(dst, x, y, h, fromF(applyColor(toF(loadRaw<P>(src, x, y, h)), a), (P*)nullptr));
}

// ---- 共有メモリの窓（畳み込み・ソーベル共用）----
//   ブロック kTileBX×kTileBY スレッドで 32×32 画素を受け持つ（1 スレッドが縦に続く kTileRows 画素）。窓は周り R 画素を
//   足した (32 + 2R)×(32 + 2R)。読むときに補正（pre）をかけて丸める。w には輝度（ソーベル用。grayMode < 0 なら 0）

template <typename P, int TW, int TH>
__device__ __forceinline__ void loadTile(float4 (&tile)[TH][TW], const Image& src, int x0, int y0, int w, int h,
                                         int usePre, const ColorArgs& pre, int grayMode)
{
    const int tid = threadIdx.y * kTileBX + threadIdx.x;
    for (int i = tid; i < TW * TH; i += kTileBX * kTileBY) {
        const int lx = i % TW, ly = i / TW;
        F3 c = loadClamped<P>(src, x0 + lx, y0 + ly, w, h);
        if (usePre) c = quantize<P>(applyColor(c, pre));
        const float gray = grayMode < 0 ? 0.0f : grayMode == 0 ? c.r : (0.299f * c.r + 0.587f * c.g + 0.114f * c.b);
        tile[ly][lx] = make_float4(c.r, c.g, c.b, gray);
    }
}

// ---- gaussian / averaging ----
//   窓（loadTile）と係数を共有メモリに置いてから畳み込む（R = 1..4 ごとにカーネルを分けて展開）。
//   以前は 1 画素ごとに (2R + 1)² 画素をメモリから読み直していて、9×9 では GL より遅かった（16K で 15 ms 対 9.5 ms → 今 3.3 ms）。
//   足す順番はシェーダと同じ（係数の上の行から、行の中は左から）: 窓の行 r を上から読み、その行を使う出力 o へ
//   j = r − o の行の係数で足す。o から見ると j の小さい順・i の小さい順になる
template <typename P, int R>
__device__ __forceinline__ void convolveBody(const Image& src, const Image& dst, int w, int h, const ConvArgs& a,
                                             int usePre, const ColorArgs& pre)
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
    loadTile<P>(tile, src, ox - R, oy - R, w, h, usePre, pre, -1);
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
            out.r = clamp01(c.x + a.amount * (c.x - out.r));
            out.g = clamp01(c.y + a.amount * (c.y - out.g));
            out.b = clamp01(c.z + a.amount * (c.z - out.b));
        }
        storeRaw(dst, x, y, h, fromF(out, (P*)nullptr));
    }
}

// ---- sobel（窓は周り 1 画素。輝度は窓に置くときに求めておく）----
template <typename P>
__device__ __forceinline__ void sobelBody(const Image& src, const Image& dst, int w, int h, const SobelArgs& a,
                                          int usePre, const ColorArgs& pre)
{
    constexpr int TW = kTileBX + 2, TH = kTileBY * kTileRows + 2;
    __shared__ float4 tile[TH][TW];
    const int ox = blockIdx.x * kTileBX, oy = blockIdx.y * kTileBY * kTileRows;
    loadTile<P>(tile, src, ox - 1, oy - 1, w, h, usePre, pre, a.mode == 0 ? 0 : 1);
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
        const float mag = sqrtf(gx * gx + gy * gy);
        F3 out{mag, mag, mag};
        if (a.mode == 2) {
            // しきい値を超えた分に応じて色を濃くする（ちょうど超えたところは薄め）
            const float t = clamp01((mag - a.threshold) * 4.0f + 0.35f);
            out = center;
            if (mag > a.threshold) out = { mixf(center.r, a.color[0], t), mixf(center.g, a.color[1], t), mixf(center.b, a.color[2], t) };
        }
        storeRaw(dst, x, y, h, fromF(out, (P*)nullptr));
    }
}

// ---- 素通し ----
template <typename P>
__device__ __forceinline__ void copyBody(const Image& src, const Image& dst, int w, int h)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    storeRaw(dst, x, y, h, loadRaw<P>(src, x, y, h));
}

// ---- 差の集計: スレッドごとに数え、ブロックで足してから全体へ（atomic を減らす）----
__device__ __forceinline__ unsigned int ch(const uchar4& v, int c)  { return c == 0 ? v.x : c == 1 ? v.y : c == 2 ? v.z : v.w; }
__device__ __forceinline__ unsigned int ch(const ushort4& v, int c) { return c == 0 ? v.x : c == 1 ? v.y : c == 2 ? v.z : v.w; }

template <typename P>
__device__ __forceinline__ void diffBody(const Image& a, const Image& b, int w, int h, DiffStats* out)
{
    __shared__ unsigned int       sMax[4];
    __shared__ unsigned long long sCnt[12];
    __shared__ unsigned long long sWorst;
    const int tid = threadIdx.x;
    if (tid < 4) sMax[tid] = 0;
    if (tid < 12) sCnt[tid] = 0;
    if (tid == 0) sWorst = 0;
    __syncthreads();

    unsigned int mx[4] = {0, 0, 0, 0};
    unsigned int c1[4] = {0, 0, 0, 0}, c2[4] = {0, 0, 0, 0}, c3[4] = {0, 0, 0, 0};
    unsigned long long worst = 0;
    const size_t total  = size_t(w) * size_t(h);
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + tid; i < total; i += stride) {
        const int x = int(i % size_t(w)), y = int(i / size_t(w));
        const P pa = loadRaw<P>(a, x, y, h), pb = loadRaw<P>(b, x, y, h);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const unsigned int va = ch(pa, c), vb = ch(pb, c);
            const unsigned int d = va > vb ? va - vb : vb - va;
            mx[c] = max(mx[c], d);
            c1[c] += d >= 1; c2[c] += d >= 2; c3[c] += d >= 3;
            const unsigned long long key = (static_cast<unsigned long long>(d) << 40) | (static_cast<unsigned long long>(c) << 32)
                                         | (static_cast<unsigned long long>(y & 0xffff) << 16) | static_cast<unsigned long long>(x & 0xffff);
            if (d > 0 && key > worst) worst = key;
        }
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        atomicMax(&sMax[c], mx[c]);
        if (c1[c]) atomicAdd(&sCnt[c * 3 + 0], static_cast<unsigned long long>(c1[c]));
        if (c2[c]) atomicAdd(&sCnt[c * 3 + 1], static_cast<unsigned long long>(c2[c]));
        if (c3[c]) atomicAdd(&sCnt[c * 3 + 2], static_cast<unsigned long long>(c3[c]));
    }
    if (worst) atomicMax(&sWorst, worst);
    __syncthreads();
    if (tid < 4) atomicMax(&out->maxDiff[tid], sMax[tid]);
    if (tid < 12 && sCnt[tid]) atomicAdd(&out->atLeast[tid / 3][tid % 3], sCnt[tid]);
    if (tid == 0 && sWorst) atomicMax(&out->worst, sWorst);
}

} // namespace
} // namespace procgpu

// ==============================================================
// カーネル（8bit 経路 = rgba8 / 10bit 経路 = rgba16）。起動口は CUDA_ImageProcess::proc_*（cuda_imageprocess.cpp）
//   ブロック: color / copy は 32×8 で 1 画素ずつ、convolve / sobel は kTileBX×kTileBY で kTileBX×（kTileBY×kTileRows）、
//   diff は 256 スレッドの grid-stride。convolve は係数の大きさ（r1..r4 = 3×3..9×9）ごとに展開した別のカーネル
// ==============================================================
#define PROC_FILTER_KERNELS(SUF, P)                                                                                         \
extern "C" __global__ void proc_color_##SUF##_kernel(procgpu::Image src, procgpu::Image dst, int w, int h,                \
                                                     procgpu::ColorArgs a)                                                \
{ procgpu::colorBody<P>(src, dst, w, h, a); }                                                                             \
extern "C" __global__ void __launch_bounds__(procgpu::kTileBX * procgpu::kTileBY)                                         \
proc_convolve_r1_##SUF##_kernel(procgpu::Image src, procgpu::Image dst, int w, int h, procgpu::ConvArgs a, int usePre,    \
                                procgpu::ColorArgs pre)                                                                   \
{ procgpu::convolveBody<P, 1>(src, dst, w, h, a, usePre, pre); }                                                          \
extern "C" __global__ void __launch_bounds__(procgpu::kTileBX * procgpu::kTileBY)                                         \
proc_convolve_r2_##SUF##_kernel(procgpu::Image src, procgpu::Image dst, int w, int h, procgpu::ConvArgs a, int usePre,    \
                                procgpu::ColorArgs pre)                                                                   \
{ procgpu::convolveBody<P, 2>(src, dst, w, h, a, usePre, pre); }                                                          \
extern "C" __global__ void __launch_bounds__(procgpu::kTileBX * procgpu::kTileBY)                                         \
proc_convolve_r3_##SUF##_kernel(procgpu::Image src, procgpu::Image dst, int w, int h, procgpu::ConvArgs a, int usePre,    \
                                procgpu::ColorArgs pre)                                                                   \
{ procgpu::convolveBody<P, 3>(src, dst, w, h, a, usePre, pre); }                                                          \
extern "C" __global__ void __launch_bounds__(procgpu::kTileBX * procgpu::kTileBY)                                         \
proc_convolve_r4_##SUF##_kernel(procgpu::Image src, procgpu::Image dst, int w, int h, procgpu::ConvArgs a, int usePre,    \
                                procgpu::ColorArgs pre)                                                                   \
{ procgpu::convolveBody<P, 4>(src, dst, w, h, a, usePre, pre); }                                                          \
extern "C" __global__ void __launch_bounds__(procgpu::kTileBX * procgpu::kTileBY)                                         \
proc_sobel_##SUF##_kernel(procgpu::Image src, procgpu::Image dst, int w, int h, procgpu::SobelArgs a, int usePre,         \
                          procgpu::ColorArgs pre)                                                                         \
{ procgpu::sobelBody<P>(src, dst, w, h, a, usePre, pre); }                                                                \
extern "C" __global__ void proc_copy_##SUF##_kernel(procgpu::Image src, procgpu::Image dst, int w, int h)                 \
{ procgpu::copyBody<P>(src, dst, w, h); }                                                                                 \
extern "C" __global__ void proc_diff_##SUF##_kernel(procgpu::Image a, procgpu::Image b, int w, int h,                     \
                                                    procgpu::DiffStats* out)                                              \
{ procgpu::diffBody<P>(a, b, w, h, out); }

PROC_FILTER_KERNELS(rgba8, uchar4)
PROC_FILTER_KERNELS(rgba16, ushort4)
