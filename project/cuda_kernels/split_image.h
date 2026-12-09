// ==============================================================
// 全解像度の画像を面に分けて持つ（1 辺が kSplitMaxEdge を超えたら 2 つに分ける。32K = 30720x17280 なら 2×2）
//   D3D11 のテクスチャは 1 辺 16384 まで（D3D11_REQ_TEXTURE2D_U_OR_V_DIMENSION）。速い置き場（D3D11Planes）に
//   32K を置くために、置き場の種類によらず大きさだけで分け方を決める（cudaMallocArray の置き場も同じ分け方）
//
//   SplitGrid : 分け方。左・上の面が pw × ph（偶数。2×2 の色差が面をまたがない）、右・下の面が残り
//   SplitSurf : 書く・読む（surface。x, y は画像全体の画素。面と面の中の位置はここで引く）
//   SplitTex  : 読む（texture object）
//     splitFetch<T>  : 点で読む。画像の外は端の画素（CLAMP_TO_EDGE と同じ）
//     splitLinear    : 線形補間（0..1 の float。座標は画素の中心が i + 0.5）。2×2 の 4 点が 1 枚の面に収まれば
//                      その面の線形補間 1 回、継ぎ目をまたぐときだけ 4 点を点で読んで自分で補間する
//                      （ハードの補間は重みが 8bit なので、継ぎ目の 1 画素の幅だけ値がわずかに違う）
//   分けないとき（1×1）は今までと同じ 1 回の読み書き（面を引く分岐だけ増える）
//   面の並びは左上から行ごと（0 = 左上、1 = 右上、2 = 左下、3 = 右下。1×2 なら 0 = 上、1 = 下）
//   Widgets 版（GLWidget）は分けない: 1 つの object から作れる（暗黙の変換）
// ==============================================================
#ifndef SPLIT_IMAGE_H
#define SPLIT_IMAGE_H

#include <cuda_runtime.h>
#ifdef __CUDACC__
#include <surface_indirect_functions.h>
#include <texture_indirect_functions.h>
#endif

constexpr int kSplitMaxEdge = 16384;   // 1 枚の面の 1 辺の上限（D3D11 のテクスチャ）
constexpr int kSplitMaxPlanes = 4;     // 2×2 まで（タイル 4×4 × 8192 = 32768 で 1 辺が 2 つに収まる）

struct SplitGrid
{
    int cols = 1, rows = 1;   // 1 か 2
    int pw = 0, ph = 0;       // 左・上の面の幅・高さ（1×1 なら画像全体）
    int w = 0, h = 0;         // 画像全体

    __host__ __device__ bool split() const { return cols > 1 || rows > 1; }
    __host__ __device__ int  count() const { return cols * rows; }
    __host__ __device__ int  planeOf(int x, int y) const { return (x >= pw ? 1 : 0) * (cols - 1) + (y >= ph ? cols : 0) * (rows - 1); }
    __host__ __device__ int  localX(int x) const { return (cols > 1 && x >= pw) ? x - pw : x; }
    __host__ __device__ int  localY(int y) const { return (rows > 1 && y >= ph) ? y - ph : y; }
    // 面 i の左上（画像の画素）と大きさ
    __host__ __device__ int  originX(int i) const { return (i % cols) * pw; }
    __host__ __device__ int  originY(int i) const { return (i / cols) * ph; }
    __host__ __device__ int  planeW(int i)  const { return (i % cols == 0) ? pw : w - pw; }
    __host__ __device__ int  planeH(int i)  const { return (i / cols == 0) ? ph : h - ph; }
};

// w × h の分け方。1 辺が kSplitMaxEdge 以下なら分けない。2 つに分けるときは半分を偶数に切り上げた幅を左・上へ
inline SplitGrid splitGrid(int w, int h)
{
    SplitGrid g;
    g.w = w; g.h = h;
    auto half = [](int v) { return ((v + 1) / 2 + 1) & ~1; };
    g.cols = w > kSplitMaxEdge ? 2 : 1;
    g.rows = h > kSplitMaxEdge ? 2 : 1;
    g.pw = g.cols > 1 ? half(w) : w;
    g.ph = g.rows > 1 ? half(h) : h;
    return g;
}
// 2×2 で収まる大きさか（どの面も 1 辺 kSplitMaxEdge 以下）
inline bool splitFits(int w, int h)
{
    const SplitGrid g = splitGrid(w, h);
    return g.pw <= kSplitMaxEdge && g.ph <= kSplitMaxEdge && w - g.pw <= kSplitMaxEdge && h - g.ph <= kSplitMaxEdge;
}

struct SplitSurf
{
    cudaSurfaceObject_t s[kSplitMaxPlanes] = {};
    SplitGrid g;

    SplitSurf() = default;
    // 分けない 1 枚（Widgets 版・線形バッファの代わりでない surface）。大きさは使わない
    SplitSurf(cudaSurfaceObject_t one) { s[0] = one; g.pw = g.ph = 0x7fffffff; g.w = g.h = 0x7fffffff; }

    __host__ __device__ bool valid() const { return s[0] != 0; }

#ifdef __CUDACC__
    template <typename T>
    __device__ __forceinline__ void write(T v, int x, int y) const
    {
        surf2Dwrite(v, s[g.planeOf(x, y)], g.localX(x) * int(sizeof(T)), g.localY(y));
    }
    template <typename T>
    __device__ __forceinline__ T read(int x, int y) const
    {
        T v;
        surf2Dread(&v, s[g.planeOf(x, y)], g.localX(x) * int(sizeof(T)), g.localY(y));
        return v;
    }
#endif
};

struct SplitTex
{
    cudaTextureObject_t t[kSplitMaxPlanes] = {};
    SplitGrid g;

    SplitTex() = default;
    // 分けない 1 枚（Widgets 版の GL のテクスチャなど）。端は texture object の CLAMP にまかせる
    SplitTex(cudaTextureObject_t one) { t[0] = one; g.pw = g.ph = 0x7fffffff; g.w = g.h = 0x7fffffff; }

    __host__ __device__ bool valid() const { return t[0] != 0; }
};

#ifdef __CUDACC__
// 点で読む（画像の外は端の画素）。T は texture の要素の型（uchar4 / ushort4、線形補間の object なら float4）
template <typename T>
__device__ __forceinline__ T splitFetch(const SplitTex& tx, int x, int y)
{
    if (!tx.g.split()) return tex2D<T>(tx.t[0], float(x) + 0.5f, float(y) + 0.5f);
    x = min(max(x, 0), tx.g.w - 1);
    y = min(max(y, 0), tx.g.h - 1);
    return tex2D<T>(tx.t[tx.g.planeOf(x, y)], float(tx.g.localX(x)) + 0.5f, float(tx.g.localY(y)) + 0.5f);
}

__device__ __forceinline__ float4 splitLerp4(float4 a, float4 b, float t)
{
    return make_float4(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t, a.w + (b.w - a.w) * t);
}

// 線形補間（tx は線形補間・0..1 の float の object。x, y は画素の中心が i + 0.5 の座標）
__device__ __forceinline__ float4 splitLinear(const SplitTex& tx, float x, float y)
{
    if (!tx.g.split()) return tex2D<float4>(tx.t[0], x, y);
    const SplitGrid& g = tx.g;
    // 補間に使う 4 点の左上（画像の外は端で止まる）
    const float fx = x - 0.5f, fy = y - 0.5f;
    const int ix = int(floorf(fx)), iy = int(floorf(fy));
    const bool crossX = g.cols > 1 && ix == g.pw - 1;   // 4 点が左右の面にまたがる
    const bool crossY = g.rows > 1 && iy == g.ph - 1;
    if (!crossX && !crossY) {
        // 1 枚の面に収まる: 面の中の座標で 1 回（面の外側の端は object の CLAMP が伸ばす）
        const int px = min(max(ix, 0), g.w - 1), py = min(max(iy, 0), g.h - 1);
        const int p = g.planeOf(px, py);
        return tex2D<float4>(tx.t[p], x - float(g.originX(p)), y - float(g.originY(p)));
    }
    // 継ぎ目: 4 点を点で読んで補間する（画素の中心で読むと線形補間の object でもその画素の値）
    const float ax = fx - float(ix), ay = fy - float(iy);
    const float4 c00 = splitFetch<float4>(tx, ix,     iy),     c10 = splitFetch<float4>(tx, ix + 1, iy);
    const float4 c01 = splitFetch<float4>(tx, ix,     iy + 1), c11 = splitFetch<float4>(tx, ix + 1, iy + 1);
    return splitLerp4(splitLerp4(c00, c10, ax), splitLerp4(c01, c11, ax), ay);
}
#endif

#endif // SPLIT_IMAGE_H
