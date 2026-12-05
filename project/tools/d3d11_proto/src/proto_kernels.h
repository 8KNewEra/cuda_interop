#pragma once
// 試作の CUDA カーネルの起動口（proto_kernels.cu）

#include <cuda_runtime.h>
#include <cstddef>

namespace proto {

enum class SrcFormat { RGBA8, RGBA16 };     // 元画像（線形バッファ）
enum class DispFormat { RGBA8, RGBA16F };   // 画面用テクスチャ（surface で書く）

// 元画像に試験用の動く模様を描く（frame で動く）。pitch はバイト
void drawPattern(void* src, size_t pitch, int w, int h, SrcFormat fmt, long long frame, cudaStream_t s);

// 元画像全体を面積平均で dw x dh へ縮小して dst（画面用テクスチャ）へ書く
//   dw x dh は呼ぶ側が縦横比を保って決める
void downscale(const void* src, size_t pitch, int sw, int sh, SrcFormat sfmt,
               cudaSurfaceObject_t dst, int dw, int dh, DispFormat dfmt, cudaStream_t s);

} // namespace proto
