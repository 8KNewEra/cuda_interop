// ==============================================================
// 10bit 経路: デコード結果 → RGBA16（全解像度の画像へ surface 経由で直接書く）
//
//   10bit 以上の素材と、8bit の HDR 素材（PQ / HLG。後半の *_nv12_to_rgba16f_*）で使う（8bit の SDR 素材は decode_8bit.cu の RGBA8 経路）。
//   切り替えは VideoEngine::upload が素材ごとに自動で行う。
//
//   前半: NVDEC の P010（10bit を 16bit の上位に詰めた NV12 形式）。タイル分割（1〜16 本。tile_layout.h）は
//         1 本のカーネルで扱う（タイルは左上から行ごとの順。列数 cols で位置を決める）。
//         本線は行ごとのカーネル（decode_rows_p010_to_rgba16_kernel、decode_rows.cuh。圧縮転送の詰めたタイルも読む）、
//         画素ごとの p010_tiles_to_rgba16_surf_kernel は先頭・pitch が 16 の倍数でないときの予備
//   CPU デコードのプレーンは decode_cpu.cu（画素形式によらない 1 本。YUV は同じ式）
//
//   色の行列とレンジは引数の YuvCoef（yuv_matrix.h。10bit で作ったもの。素材ごとに決める。docs/DECODE_CORE.md 5.4）。
//   起動口は CUDA_ImageProcess（src/imageprocess/cuda_imageprocess.cpp）
//
//   HDR 素材（PQ / HLG）は RGBA16F（BT.2020 のリニア。hdr_color.h）へ書く別のカーネル（*_rgba16f_*。docs/PLAN_HDR.md）、Log 素材は *_log_kernel（同 8）
//
//   書き込みは SplitSurf::write（画素の座標で渡す。1 辺 16384 を超える画像は面に分かれる: split_image.h）。
// ==============================================================
#include <cuda_runtime.h>
#include <surface_indirect_functions.h>
#include <stdint.h>
#include "tiles_10bit.h"   // P010Tiles
#include "decode_rows.cuh"
#include "split_image.h"
#include "yuv_matrix.h"
#include "hdr_grade.h"
#include "dovi_color.h"
#include "proc_color.cuh"
#include "write_area.h"
#include "log_color.h"
#include "hdr_peak.h"        // HdrPeakMap（場面ごとの明るさの、測る点の値）
#include "half4.cuh"

// 0..1 → RGBA16 の 1 チャンネル（四捨五入）
__device__ __forceinline__ unsigned short to_u16(float v)
{
    v = fminf(fmaxf(v, 0.0f), 1.0f);
    return (unsigned short)(v * 65535.0f + 0.5f);
}

__device__ __forceinline__ ushort4 rgba16_px(float R, float G, float B) { return make_ushort4(to_u16(R), to_u16(G), to_u16(B), 65535); }
__device__ __forceinline__ void write_rgba16(const SplitSurf& out, int x, int y, float R, float G, float B) { out.write(rgba16_px(R, G, B), x, y); }

// HDR: BT.2020 のリニア → RGBA16F。測る点なら map にも
__device__ __forceinline__ void write_linear16f(const SplitSurf& out, int x, int y, HdrRgb c, const HdrPeakMap& map)
{
    if (map.wants(x, y)) map.put(x, y, c);
    out.write(half4(c.r, c.g, c.b), x, y);
}
// 信号（R'G'B'）→ BT.2020 のリニアにして RGBA16F へ
__device__ __forceinline__ void write_rgba16f(const SplitSurf& out, int x, int y, float R, float G, float B, HdrSource src, const HdrPeakMap& map)
{
    write_linear16f(out, x, y, hdrToLinear(R, G, B, src), map);
}

// Y / U / V → RGB（0..1）。c は値のビット数で作った係数（HDR の NV12 だけ 8bit、ほかは 10bit）。BT.709 limited は以前の式・値そのまま
__device__ __forceinline__ void yuv10_to_rgb(int Y10, int U10, int V10, const YuvCoef& c, float& R, float& G, float& B)
{
    float Yf = (Y10 - c.yOff) / c.yDiv;
    float Uf = (U10 - c.cOff) / c.cDiv;
    float Vf = (V10 - c.cOff) / c.cDiv;
    R = Yf + c.rv * Vf;
    G = Yf - c.gu * Uf - c.gv * Vf;
    B = Yf + c.bu * Uf;
}

// ##############################################################
// NVDEC の P010（画素ごと。先頭・pitch が 16 の倍数でないときの予備。8bit の nv12_tiles_to_rgba8_surf_kernel と対）
// ##############################################################
extern "C"
__global__ void p010_tiles_to_rgba16_surf_kernel(
    SplitSurf out,
    P010Tiles t,
    int outW, int outH,
    YuvCoef c)
{
    int ox = blockIdx.x * blockDim.x + threadIdx.x;
    int oy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ox >= outW || oy >= outH) return;

    const int tx = ox / t.srcW;
    const int ty = oy / t.srcH;
    const int q  = ty * t.cols + tx;
    if (tx >= t.cols || q >= t.count) return;

    const int sx = ox - tx * t.srcW;
    const int sy = oy - ty * t.srcH;

    const uint16_t* y_row  = reinterpret_cast<const uint16_t*>(t.y[q]  + sy * t.yp[q]);
    const uint16_t* uv_row = reinterpret_cast<const uint16_t*>(t.uv[q] + (sy >> 1) * t.uvp[q]);
    const int uv_x = sx & ~1;

    float R, G, B;
    yuv10_to_rgb(y_row[sx] >> 6, uv_row[uv_x] >> 6, uv_row[uv_x + 1] >> 6, c, R, G, B);
    write_rgba16(out, ox, oy, R, G, B);
}

// ##############################################################
// NVDEC の P010 タイル → RGBA16（10bit の NVDEC 経路の本線。タイルの本数によらない）
//   行ごとの共通部（decode_rows.cuh）で読み、圧縮転送の詰めたタイルは差分を戻しながら変換する
// ##############################################################
namespace {
struct WriteRgba16 {
    SplitSurf out;
    YuvCoef   c;
    __device__ void operator()(int Y, int U, int V, int x, int y) const
    {
        float R, G, B;
        yuv10_to_rgb(Y, U, V, c, R, G, B);
        write_rgba16(out, x, y, R, G, B);
    }
};
}

extern "C"
__global__ void decode_rows_p010_to_rgba16_kernel(
    SplitSurf out,
    P010Tiles t,
    int outW, int outH,
    YuvCoef c)
{
    decode_rows::convert<unsigned short, 10, 6>(t, outW, outH, WriteRgba16{ out, c });
}

// 変換しながら補正をかけて out（処理後）へ。8bit の decode_rows_nv12_to_rgba8_color_kernel と対
namespace {
struct WriteRgba16Color {
    SplitSurf in, out;
    WriteArea area;
    YuvCoef   c;
    procgpu::ColorArgs color;
    __device__ void operator()(int Y, int U, int V, int x, int y) const
    {
        float R, G, B;
        yuv10_to_rgb(Y, U, V, c, R, G, B);
        const ushort4 px = rgba16_px(R, G, B);
        if (writesInput(area, x, y))  in.write(px, x, y);
        if (writesOutput(area, x, y)) out.write(procgpu::correctPx(px, color), x, y);
    }
};
}

extern "C"
__global__ void decode_rows_p010_to_rgba16_color_kernel(SplitSurf in, SplitSurf out, WriteArea area, P010Tiles t, int outW, int outH,
                                                        YuvCoef c, procgpu::ColorArgs color)
{
    decode_rows::convert<unsigned short, 10, 6>(t, outW, outH, WriteRgba16Color{ in, out, area, c, color });
}

// ##############################################################
// HDR 素材（PQ / HLG）: NVDEC の P010 タイル → RGBA16F。上の 2 本と読み方は同じで、書く値だけ違う
// ##############################################################
namespace {
struct WriteRgba16f {
    SplitSurf out;
    YuvCoef   c;
    HdrSource src;
    HdrPeakMap map;
    __device__ void operator()(int Y, int U, int V, int x, int y) const
    {
        float R, G, B;
        yuv10_to_rgb(Y, U, V, c, R, G, B);
        write_rgba16f(out, x, y, R, G, B, src, map);
    }
};
}

extern "C"
__global__ void decode_rows_p010_to_rgba16f_kernel(SplitSurf out, P010Tiles t, int outW, int outH, YuvCoef c, HdrSource src, HdrPeakMap map)
{
    decode_rows::convert<unsigned short, 10, 6>(t, outW, outH, WriteRgba16f{ out, c, src, map });
}

// 8bit の HDR 素材（NV12）。c は 8bit で作ったもの。RGBA8 を通さず直接リニアにする（途中で丸めない）
extern "C"
__global__ void decode_rows_nv12_to_rgba16f_kernel(SplitSurf out, P010Tiles t, int outW, int outH, YuvCoef c, HdrSource src, HdrPeakMap map)
{
    decode_rows::convert<uint8_t, 8, 0>(t, outW, outH, WriteRgba16f{ out, c, src, map });
}

// Dolby Vision プロファイル 5（専用の色形式。dovi_color.h）。読み方は同じで、色の計算だけ違う
namespace {
struct WriteDovi {
    SplitSurf  out;
    const DoviParams& p;
    HdrPeakMap map;
    __device__ void operator()(int Y, int U, int V, int x, int y) const { write_linear16f(out, x, y, doviToLinear(Y, U, V, p), map); }
};
}

//   補正の表（2.6KB）は __grid_constant__ で引数のまま読む。付けないと、番号で引くために全スレッドが自分の作業領域へ写す
extern "C"
__global__ void decode_rows_p010_dovi_to_rgba16f_kernel(SplitSurf out, P010Tiles t, int outW, int outH, const __grid_constant__ DoviParams p, HdrPeakMap map)
{
    decode_rows::convert<unsigned short, 10, 6>(t, outW, outH, WriteDovi{ out, p, map });
}

// Log 素材（log_color.h）。LUT の結果が SDR なら RGBA16、ほかは RGBA16F へ（どちらも 1 画素 8 バイト）
namespace {
struct WriteLog {
    SplitSurf  out;
    YuvCoef    c;
    LogArgs    a;
    HdrPeakMap map;
    __device__ void operator()(int Y, int U, int V, int x, int y) const
    {
        HdrRgb v;
        yuv10_to_rgb(Y, U, V, c, v.r, v.g, v.b);
        v = logConvert(v, a);
        if (a.out == LOG_OUT_LUT_SDR) write_rgba16(out, x, y, v.r, v.g, v.b);
        else                          write_linear16f(out, x, y, v, map);
    }
};
}

extern "C"
__global__ void decode_rows_p010_log_kernel(SplitSurf out, P010Tiles t, int outW, int outH, YuvCoef c, LogArgs a, HdrPeakMap map)
{
    decode_rows::convert<unsigned short, 10, 6>(t, outW, outH, WriteLog{ out, c, a, map });
}

extern "C"
__global__ void decode_rows_nv12_log_kernel(SplitSurf out, P010Tiles t, int outW, int outH, YuvCoef c, LogArgs a, HdrPeakMap map)
{
    decode_rows::convert<uint8_t, 8, 0>(t, outW, outH, WriteLog{ out, c, a, map });
}

// 変換しながら補正（hdr_grade.h）をかけて out へ。補正前が要る所は in にも書く（どこを書くかは WriteArea）。
//   補正前を書いてから読み直して補正するより、16K で約 1〜2 GB の読み書きが減る（docs/IMG_PROCESS_CORE.md 5.6）
namespace {
struct WriteRgba16fGraded {
    SplitSurf    in, out;
    WriteArea area;
    YuvCoef      c;
    HdrSource    src;
    HdrGradeArgs grade;
    HdrPeakMap   map;
    __device__ void operator()(int Y, int U, int V, int x, int y) const
    {
        float R, G, B;
        yuv10_to_rgb(Y, U, V, c, R, G, B);
        const bool toIn = writesInput(area, x, y), toMap = map.wants(x, y);
        if (toIn || toMap) {
            const HdrRgb v = hdrToLinear(R, G, B, src);
            if (toIn)  in.write(half4(v.r, v.g, v.b), x, y);
            if (toMap) map.put(x, y, v);
        }
        if (writesOutput(area, x, y)) {
            const HdrRgb v = hdrGradeFromSignal(R, G, B, src, grade);
            out.write(half4(v.r, v.g, v.b), x, y);
        }
    }
};
}

extern "C"
__global__ void decode_rows_p010_to_rgba16f_graded_kernel(SplitSurf in, SplitSurf out, WriteArea area, P010Tiles t, int outW, int outH,
                                                          YuvCoef c, HdrSource src, HdrGradeArgs grade, HdrPeakMap map)
{
    decode_rows::convert<unsigned short, 10, 6>(t, outW, outH, WriteRgba16fGraded{ in, out, area, c, src, grade, map });
}

extern "C"
__global__ void decode_rows_nv12_to_rgba16f_graded_kernel(SplitSurf in, SplitSurf out, WriteArea area, P010Tiles t, int outW, int outH,
                                                          YuvCoef c, HdrSource src, HdrGradeArgs grade, HdrPeakMap map)
{
    decode_rows::convert<uint8_t, 8, 0>(t, outW, outH, WriteRgba16fGraded{ in, out, area, c, src, grade, map });
}

// 画素ごとの予備（先頭・pitch が 16 の倍数でないとき）。T・SHIFT: P010 は uint16_t・6、NV12 は uint8_t・0
template <typename T, int SHIFT>
__device__ __forceinline__ void tiles_to_rgba16f(const SplitSurf& out, const P010Tiles& t, int outW, int outH, const YuvCoef& c, const HdrSource& src, const HdrPeakMap& map)
{
    const int ox = blockIdx.x * blockDim.x + threadIdx.x;
    const int oy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ox >= outW || oy >= outH) return;
    const int tx = ox / t.srcW, ty = oy / t.srcH;
    const int q  = ty * t.cols + tx;
    if (tx >= t.cols || q >= t.count) return;
    const int sx = ox - tx * t.srcW, sy = oy - ty * t.srcH;
    const T* y_row  = reinterpret_cast<const T*>(t.y[q]  + sy * t.yp[q]);
    const T* uv_row = reinterpret_cast<const T*>(t.uv[q] + (sy >> 1) * t.uvp[q]);
    const int uv_x = sx & ~1;
    float R, G, B;
    yuv10_to_rgb(y_row[sx] >> SHIFT, uv_row[uv_x] >> SHIFT, uv_row[uv_x + 1] >> SHIFT, c, R, G, B);
    write_rgba16f(out, ox, oy, R, G, B, src, map);
}

extern "C"
__global__ void p010_tiles_to_rgba16f_surf_kernel(SplitSurf out, P010Tiles t, int outW, int outH, YuvCoef c, HdrSource src, HdrPeakMap map)
{
    tiles_to_rgba16f<uint16_t, 6>(out, t, outW, outH, c, src, map);
}

extern "C"
__global__ void nv12_tiles_to_rgba16f_surf_kernel(SplitSurf out, P010Tiles t, int outW, int outH, YuvCoef c, HdrSource src, HdrPeakMap map)
{
    tiles_to_rgba16f<uint8_t, 0>(out, t, outW, outH, c, src, map);
}
