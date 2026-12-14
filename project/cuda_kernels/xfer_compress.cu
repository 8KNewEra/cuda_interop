// マルチ GPU の圧縮転送のカーネル（src/videoprocess/xfer_codec.* から使う。デコード・エンコード共用。docs/DECODE_CORE.md 8.5）
//   差分: 行の中で LAG 個左との差（Y = 1、UV = 2）をジグザグ（0,-1,1,-2.. → 0,1,2,3..）にする。可逆（bits ビットで巡回）
//   P010 は >>6 して 10bit で扱い、戻すときに <<6
#include <cuda_runtime.h>
#include <stdint.h>
#include "proc_filters.h"   // procgpu::Image（xfer_rgb_unpack の書き先）

namespace {

__device__ __forceinline__ uint32_t zigzag(int32_t d)        { return (uint32_t(d) << 1) ^ uint32_t(d >> 31); }
__device__ __forceinline__ int32_t  unzigzag(uint32_t z)     { return int32_t(z >> 1) ^ -int32_t(z & 1u); }

template <typename T>
__device__ __forceinline__ uint32_t load_val(const uint8_t* row, int i, int shift)
{
    return uint32_t(reinterpret_cast<const T*>(row)[i]) >> shift;
}

// 順変換: pitched → 詰めた並び（1 スレッド 1 要素）
//   bps: 1 要素のバイト数（1 = NV12、2 = P010）、lag: 差を取る相手（1 = Y、2 = UV）、bits: 値のビット数（8 / 10）
template <typename T>
__global__ void xfer_fwd_kernel(const uint8_t* src, size_t srcPitch, uint8_t* dst,
                                int elems, int rows, int lag, int shift, int bits, int delta)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y;
    if (x >= elems || y >= rows) return;
    const uint8_t* row = src + size_t(y) * srcPitch;
    uint32_t v = load_val<T>(row, x, shift);
    if (delta) {
        const uint32_t p = (x >= lag) ? load_val<T>(row, x - lag, shift) : 0u;
        // 差は bits ビットの範囲で巡回させてから符号付きに（-2^(bits-1) .. 2^(bits-1)-1）
        const uint32_t mask = (1u << bits) - 1u;
        int32_t d = int32_t((v - p) & mask);
        if (d >= (1 << (bits - 1))) d -= (1 << bits);
        v = zigzag(d);   // 0 .. 2^bits - 1
    }
    reinterpret_cast<T*>(dst + size_t(y) * size_t(elems) * sizeof(T))[x] = T(v);
}

// 逆変換: 詰めた並び → pitched。差分なら行ごとに累積和（1 ブロック 1 行、LAG 系列ごとに走査）
//   逆変換は「詰めたまま GUI に渡せない」とき（1 行が 16 バイトの倍数でない・高さが奇数）だけ使う。
//   渡せるときは GUI の変換カーネル（decode_rows.cuh）が同じ計算で差分を戻す
constexpr int kScanThreads = 256;

template <typename T, int LAG>
__global__ void xfer_inv_kernel(const uint8_t* src, uint8_t* dst, size_t dstPitch,
                                int elems, int rows, int shift, int bits, int delta)
{
    const int y = blockIdx.x;
    if (y >= rows) return;
    const T* in  = reinterpret_cast<const T*>(src + size_t(y) * size_t(elems) * sizeof(T));
    T*       out = reinterpret_cast<T*>(dst + size_t(y) * dstPitch);
    const uint32_t mask = (1u << bits) - 1u;

    if (!delta) {
        for (int i = threadIdx.x; i < elems; i += blockDim.x) out[i] = T(uint32_t(in[i]) << shift);
        return;
    }

    // LAG 個の系列（UV なら U と V）をまとめて 1 グループとして走査する
    __shared__ int32_t warpSum[kScanThreads / 32][LAG];
    __shared__ int32_t carry[LAG];
    if (threadIdx.x < LAG) carry[threadIdx.x] = 0;
    __syncthreads();

    const int groups = elems / LAG;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int base = 0; base < groups; base += kScanThreads) {
        const int g = base + threadIdx.x;
        int32_t v[LAG];
        #pragma unroll
        for (int k = 0; k < LAG; k++) v[k] = (g < groups) ? unzigzag(uint32_t(in[g * LAG + k])) : 0;
        // ワープ内の累積和
        #pragma unroll
        for (int k = 0; k < LAG; k++) {
            #pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int32_t t = __shfl_up_sync(0xffffffffu, v[k], o);
                if (lane >= o) v[k] += t;
            }
        }
        if (lane == 31) {
            #pragma unroll
            for (int k = 0; k < LAG; k++) warpSum[warp][k] = v[k];
        }
        __syncthreads();
        // ワープ間（先頭ワープが合計を走査）
        if (warp == 0) {
            #pragma unroll
            for (int k = 0; k < LAG; k++) {
                int32_t s = (lane < kScanThreads / 32) ? warpSum[lane][k] : 0;
                #pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const int32_t t = __shfl_up_sync(0xffffffffu, s, o);
                    if (lane >= o) s += t;
                }
                if (lane < kScanThreads / 32) warpSum[lane][k] = s;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < LAG; k++) {
            const int32_t prefix = (warp > 0 ? warpSum[warp - 1][k] : 0) + carry[k];
            if (g < groups) out[g * LAG + k] = T((uint32_t(v[k] + prefix) & mask) << shift);
        }
        __syncthreads();
        if (threadIdx.x < LAG) carry[threadIdx.x] += warpSum[kScanThreads / 32 - 1][threadIdx.x];
        __syncthreads();
    }
}

// 逆変換（16 バイト単位で読み書きする版）。1 スレッドが連続する V 要素（16 バイト）を受け持ち、
//   スレッド内で系列ごとに足してから、スレッドの合計をブロックで走査して前の分を足す
//   条件: 1 行のバイト数と転送先の pitch・先頭が 16 の倍数（xfer_inv が判定して、満たさなければ上の版）
template <typename T, int LAG>
__global__ void xfer_inv_vec_kernel(const uint8_t* src, uint8_t* dst, size_t dstPitch,
                                    int elems, int rows, int shift, int bits, int delta)
{
    constexpr int V = 16 / int(sizeof(T));   // 16（8bit）/ 8（P010）。LAG（1 / 2）の倍数
    const int y = blockIdx.x;
    if (y >= rows) return;
    const uint4* in  = reinterpret_cast<const uint4*>(src + size_t(y) * size_t(elems) * sizeof(T));
    uint4*       out = reinterpret_cast<uint4*>(dst + size_t(y) * dstPitch);
    const int vecs = elems / V;
    const uint32_t mask = (1u << bits) - 1u;

    if (!delta) {
        for (int i = threadIdx.x; i < vecs; i += blockDim.x) {
            uint4 w = in[i];
            T* e = reinterpret_cast<T*>(&w);
            #pragma unroll
            for (int j = 0; j < V; j++) e[j] = T(uint32_t(e[j]) << shift);
            out[i] = w;
        }
        return;
    }

    __shared__ int32_t warpSum[kScanThreads / 32][LAG];
    __shared__ int32_t carry[LAG];
    if (threadIdx.x < LAG) carry[threadIdx.x] = 0;
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;

    for (int base = 0; base < vecs; base += kScanThreads) {
        const int i = base + threadIdx.x;
        uint4 w = make_uint4(0, 0, 0, 0);
        if (i < vecs) w = in[i];
        T* e = reinterpret_cast<T*>(&w);
        // スレッドの中の累積和（系列ごと）
        int32_t val[V];
        int32_t tot[LAG];
        #pragma unroll
        for (int k = 0; k < LAG; k++) tot[k] = 0;
        #pragma unroll
        for (int j = 0; j < V; j++) { tot[j % LAG] += unzigzag(uint32_t(e[j])); val[j] = tot[j % LAG]; }
        // スレッドの合計をブロックで走査（含む → 自分の分を引いて「前まで」にする）
        int32_t inc[LAG];
        #pragma unroll
        for (int k = 0; k < LAG; k++) {
            inc[k] = tot[k];
            #pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int32_t t = __shfl_up_sync(0xffffffffu, inc[k], o);
                if (lane >= o) inc[k] += t;
            }
        }
        if (lane == 31) {
            #pragma unroll
            for (int k = 0; k < LAG; k++) warpSum[warp][k] = inc[k];
        }
        __syncthreads();
        if (warp == 0) {
            #pragma unroll
            for (int k = 0; k < LAG; k++) {
                int32_t s = (lane < kScanThreads / 32) ? warpSum[lane][k] : 0;
                #pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const int32_t t = __shfl_up_sync(0xffffffffu, s, o);
                    if (lane >= o) s += t;
                }
                if (lane < kScanThreads / 32) warpSum[lane][k] = s;
            }
        }
        __syncthreads();
        int32_t prefix[LAG];
        #pragma unroll
        for (int k = 0; k < LAG; k++)
            prefix[k] = (warp > 0 ? warpSum[warp - 1][k] : 0) + carry[k] + (inc[k] - tot[k]);
        if (i < vecs) {
            #pragma unroll
            for (int j = 0; j < V; j++) e[j] = T((uint32_t(val[j] + prefix[j % LAG]) & mask) << shift);
            out[i] = w;
        }
        __syncthreads();
        if (threadIdx.x < LAG) carry[threadIdx.x] += warpSum[kScanThreads / 32 - 1][threadIdx.x];
        __syncthreads();
    }
}

// 圧縮チャンクの位置（16 バイト境界）を決めてヘッダへ書く（1 スレッド。チャンクは数千まで）
//   hdr: [0] = チャンク数、[1] = 合計バイト、[2..2+n) = 大きさ、[2+n..2+2n) = 位置（データ域の先頭から）
__global__ void xfer_scan_kernel(const size_t* compBytes, int n, uint64_t* hdr)
{
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    uint64_t off = 0;
    for (int i = 0; i < n; i++) {
        const uint64_t s = compBytes[i];
        hdr[2 + i]     = s;
        hdr[2 + n + i] = off;
        off += (s + 15) & ~uint64_t(15);
    }
    hdr[0] = uint64_t(n);
    hdr[1] = off;
}

// Bitcomp（1 本で圧縮）の圧縮後の大きさ bytes[0] を、chunk ごとの仮想チャンクの大きさに切り分ける（1 スレッド）
__global__ void xfer_split_kernel(size_t* bytes, int n, size_t chunk)
{
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    const size_t total = bytes[0];
    for (int i = 0; i < n; i++) {
        const size_t off = size_t(i) * chunk;
        bytes[i] = off < total ? (total - off < chunk ? total - off : chunk) : 0;
    }
}

// 圧縮チャンクをメインメモリのデータ域へ詰める（16 バイト単位）。書き出しは PCIe で決まるので
//   ブロック数を絞って SM を空け、次のフレームの圧縮（別ストリーム）と並べる
__global__ void xfer_pack_kernel(const void* const* slots, const uint64_t* hdr, int n, uint8_t* data)
{
    for (int b = blockIdx.x; b < n; b += gridDim.x) {
        const uint64_t bytes = hdr[2 + b], off = hdr[2 + n + b];
        const uint4* s = reinterpret_cast<const uint4*>(slots[b]);
        uint4*       d = reinterpret_cast<uint4*>(data + off);
        const uint64_t words = (bytes + 15) / 16;
        for (uint64_t i = threadIdx.x; i < words; i += blockDim.x) d[i] = s[i];
    }
}

// 先頭 copied バイトは DMA 済み。超えた分だけメインメモリから読み、展開に渡すチャンク表を作る
//   ヘッダが壊れていたら（チャンク数・大きさ・位置が範囲外）、そのチャンクは 0 バイトにして flag を立てる
//   （範囲外を読まない。nvCOMP は 0 バイトのチャンクを失敗として返すので、展開側の状態でも分かる）
__global__ void xfer_fetch_kernel(const uint64_t* hdr, int n, const uint8_t* hostData, uint8_t* devData,
                                  uint64_t copied, uint64_t maxChunk, uint64_t cap,
                                  const void** compPtrs, size_t* compBytes, int* flag)
{
    const int b = blockIdx.x;
    if (b >= n) return;
    uint64_t bytes = hdr[2 + b], off = hdr[2 + n + b];
    if (hdr[0] != uint64_t(n) || bytes > maxChunk || (off & 15) || off > cap || cap - off < ((bytes + 15) & ~uint64_t(15))) {
        if (threadIdx.x == 0) { *flag = 1; compPtrs[b] = devData; compBytes[b] = 0; }
        return;
    }
    const uint64_t end = off + ((bytes + 15) & ~uint64_t(15));
    if (end > copied) {
        const uint64_t from = off > copied ? off : copied;   // copied は 16 の倍数
        const uint4* s = reinterpret_cast<const uint4*>(hostData + from);
        uint4*       d = reinterpret_cast<uint4*>(devData + from);
        const uint64_t words = (end - from) / 16;
        for (uint64_t i = threadIdx.x; i < words; i += blockDim.x) d[i] = s[i];
    }
    if (threadIdx.x == 0) {
        compPtrs[b]  = devData + off;
        compBytes[b] = size_t(bytes);
    }
}

// nvCOMP の結果（チャンクごとの状態。0 = 成功）を見て、失敗があれば flag を立てる（メインメモリ。CPU が後から読む）
//   outBytes / expBytes があれば、展開後の大きさが元の大きさと一致するかも見る
__global__ void xfer_status_kernel(const int* status, int n, const size_t* outBytes, const size_t* expBytes, int* flag)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        if (status[i] != 0 || (outBytes && outBytes[i] != expBytes[i])) *flag = 1;
    }
}

} // namespace

// ==============================================================
// ホスト側の起動口（呼ぶ前に対象 GPU を cudaSetDevice しておく）
// ==============================================================
extern "C" cudaError_t xfer_fwd(const uint8_t* src, size_t srcPitch, uint8_t* dst, int elems, int rows,
                                int bps, int lag, int delta, cudaStream_t st)
{
    const int shift = (bps == 2) ? 6 : 0;
    const int bits  = (bps == 2) ? 10 : 8;
    dim3 block(256), grid((elems + 255) / 256, rows);
    if (bps == 2) xfer_fwd_kernel<uint16_t><<<grid, block, 0, st>>>(src, srcPitch, dst, elems, rows, lag, shift, bits, delta);
    else          xfer_fwd_kernel<uint8_t ><<<grid, block, 0, st>>>(src, srcPitch, dst, elems, rows, lag, shift, bits, delta);
    return cudaGetLastError();
}

extern "C" cudaError_t xfer_inv(const uint8_t* src, uint8_t* dst, size_t dstPitch, int elems, int rows,
                                int bps, int lag, int delta, cudaStream_t st)
{
    const int shift = (bps == 2) ? 6 : 0;
    const int bits  = (bps == 2) ? 10 : 8;
    dim3 block(kScanThreads), grid(rows);
    // 16 バイト単位で読み書きできるなら速い版（1 行のバイト数・pitch・先頭が 16 の倍数）
    const size_t rowBytes = size_t(elems) * size_t(bps);
    const bool vec = rowBytes % 16 == 0 && dstPitch % 16 == 0
                  && (reinterpret_cast<uintptr_t>(src) & 15) == 0 && (reinterpret_cast<uintptr_t>(dst) & 15) == 0;
    if (vec) {
        if (bps == 2) {
            if (lag == 2) xfer_inv_vec_kernel<uint16_t, 2><<<grid, block, 0, st>>>(src, dst, dstPitch, elems, rows, shift, bits, delta);
            else          xfer_inv_vec_kernel<uint16_t, 1><<<grid, block, 0, st>>>(src, dst, dstPitch, elems, rows, shift, bits, delta);
        } else {
            if (lag == 2) xfer_inv_vec_kernel<uint8_t, 2><<<grid, block, 0, st>>>(src, dst, dstPitch, elems, rows, shift, bits, delta);
            else          xfer_inv_vec_kernel<uint8_t, 1><<<grid, block, 0, st>>>(src, dst, dstPitch, elems, rows, shift, bits, delta);
        }
        return cudaGetLastError();
    }
    if (bps == 2) {
        if (lag == 2) xfer_inv_kernel<uint16_t, 2><<<grid, block, 0, st>>>(src, dst, dstPitch, elems, rows, shift, bits, delta);
        else          xfer_inv_kernel<uint16_t, 1><<<grid, block, 0, st>>>(src, dst, dstPitch, elems, rows, shift, bits, delta);
    } else {
        if (lag == 2) xfer_inv_kernel<uint8_t, 2><<<grid, block, 0, st>>>(src, dst, dstPitch, elems, rows, shift, bits, delta);
        else          xfer_inv_kernel<uint8_t, 1><<<grid, block, 0, st>>>(src, dst, dstPitch, elems, rows, shift, bits, delta);
    }
    return cudaGetLastError();
}

// データはカーネルがメインメモリへ直接書く（CPU が大きさを知らなくても実際のバイト数だけ流れる）。ヘッダは DMA
extern "C" cudaError_t xfer_pack(const void* const* slots, const size_t* compBytes, int n,
                                 uint64_t* devHdr, uint64_t* hostHdr, uint8_t* hostData, cudaStream_t st)
{
    xfer_scan_kernel<<<1, 1, 0, st>>>(compBytes, n, devHdr);
    constexpr int kPackBlocks = 32;
    xfer_pack_kernel<<<n < kPackBlocks ? n : kPackBlocks, 256, 0, st>>>(slots, devHdr, n, hostData);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    return cudaMemcpyAsync(hostHdr, devHdr, sizeof(uint64_t) * (2 + 2 * size_t(n)), cudaMemcpyDeviceToHost, st);
}

extern "C" cudaError_t xfer_split(size_t* bytes, int n, size_t chunk, cudaStream_t st)
{
    xfer_split_kernel<<<1, 1, 0, st>>>(bytes, n, chunk);
    return cudaGetLastError();
}

// ヘッダと先頭 copyBytes バイト（見込み）は DMA、超えた分はカーネルが拾う
//   maxChunk: 1 チャンクの圧縮後の最大、cap: データ域の大きさ（ヘッダの検査に使う）、flag: 壊れていたら 1
extern "C" cudaError_t xfer_fetch(const uint64_t* hostHdr, uint64_t* devHdr, int n, const uint8_t* hostData,
                                  uint8_t* devData, size_t copyBytes, size_t maxChunk, size_t cap,
                                  const void** compPtrs, size_t* compBytes, int* flag, cudaStream_t st)
{
    copyBytes &= ~size_t(15);
    cudaError_t e = cudaMemcpyAsync(devHdr, hostHdr, sizeof(uint64_t) * (2 + 2 * size_t(n)), cudaMemcpyHostToDevice, st);
    // hostData はふつうメインメモリ、送る側と受ける側が同じ GPU ならその GPU のメモリ（XferCodec::localStage_）
    if (e == cudaSuccess && copyBytes) e = cudaMemcpyAsync(devData, hostData, copyBytes, cudaMemcpyDefault, st);
    if (e != cudaSuccess) return e;
    xfer_fetch_kernel<<<n, 256, 0, st>>>(devHdr, n, hostData, devData, uint64_t(copyBytes), uint64_t(maxChunk), uint64_t(cap),
                                         compPtrs, compBytes, flag);
    return cudaGetLastError();
}

// nvCOMP の状態の検査（xfer_status_kernel）。flag はメインメモリ（Mapped）
extern "C" cudaError_t xfer_status(const int* status, int n, const size_t* outBytes, const size_t* expBytes,
                                   int* flag, cudaStream_t st)
{
    const int blocks = (n + 255) / 256 < 64 ? (n + 255) / 256 : 64;
    xfer_status_kernel<<<blocks > 0 ? blocks : 1, 256, 0, st>>>(status, n, outBytes, expBytes, flag);
    return cudaGetLastError();
}

// ==============================================================
// 処理後の RGB を送る並びにする（3-4a の測定: src/videoprocess/xferprobe.cpp。docs/IMG_PROCESS_CORE.md 5.8）
//   入力: RGBA8（bps = 1）/ RGBA16（bps = 2）の線形バッファの w × h。出力: 3 面（各 w × h × bps）を続けて
//   mode 0: R・G・B をそのまま
//   mode 1: G・R−G・B−G（bits ビットで巡回）にして、行の中で 1 つ左との差をジグザグにする（可逆）
// ==============================================================
namespace {
template <typename T, typename P>
__global__ void xfer_rgb_pack_kernel(const uint8_t* src, size_t pitch, int w, int h, int mode, int bits, uint8_t* dst)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y;
    if (x >= w || y >= h) return;
    const P* row = reinterpret_cast<const P*>(src + size_t(y) * pitch);
    const uint32_t mask = (1u << bits) - 1u;
    const size_t plane = size_t(w) * h;
    T* out = reinterpret_cast<T*>(dst);
    const P c = row[x];
    if (mode == 0) {
        out[0 * plane + size_t(y) * w + x] = T(c.x);
        out[1 * plane + size_t(y) * w + x] = T(c.y);
        out[2 * plane + size_t(y) * w + x] = T(c.z);
        return;
    }
    auto dec = [&](const P& q, uint32_t v[3]) {
        v[0] = uint32_t(q.y);
        v[1] = (uint32_t(q.x) - uint32_t(q.y)) & mask;
        v[2] = (uint32_t(q.z) - uint32_t(q.y)) & mask;
    };
    uint32_t v[3], l[3] = { 0, 0, 0 };
    dec(c, v);
    if (x > 0) dec(row[x - 1], l);
    for (int k = 0; k < 3; k++) {
        int32_t d = int32_t((v[k] - l[k]) & mask);
        if (d >= (1 << (bits - 1))) d -= (1 << bits);
        out[size_t(k) * plane + size_t(y) * w + x] = T(zigzag(d));
    }
}
} // namespace

extern "C" cudaError_t xfer_rgb_pack(const uint8_t* src, size_t pitch, int w, int h, int bps, int mode,
                                     uint8_t* dst, cudaStream_t st)
{
    const dim3 block(256), grid((w + 255) / 256, h);
    if (bps == 2) xfer_rgb_pack_kernel<uint16_t, ushort4><<<grid, block, 0, st>>>(src, pitch, w, h, mode, 16, dst);
    else          xfer_rgb_pack_kernel<uint8_t,  uchar4 ><<<grid, block, 0, st>>>(src, pitch, w, h, mode, 8,  dst);
    return cudaGetLastError();
}

// ==============================================================
// xfer_rgb_pack（mode 1）の逆: G・R−G・B−G ＋ 左との差の 3 面 → RGBA（3-4。engine の upload で、解凍した展開先から
//   全解像度の処理後へ。src/videoprocess/tilesplitproc.cpp の SplitResult）。1 ブロック = 1 行。
//   1 スレッドが続く kUnpackV 画素を受け持ち、行の中の累積和（3 面ぶん）はブロックで走査して区間ごとに繰り越す。
//   書き先は (ox, oy) から w × h（procgpu::Image: 線形バッファか全解像度の画像の surface）。アルファは最大
// ==============================================================
namespace {
constexpr int kUnpackThreads = 256, kUnpackV = 8, kUnpackWarps = kUnpackThreads / 32;
struct Tri { int a, b, c; };

// ブロックの排他的な累積和（3 系列）。agg = ブロック全体の合計。全スレッドで呼ぶ（中で __syncthreads）
//   ワープの中はシャッフルで、ワープの合計は共有メモリでワープ 0 が足す（decode_rows.cuh と同じやり方）
__device__ __forceinline__ void blockScanTri(const Tri& v, Tri& pre, Tri& agg, Tri* warpSum)
{
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    Tri inc = v;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int a = __shfl_up_sync(0xffffffffu, inc.a, o);
        const int b = __shfl_up_sync(0xffffffffu, inc.b, o);
        const int c = __shfl_up_sync(0xffffffffu, inc.c, o);
        if (lane >= o) { inc.a += a; inc.b += b; inc.c += c; }
    }
    if (lane == 31) warpSum[warp] = inc;
    __syncthreads();
    if (warp == 0) {
        Tri s = (lane < kUnpackWarps) ? warpSum[lane] : Tri{ 0, 0, 0 };
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int a = __shfl_up_sync(0xffffffffu, s.a, o);
            const int b = __shfl_up_sync(0xffffffffu, s.b, o);
            const int c = __shfl_up_sync(0xffffffffu, s.c, o);
            if (lane >= o) { s.a += a; s.b += b; s.c += c; }
        }
        if (lane < kUnpackWarps) warpSum[lane] = s;   // ワープ lane までの合計
    }
    __syncthreads();
    const Tri before = warp > 0 ? warpSum[warp - 1] : Tri{ 0, 0, 0 };
    pre = { before.a + inc.a - v.a, before.b + inc.b - v.b, before.c + inc.c - v.c };
    agg = warpSum[kUnpackWarps - 1];
    __syncthreads();   // 次に warpSum を書く前に全員が読み終える
}

template <typename T, typename P, int BITS>
__global__ void xfer_rgb_unpack_kernel(const uint8_t* src, int w, int h, procgpu::Image out, int ox, int oy)
{
    __shared__ Tri warpSum[kUnpackWarps];
    __shared__ Tri carry;
    const int y = blockIdx.x;
    if (y >= h) return;
    const uint32_t mask = (1u << BITS) - 1u;
    const size_t plane = size_t(w) * h;
    const T* p0 = reinterpret_cast<const T*>(src) + size_t(y) * w;
    const T* p1 = p0 + plane;
    const T* p2 = p1 + plane;
    if (threadIdx.x == 0) carry = { 0, 0, 0 };
    __syncthreads();
    for (int base = 0; base < w; base += kUnpackThreads * kUnpackV) {
        const int x0 = base + threadIdx.x * kUnpackV;
        int d[3][kUnpackV];
        Tri tot = { 0, 0, 0 };
        #pragma unroll
        for (int j = 0; j < kUnpackV; j++) {
            const int x = x0 + j;
            const bool in = x < w;
            d[0][j] = in ? unzigzag(p0[x]) : 0;
            d[1][j] = in ? unzigzag(p1[x]) : 0;
            d[2][j] = in ? unzigzag(p2[x]) : 0;
            tot.a += d[0][j]; tot.b += d[1][j]; tot.c += d[2][j];
        }
        Tri pre, agg;
        blockScanTri(tot, pre, agg, warpSum);
        int s0 = carry.a + pre.a, s1 = carry.b + pre.b, s2 = carry.c + pre.c;
        #pragma unroll
        for (int j = 0; j < kUnpackV; j++) {
            s0 += d[0][j]; s1 += d[1][j]; s2 += d[2][j];
            const int x = x0 + j;
            if (x >= w) break;
            const uint32_t g = uint32_t(s0) & mask;
            const uint32_t r = (uint32_t(s1) + g) & mask;
            const uint32_t b = (uint32_t(s2) + g) & mask;
            P px;
            px.x = decltype(px.x)(r); px.y = decltype(px.y)(g); px.z = decltype(px.z)(b); px.w = decltype(px.w)(mask);
            const int X = ox + x, Y = oy + y;
            if (out.ptr) reinterpret_cast<P*>(static_cast<char*>(out.ptr) + size_t(Y) * out.pitch)[X] = px;
            else         out.surf.write(px, X, Y);
        }
        __syncthreads();   // carry を読み終えてから
        if (threadIdx.x == 0) { carry.a += agg.a; carry.b += agg.b; carry.c += agg.c; }
        __syncthreads();
    }
}
} // namespace

extern "C" cudaError_t xfer_rgb_unpack(const uint8_t* src, int w, int h, int bps, procgpu::Image out, int ox, int oy,
                                       cudaStream_t st)
{
    if (bps == 2) xfer_rgb_unpack_kernel<uint16_t, ushort4, 16><<<h, kUnpackThreads, 0, st>>>(src, w, h, out, ox, oy);
    else          xfer_rgb_unpack_kernel<uint8_t,  uchar4,  8 ><<<h, kUnpackThreads, 0, st>>>(src, w, h, out, ox, oy);
    return cudaGetLastError();
}
