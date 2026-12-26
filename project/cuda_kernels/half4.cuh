// ==============================================================
// RGBA16F（半精度 × 4）の 1 画素の詰め方・開き方。全解像度の画像（HDR）・表示の組・測る点の値で使う
// ==============================================================
#ifndef HALF4_CUH
#define HALF4_CUH

#include <cuda_runtime.h>
#include <cuda_fp16.h>

__device__ __forceinline__ ushort4 half4(float r, float g, float b)   // A は 1.0
{
    return make_ushort4(__half_as_ushort(__float2half_rn(r)), __half_as_ushort(__float2half_rn(g)),
                        __half_as_ushort(__float2half_rn(b)), __half_as_ushort(__float2half_rn(1.0f)));
}
__device__ __forceinline__ float half2f(unsigned short v) { return __half2float(__ushort_as_half(v)); }

#endif // HALF4_CUH
