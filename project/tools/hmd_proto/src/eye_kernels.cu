#include "eye_kernels.h"
#include "half4.cuh"
#include <surface_indirect_functions.h>
#include <texture_indirect_functions.h>

namespace {
struct Tex
{
    cudaTextureObject_t t;
    __device__ __forceinline__ EyeRgb operator()(float x, float y) const
    {
        const float4 c = tex2D<float4>(t, x, y);
        return { c.x, c.y, c.z };
    }
};
}

__global__ void eye_kernel(cudaSurfaceObject_t out, cudaTextureObject_t src, EyeArgs a)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= a.outW || y >= a.outH) return;
    const EyeRgb c = eyeColor(a, x, y, Tex{ src });
    if (a.linear)
        surf2Dwrite(half4(eyeToLinear(c.r), eyeToLinear(c.g), eyeToLinear(c.b)), out, (a.outX + x) * 8, y);
    else {
        const float n = pixelNoise(x, y);
        surf2Dwrite(make_uchar4(eyeTo8(c.r, n), eyeTo8(c.g, n), eyeTo8(c.b, n), 255), out, (a.outX + x) * 4, y);
    }
}

cudaError_t drawEye(cudaSurfaceObject_t out, cudaTextureObject_t src, const EyeArgs& a, cudaStream_t stream)
{
    eye_kernel<<<dim3((a.outW + 15) / 16, (a.outH + 15) / 16), dim3(16, 16), 0, stream>>>(out, src, a);
    return cudaGetLastError();
}
