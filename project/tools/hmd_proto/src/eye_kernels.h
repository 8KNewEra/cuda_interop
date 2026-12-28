#ifndef EYE_KERNELS_H
#define EYE_KERNELS_H

#include <cuda_runtime.h>
#include "eye_render.h"

// 片目を描く（待たない）
cudaError_t drawEye(cudaSurfaceObject_t out, cudaTextureObject_t src, const EyeArgs& a, cudaStream_t stream);

#endif // EYE_KERNELS_H
