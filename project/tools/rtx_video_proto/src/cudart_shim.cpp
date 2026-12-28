// RTX Video SDK 1.1 のライブラリ（nvsdk_ngx_*.lib）が使う CUDA ランタイムの関数 3 つを、ドライバの API で用意する。
//   SDK は cudaGetDeviceProperties を CUDA 11 以前の構造体（728 バイト）で呼ぶ。CUDA 12 のランタイムは古い形のまま答えるが
//   （新しい形は _v2 という別の名前）、CUDA 13 は同じ名前で大きくなった構造体（1008 バイト）に書くので、SDK のスタックが壊れて
//   NGX の初期化で落ちる（0xC0000409）。そのため cudart.lib はリンクせず、ここの関数につなぐ。
#include <cuda.h>
#include <cstddef>
#include <cstring>

namespace {

// CUDA 10.0〜11.8 の cudaDeviceProp の並び。後ろの要素は版で違うので、確実に同じ所までにする
struct OldDeviceProp {
    char         name[256];
    char         uuid[16];
    char         luid[8];
    unsigned int luidDeviceNodeMask;
    size_t       totalGlobalMem;
    size_t       sharedMemPerBlock;
    int          regsPerBlock;
    int          warpSize;
    size_t       memPitch;
    int          maxThreadsPerBlock;
    int          maxThreadsDim[3];
    int          maxGridSize[3];
    int          clockRate;
    size_t       totalConstMem;
    int          major;
    int          minor;
    size_t       textureAlignment;
    size_t       texturePitchAlignment;
    int          deviceOverlap;
    int          multiProcessorCount;
    int          kernelExecTimeoutEnabled;
    int          integrated;
    int          canMapHostMemory;
    int          computeMode;
    int          maxTexture1D;
    int          maxTexture1DMipmap;
    int          maxTexture1DLinear;
    int          maxTexture2D[2];
    int          maxTexture2DMipmap[2];
    int          maxTexture2DLinear[3];
    int          maxTexture2DGather[2];
    int          maxTexture3D[3];
    int          maxTexture3DAlt[3];
    int          maxTextureCubemap;
    int          maxTexture1DLayered[2];
    int          maxTexture2DLayered[3];
    int          maxTextureCubemapLayered[2];
    int          maxSurface1D;
    int          maxSurface2D[2];
    int          maxSurface3D[3];
    int          maxSurface1DLayered[2];
    int          maxSurface2DLayered[3];
    int          maxSurfaceCubemap;
    int          maxSurfaceCubemapLayered[2];
    size_t       surfaceAlignment;
    int          concurrentKernels;
    int          ECCEnabled;
    int          pciBusID;
    int          pciDeviceID;
    int          pciDomainID;
    int          tccDriver;
    int          asyncEngineCount;
    int          unifiedAddressing;
};
static_assert(offsetof(OldDeviceProp, totalGlobalMem) == 288 && offsetof(OldDeviceProp, major) == 360 &&
              offsetof(OldDeviceProp, pciBusID) == 584 && sizeof(OldDeviceProp) == 608, "cudaDeviceProp の並びが違う");

int attr(CUdevice d, CUdevice_attribute a)
{
    int v = 0;
    cuDeviceGetAttribute(&v, a, d);
    return v;
}

} // namespace

// 戻り値は cudaError_t（0 が成功。値はドライバの CUresult と同じ番号）
extern "C" int cudaGetDevice(int* device)
{
    CUdevice d = 0;
    if (cuCtxGetDevice(&d) != CUDA_SUCCESS) d = 0;      // コンテキストが無いときは、ランタイムと同じ 0 番
    *device = d;
    return 0;
}

extern "C" int cudaGetDeviceProperties(void* prop, int device)
{
    CUdevice d = 0;
    if (const CUresult r = cuDeviceGet(&d, device); r != CUDA_SUCCESS) return int(r);
    auto* p = static_cast<OldDeviceProp*>(prop);
    memset(p, 0, sizeof *p);
    cuDeviceGetName(p->name, int(sizeof p->name), d);
    CUuuid id = {};
    cuDeviceGetUuid(&id, d);
    memcpy(p->uuid, id.bytes, sizeof p->uuid);
#ifdef _WIN32
    cuDeviceGetLuid(p->luid, &p->luidDeviceNodeMask, d);
#endif
    cuDeviceTotalMem(&p->totalGlobalMem, d);
    p->sharedMemPerBlock = size_t(attr(d, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK));
    p->regsPerBlock = attr(d, CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK);
    p->warpSize = attr(d, CU_DEVICE_ATTRIBUTE_WARP_SIZE);
    p->memPitch = size_t(attr(d, CU_DEVICE_ATTRIBUTE_MAX_PITCH));
    p->maxThreadsPerBlock = attr(d, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK);
    p->maxThreadsDim[0] = attr(d, CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X);
    p->maxThreadsDim[1] = attr(d, CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y);
    p->maxThreadsDim[2] = attr(d, CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z);
    p->maxGridSize[0] = attr(d, CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X);
    p->maxGridSize[1] = attr(d, CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y);
    p->maxGridSize[2] = attr(d, CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z);
    p->clockRate = attr(d, CU_DEVICE_ATTRIBUTE_CLOCK_RATE);
    p->totalConstMem = size_t(attr(d, CU_DEVICE_ATTRIBUTE_TOTAL_CONSTANT_MEMORY));
    p->major = attr(d, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR);
    p->minor = attr(d, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR);
    p->textureAlignment = size_t(attr(d, CU_DEVICE_ATTRIBUTE_TEXTURE_ALIGNMENT));
    p->texturePitchAlignment = size_t(attr(d, CU_DEVICE_ATTRIBUTE_TEXTURE_PITCH_ALIGNMENT));
    p->asyncEngineCount = attr(d, CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT);
    p->deviceOverlap = p->asyncEngineCount > 0;
    p->multiProcessorCount = attr(d, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT);
    p->kernelExecTimeoutEnabled = attr(d, CU_DEVICE_ATTRIBUTE_KERNEL_EXEC_TIMEOUT);
    p->integrated = attr(d, CU_DEVICE_ATTRIBUTE_INTEGRATED);
    p->canMapHostMemory = attr(d, CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY);
    p->computeMode = attr(d, CU_DEVICE_ATTRIBUTE_COMPUTE_MODE);
    p->maxTexture1D = attr(d, CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE1D_WIDTH);
    p->maxTexture2D[0] = attr(d, CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_WIDTH);
    p->maxTexture2D[1] = attr(d, CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_HEIGHT);
    p->maxSurface2D[0] = attr(d, CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE2D_WIDTH);
    p->maxSurface2D[1] = attr(d, CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE2D_HEIGHT);
    p->surfaceAlignment = size_t(attr(d, CU_DEVICE_ATTRIBUTE_SURFACE_ALIGNMENT));
    p->concurrentKernels = attr(d, CU_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS);
    p->ECCEnabled = attr(d, CU_DEVICE_ATTRIBUTE_ECC_ENABLED);
    p->pciBusID = attr(d, CU_DEVICE_ATTRIBUTE_PCI_BUS_ID);
    p->pciDeviceID = attr(d, CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID);
    p->pciDomainID = attr(d, CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID);
    p->tccDriver = attr(d, CU_DEVICE_ATTRIBUTE_TCC_DRIVER);
    p->unifiedAddressing = attr(d, CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING);
    return 0;
}

extern "C" const char* cudaGetErrorString(int error)
{
    const char* s = nullptr;
    cuGetErrorString(CUresult(error), &s);
    return s ? s : "unknown CUDA error";
}
