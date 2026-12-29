#include "src/qmlui/diag/gpumemlog.h"

#include <QStringList>
#include <cuda_runtime.h>
#include <nvml.h>
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dxgi1_4.h>
#include <wrl/client.h>
#include <cstring>

namespace {
// NVML は参照を数えるので、ここで 1 回 init して持ったままにする（info_thread の init / shutdown とは独立）
bool nvmlReady()
{
    static const bool ok = nvmlInit_v2() == NVML_SUCCESS;
    return ok;
}

// このアプリが使っている分（CUDA と D3D11 の合計。Windows が数えたもの）。分からなければ負
double ownBytes(int cudaDevice)
{
    cudaDeviceProp prop{};
    LUID id{};
    if (cudaGetDeviceProperties(&prop, cudaDevice) != cudaSuccess) { cudaGetLastError(); return -1; }
    static_assert(sizeof(prop.luid) == sizeof(LUID), "LUID");
    std::memcpy(&id, prop.luid, sizeof(id));
    Microsoft::WRL::ComPtr<IDXGIFactory4> factory;
    Microsoft::WRL::ComPtr<IDXGIAdapter3> adapter;
    DXGI_QUERY_VIDEO_MEMORY_INFO info{};
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))) || FAILED(factory->EnumAdapterByLuid(id, IID_PPV_ARGS(&adapter)))
        || FAILED(adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info))) return -1;
    return double(info.CurrentUsage);
}
}

bool gpuMemoryInfo(int cudaDevice, unsigned long long& freeBytes, unsigned long long& totalBytes,
                   unsigned long long* usedBytes)
{
    if (!nvmlReady()) return false;
    char bus[32] = {};
    nvmlDevice_t dev{};
    nvmlMemory_t mem{};
    if (cudaDeviceGetPCIBusId(bus, sizeof(bus), cudaDevice) != cudaSuccess
        || nvmlDeviceGetHandleByPciBusId_v2(bus, &dev) != NVML_SUCCESS
        || nvmlDeviceGetMemoryInfo(dev, &mem) != NVML_SUCCESS) {
        cudaGetLastError();
        return false;
    }
    freeBytes  = mem.free;
    totalBytes = mem.total;
    if (usedBytes) *usedBytes = mem.used;
    return true;
}

QString gpuMemoryText()
{
    if (!nvmlReady()) return QStringLiteral("NVML を使えない");
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) { cudaGetLastError(); return QStringLiteral("GPU を数えられない"); }
    QStringList parts;
    for (int d = 0; d < count; ++d) {
        unsigned long long freeB = 0, totalB = 0, usedB = 0;
        if (!gpuMemoryInfo(d, freeB, totalB, &usedB)) {
            parts << QString("GPU%1 ?").arg(d);
            continue;
        }
        const double own = ownBytes(d);
        parts << QString("GPU%1 使用 %2 / %3 GB").arg(d).arg(usedB / 1e9, 0, 'f', 2).arg(totalB / 1e9, 0, 'f', 1)
                     + (own >= 0 ? QString("（このアプリ %1）").arg(own / 1e9, 0, 'f', 2) : QString());
    }
    return parts.join("・");
}
