#include "src/qmlui/gpumemlog.h"

#include <QStringList>
#include <cuda_runtime.h>
#include <nvml.h>

QString gpuMemoryText()
{
    // NVML は参照を数えるので、ここで 1 回 init して持ったままにする（info_thread の init / shutdown とは独立）
    static const bool nvmlOk = nvmlInit_v2() == NVML_SUCCESS;
    if (!nvmlOk) return QStringLiteral("NVML を使えない");
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) { cudaGetLastError(); return QStringLiteral("GPU を数えられない"); }
    QStringList parts;
    for (int d = 0; d < count; ++d) {
        char bus[32] = {};
        nvmlDevice_t dev{};
        nvmlMemory_t mem{};
        if (cudaDeviceGetPCIBusId(bus, sizeof(bus), d) != cudaSuccess
            || nvmlDeviceGetHandleByPciBusId_v2(bus, &dev) != NVML_SUCCESS
            || nvmlDeviceGetMemoryInfo(dev, &mem) != NVML_SUCCESS) {
            cudaGetLastError();
            parts << QString("GPU%1 ?").arg(d);
            continue;
        }
        parts << QString("GPU%1 使用 %2 / %3 GB").arg(d).arg(mem.used / 1e9, 0, 'f', 2).arg(mem.total / 1e9, 0, 'f', 1);
    }
    return parts.join("・");
}
