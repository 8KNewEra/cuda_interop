#include "src/qmlui/diag/gpufault.h"

#include <QDebug>
#include <cuda.h>   // cuDevicePrimaryCtxGetState（コンテキストを作らずに状態だけ見る）

bool GpuFault::isSticky(cudaError_t e)
{
    switch (e) {
    case cudaErrorIllegalAddress:
    case cudaErrorLaunchFailure:
    case cudaErrorLaunchTimeout:
    case cudaErrorHardwareStackError:
    case cudaErrorIllegalInstruction:
    case cudaErrorMisalignedAddress:
    case cudaErrorInvalidAddressSpace:
    case cudaErrorInvalidPc:
    case cudaErrorAssert:
    case cudaErrorECCUncorrectable:
        return true;
    default:
        return false;
    }
}

void GpuFault::start()
{
    started_ = true;
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || cuInit(0) != CUDA_SUCCESS) {
        cudaGetLastError();
        qWarning() << "[GpuFault] GPU の状態を見られないので、壊れた GPU を見張らない";
        return;
    }
    probes_.resize(count);
    ready_ = true;
}

// その GPU の印を作る（コンテキストが動いているときだけ呼ぶ。今の GPU の選択は戻す）。
//   記録は専用の non-blocking のストリームへ（既定のストリームに記録すると他のストリームと同期してしまう）
void GpuFault::makeProbe(int dev)
{
    int prev = 0;
    if (cudaGetDevice(&prev) != cudaSuccess) { cudaGetLastError(); return; }
    Probe p;
    const bool ok = cudaSetDevice(dev) == cudaSuccess
                 && cudaStreamCreateWithFlags(&p.st, cudaStreamNonBlocking) == cudaSuccess
                 && cudaEventCreateWithFlags(&p.ev, cudaEventDisableTiming) == cudaSuccess
                 && cudaEventRecord(p.ev, p.st) == cudaSuccess;
    if (ok) probes_[dev] = p;
    else  { cudaGetLastError(); dropProbe(p); }
    if (cudaSetDevice(prev) != cudaSuccess) cudaGetLastError();
}

void GpuFault::dropProbe(Probe& p)
{
    if (p.ev) cudaEventDestroy(p.ev);
    if (p.st) cudaStreamDestroy(p.st);
    cudaGetLastError();
    p = Probe{};
}

QString GpuFault::check()
{
    if (!started_) start();
    if (!ready_) return {};
    for (int d = 0; d < int(probes_.size()); ++d) {
        Probe& p = probes_[d];
        if (!p.ev) {
            CUdevice cu = 0;
            unsigned flags = 0;
            int active = 0;
            if (cuDeviceGet(&cu, d) == CUDA_SUCCESS && cuDevicePrimaryCtxGetState(cu, &flags, &active) == CUDA_SUCCESS && active)
                makeProbe(d);
            continue;   // 作った回は問い合わせない
        }
        const cudaError_t e = cudaEventQuery(p.ev);
        if (e == cudaSuccess || e == cudaErrorNotReady) continue;
        cudaGetLastError();
        if (isSticky(e)) return QStringLiteral("GPU %1: %2").arg(d).arg(QString::fromUtf8(cudaGetErrorString(e)));
        dropProbe(p);   // コンテキストが片付いたなど（壊れたのではない）。動いていれば次に作り直す
    }
    return {};
}

GpuFault::~GpuFault()
{
    // 壊れていても消すだけ（失敗は無視。プロセスの終わりに後始末される）
    for (Probe& p : probes_) dropProbe(p);
}
