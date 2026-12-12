#include "src/imageprocess/gpuprocpool.h"
#include "src/main/apicheck.h"

CUDA_ImageProcess& GpuProcPool::at(int dev)
{
    auto& p = procs_[dev];
    if (!p) p = std::make_unique<CUDA_ImageProcess>();
    return *p;
}

qint64 GpuProcPool::bufBytes(int dev) const
{
    qint64 n = 0;
    for (const auto& [d, p] : procs_)
        if (dev < 0 || d == dev) n += p->proc_buf_bytes();
    return n;
}

void GpuProcPool::releaseAll()
{
    if (procs_.empty()) return;
    int cur = -1;
    if (!CUDA_OK(cudaGetDevice(&cur))) cur = -1;
    for (auto& [d, p] : procs_) {
        if (cur >= 0 && d != cur) CUDA_OK(cudaSetDevice(d));   // 確保した GPU で放す
        p->proc_release();
    }
    if (cur >= 0) CUDA_OK(cudaSetDevice(cur));
    procs_.clear();
}
