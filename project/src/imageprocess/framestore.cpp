#include "src/imageprocess/framestore.h"
#include "src/main/apicheck.h"   // CUDA_OK

#include <QDebug>

bool FrameStore::ensure(int w, int h, bool rgba16)
{
    if (valid() && w == w_ && h == h_ && rgba16 == rgba16_) return true;
    release();
    if (w <= 0 || h <= 0) return false;
    w_ = w; h_ = h; rgba16_ = rgba16;
    if (!makePlane(in_) || !makePlane(proc_)) {
        qWarning().noquote() << QString("[FrameStore] 全解像度の画像を確保できない（%1x%2 %3 × 2、表示用 GPU のメモリ不足）")
                                    .arg(w).arg(h).arg(rgba16 ? "RGBA16" : "RGBA8");
        release();
        return false;
    }
    return true;
}

bool FrameStore::adopt(cudaArray_t in, cudaArray_t proc, int w, int h, bool rgba16)
{
    release();
    if (!in || !proc || w <= 0 || h <= 0) return false;
    owns_ = false;
    w_ = w; h_ = h; rgba16_ = rgba16;
    in_.array = in;
    proc_.array = proc;
    if (!makeObjects(in_) || !makeObjects(proc_)) {
        release();
        return false;
    }
    return true;
}

void FrameStore::release()
{
    freePlane(in_);
    freePlane(proc_);
    w_ = h_ = 0;
    rgba16_ = false;
    owns_ = true;
}

bool FrameStore::makePlane(Plane& p)
{
    const cudaChannelFormatDesc fmt = rgba16_ ? cudaCreateChannelDesc<ushort4>() : cudaCreateChannelDesc<uchar4>();
    if (!CUDA_OK(cudaMallocArray(&p.array, &fmt, size_t(w_), size_t(h_), cudaArraySurfaceLoadStore))) {
        p.array = nullptr;
        return false;
    }
    return makeObjects(p);
}

bool FrameStore::makeObjects(Plane& p)
{
    cudaResourceDesc rd = {};
    rd.resType = cudaResourceTypeArray;
    rd.res.array.array = p.array;
    if (!CUDA_OK(cudaCreateSurfaceObject(&p.surf, &rd))) { p.surf = 0; return false; }

    cudaTextureDesc td = {};
    td.addressMode[0]   = cudaAddressModeClamp;
    td.addressMode[1]   = cudaAddressModeClamp;
    td.filterMode       = cudaFilterModePoint;
    td.readMode         = cudaReadModeElementType;
    td.normalizedCoords = 0;
    if (!CUDA_OK(cudaCreateTextureObject(&p.tex, &rd, &td, nullptr))) { p.tex = 0; return false; }

    td.filterMode = cudaFilterModeLinear;
    td.readMode   = cudaReadModeNormalizedFloat;
    if (!CUDA_OK(cudaCreateTextureObject(&p.texLinear, &rd, &td, nullptr))) { p.texLinear = 0; return false; }
    return true;
}

void FrameStore::freePlane(Plane& p)
{
    if (p.texLinear) CUDA_OK(cudaDestroyTextureObject(p.texLinear));
    if (p.tex)   CUDA_OK(cudaDestroyTextureObject(p.tex));
    if (p.surf)  CUDA_OK(cudaDestroySurfaceObject(p.surf));
    if (p.array && owns_) CUDA_OK(cudaFreeArray(p.array));
    p = Plane{};
}
