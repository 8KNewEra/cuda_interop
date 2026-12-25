#include "src/imageprocess/framestore.h"
#include "src/main/apicheck.h"   // CUDA_OK

#include <QDebug>

bool FrameStore::ensure(int w, int h, bool rgba16, bool hdr)
{
    if (valid() && owns_ && w == grid_.w && h == grid_.h && rgba16 == rgba16_ && hdr == hdr_) return true;
    release();
    if (w <= 0 || h <= 0 || !splitFits(w, h)) return false;
    grid_ = splitGrid(w, h);
    rgba16_ = rgba16;
    hdr_ = hdr;
    if (!makeArrays(in_, hdr) || !makeArrays(proc_, hdr) || !makeObjects(in_, hdr) || !makeObjects(proc_, hdr)) {
        qWarning().noquote() << QString("[FrameStore] 全解像度の画像を確保できない（%1x%2 %3 × 2、表示用 GPU のメモリ不足）")
                                    .arg(w).arg(h).arg(hdr ? "RGBA16F" : rgba16 ? "RGBA16" : "RGBA8");
        release();
        return false;
    }
    return true;
}

bool FrameStore::adopt(const cudaArray_t* in, const cudaArray_t* proc, int w, int h, bool rgba16, bool hdr)
{
    release();
    if (!in || !proc || w <= 0 || h <= 0 || !splitFits(w, h)) return false;
    owns_ = false;
    grid_ = splitGrid(w, h);
    rgba16_ = rgba16;
    hdr_ = hdr;
    for (int i = 0; i < grid_.count(); i++) {
        if (!in[i] || !proc[i]) { release(); return false; }
        in_.array[i] = in[i];
        proc_.array[i] = proc[i];
    }
    if (!makeObjects(in_, hdr) || !makeObjects(proc_, hdr)) {
        release();
        return false;
    }
    return true;
}

bool FrameStore::ensureSdr()
{
    if (hasSdr()) return true;
    if (!valid()) return false;
    if (makeArrays(sdr_, false) && makeObjects(sdr_, false)) return true;
    releaseSdr();
    return false;
}

void FrameStore::release()
{
    freePlane(in_, owns_);
    freePlane(proc_, owns_);
    releaseSdr();
    grid_ = SplitGrid{};
    rgba16_ = false;
    hdr_ = false;
    owns_ = true;
}

// 面ごとに確保する（大きさは SplitGrid の面の幅・高さ）
bool FrameStore::makeArrays(Plane& p, bool half)
{
    const cudaChannelFormatDesc fmt = half ? cudaCreateChannelDescHalf4() : rgba16_ ? cudaCreateChannelDesc<ushort4>() : cudaCreateChannelDesc<uchar4>();
    for (int i = 0; i < grid_.count(); i++) {
        if (!CUDA_OK(cudaMallocArray(&p.array[i], &fmt, size_t(grid_.planeW(i)), size_t(grid_.planeH(i)),
                                     cudaArraySurfaceLoadStore))) {
            p.array[i] = nullptr;
            return false;
        }
    }
    return true;
}

// 面ごとの surface・texture object を作り、分け方と一緒に束ねる
bool FrameStore::makeObjects(Plane& p, bool half)
{
    p.surf.g = p.tex.g = p.texLinear.g = grid_;
    for (int i = 0; i < grid_.count(); i++) {
        cudaResourceDesc rd = {};
        rd.resType = cudaResourceTypeArray;
        rd.res.array.array = p.array[i];
        if (!CUDA_OK(cudaCreateSurfaceObject(&p.surf.s[i], &rd))) { p.surf.s[i] = 0; return false; }

        cudaTextureDesc td = {};
        td.addressMode[0]   = cudaAddressModeClamp;
        td.addressMode[1]   = cudaAddressModeClamp;
        td.filterMode       = cudaFilterModePoint;
        td.readMode         = cudaReadModeElementType;
        td.normalizedCoords = 0;
        if (!CUDA_OK(cudaCreateTextureObject(&p.tex.t[i], &rd, &td, nullptr))) { p.tex.t[i] = 0; return false; }

        td.filterMode = cudaFilterModeLinear;
        td.readMode   = half ? cudaReadModeElementType : cudaReadModeNormalizedFloat;   // RGBA16F はそのまま float で読める
        if (!CUDA_OK(cudaCreateTextureObject(&p.texLinear.t[i], &rd, &td, nullptr))) { p.texLinear.t[i] = 0; return false; }
    }
    return true;
}

void FrameStore::freePlane(Plane& p, bool owned)
{
    for (int i = 0; i < kSplitMaxPlanes; i++) {
        if (p.texLinear.t[i]) CUDA_OK(cudaDestroyTextureObject(p.texLinear.t[i]));
        if (p.tex.t[i])       CUDA_OK(cudaDestroyTextureObject(p.tex.t[i]));
        if (p.surf.s[i])      CUDA_OK(cudaDestroySurfaceObject(p.surf.s[i]));
        if (p.array[i] && owned) CUDA_OK(cudaFreeArray(p.array[i]));
    }
    p = Plane{};
}
