#include "cudadisplay.h"
#include "d3dswapchain.h"   // monoNowNs / hrText

#include <QDebug>
#include <cuda_d3d11_interop.h>
#include <atomic>

using Microsoft::WRL::ComPtr;

namespace {
// CUDA の戻り値を見る。失敗は最初の 5 回だけ出す（同じ場所で毎コマ失敗しても流れない）
bool ck(cudaError_t e, const char* what)
{
    if (e == cudaSuccess) return true;
    cudaGetLastError();
    static std::atomic<int> n{0};
    if (n.fetch_add(1) < 5) qWarning().noquote() << "[CUDA]" << what << "->" << cudaGetErrorString(e);
    return false;
}

QString cudaText(const char* what, cudaError_t e)
{
    return QString("%1: %2").arg(QString::fromLatin1(what), QString::fromLatin1(cudaGetErrorString(e)));
}
} // namespace

CudaDisplay::~CudaDisplay()
{
    if (cudaDev_ < 0) return;
    cudaSetDevice(cudaDev_);
    synchronize();
    releaseSlots();
    if (d3dReadSem_) cudaDestroyExternalSemaphore(d3dReadSem_);
    if (cudaWroteSem_) cudaDestroyExternalSemaphore(cudaWroteSem_);
    for (Ev& e : ev_) {
        if (e.a) cudaEventDestroy(e.a);
        if (e.b) cudaEventDestroy(e.b);
        if (e.c) cudaEventDestroy(e.c);
    }
    if (src_) cudaFree(src_);
    if (stream_) cudaStreamDestroy(stream_);
}

bool CudaDisplay::init(ID3D11Device* dev, IDXGIAdapter* adapter, ID3D11Device5* dev5, const ProtoOptions& o, QString* error)
{
    auto fail = [error](const QString& m) { if (error) *error = m; return false; };
    opt_ = o;
    dev_ = dev;
    srcFmt_  = o.src16 ? proto::SrcFormat::RGBA16 : proto::SrcFormat::RGBA8;
    dispFmt_ = o.disp16f ? proto::DispFormat::RGBA16F : proto::DispFormat::RGBA8;

    // D3D11 と同じ GPU
    int devId = -1;
    cudaError_t e = cudaD3D11GetDevice(&devId, adapter);
    if (e != cudaSuccess) return fail(cudaText("cudaD3D11GetDevice", e));
    e = cudaSetDevice(devId);
    if (e != cudaSuccess) return fail(cudaText("cudaSetDevice", e));
    cudaDev_ = devId;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, devId) == cudaSuccess) deviceName_ = QString::fromLatin1(prop.name);

    e = cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking);
    if (e != cudaSuccess) return fail(cudaText("cudaStreamCreateWithFlags", e));
    for (Ev& ev : ev_) {
        if (cudaEventCreate(&ev.a) != cudaSuccess || cudaEventCreate(&ev.b) != cudaSuccess
            || cudaEventCreate(&ev.c) != cudaSuccess)
            return fail("cudaEventCreate failed");
    }

    // 全解像度の元画像
    const size_t bpp = o.src16 ? 8 : 4;
    e = cudaMallocPitch(&src_, &srcPitch_, size_t(o.src.width()) * bpp, size_t(o.src.height()));
    if (e != cudaSuccess)
        return fail(cudaText("cudaMallocPitch (source)", e)
                    + QString(" [%1 MB]").arg(double(o.src.width()) * o.src.height() * bpp / 1048576.0, 0, 'f', 0));

    if (o.fence) {
        if (!dev5) return fail("ID3D11Device5 not available (shared fences need Windows 10 1703+)");
        if (!importFence(dev5, d3dRead_, d3dReadSem_, error)) return false;
        if (!importFence(dev5, cudaWrote_, cudaWroteSem_, error)) return false;
    }
    return true;
}

bool CudaDisplay::importFence(ID3D11Device5* dev5, ComPtr<ID3D11Fence>& fence, cudaExternalSemaphore_t& sem, QString* error)
{
    auto fail = [error](const QString& m) { if (error) *error = m; return false; };
    HRESULT hr = dev5->CreateFence(0, D3D11_FENCE_FLAG_SHARED, IID_PPV_ARGS(&fence));
    if (FAILED(hr)) return fail(hrText("CreateFence", hr));
    HANDLE h = nullptr;
    hr = fence->CreateSharedHandle(nullptr, GENERIC_ALL, nullptr, &h);
    if (FAILED(hr)) return fail(hrText("ID3D11Fence::CreateSharedHandle", hr));
    cudaExternalSemaphoreHandleDesc sd{};
    sd.type = cudaExternalSemaphoreHandleTypeD3D11Fence;
    sd.handle.win32.handle = h;
    const cudaError_t e = cudaImportExternalSemaphore(&sem, &sd);
    CloseHandle(h);   // CUDA は自分で参照を持つ
    if (e != cudaSuccess) return fail(cudaText("cudaImportExternalSemaphore (D3D11Fence)", e));
    return true;
}

void CudaDisplay::synchronize()
{
    if (stream_) ck(cudaStreamSynchronize(stream_), "cudaStreamSynchronize");
}

void CudaDisplay::releaseSlots()
{
    for (Slot& s : slots_) {
        if (s.surf) ck(cudaDestroySurfaceObject(s.surf), "cudaDestroySurfaceObject");
        if (s.res) ck(cudaGraphicsUnregisterResource(s.res), "cudaGraphicsUnregisterResource");
        if (s.mip) ck(cudaFreeMipmappedArray(s.mip), "cudaFreeMipmappedArray");
        if (s.mem) ck(cudaDestroyExternalMemory(s.mem), "cudaDestroyExternalMemory");
        s = Slot();
    }
}

cudaSurfaceObject_t CudaDisplay::surfaceFor(cudaArray_t arr)
{
    cudaResourceDesc rd{};
    rd.resType = cudaResourceTypeArray;
    rd.res.array.array = arr;
    cudaSurfaceObject_t surf = 0;
    if (!ck(cudaCreateSurfaceObject(&surf, &rd), "cudaCreateSurfaceObject")) return 0;
    return surf;
}

bool CudaDisplay::createSlot(Slot& s, QString* error)
{
    auto fail = [error](const QString& m) { if (error) *error = m; return false; };
    D3D11_TEXTURE2D_DESC td{};
    td.Width = UINT(size_.width());
    td.Height = UINT(size_.height());
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = dxgiFormat();
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
    td.MiscFlags = opt_.fence ? (D3D11_RESOURCE_MISC_SHARED_NTHANDLE | D3D11_RESOURCE_MISC_SHARED) : 0;
    HRESULT hr = dev_->CreateTexture2D(&td, nullptr, &s.tex);
    if (FAILED(hr)) return fail(hrText("CreateTexture2D (display)", hr));

    if (!opt_.fence) {
        const cudaError_t e = cudaGraphicsD3D11RegisterResource(&s.res, s.tex.Get(), cudaGraphicsRegisterFlagsSurfaceLoadStore);
        if (e != cudaSuccess) return fail(cudaText("cudaGraphicsD3D11RegisterResource", e));
        return true;
    }

    ComPtr<IDXGIResource1> r;
    if (FAILED(s.tex.As(&r))) return fail("IDXGIResource1 not available");
    HANDLE h = nullptr;
    hr = r->CreateSharedHandle(nullptr, DXGI_SHARED_RESOURCE_READ | DXGI_SHARED_RESOURCE_WRITE, nullptr, &h);
    if (FAILED(hr)) return fail(hrText("IDXGIResource1::CreateSharedHandle", hr));
    cudaExternalMemoryHandleDesc md{};
    md.type = cudaExternalMemoryHandleTypeD3D11Resource;
    md.handle.win32.handle = h;
    md.size = (unsigned long long)size_.width() * size_.height() * (half() ? 8 : 4);
    md.flags = cudaExternalMemoryDedicated;
    cudaError_t e = cudaImportExternalMemory(&s.mem, &md);
    CloseHandle(h);
    if (e != cudaSuccess) return fail(cudaText("cudaImportExternalMemory (D3D11Resource)", e));

    cudaExternalMemoryMipmappedArrayDesc ad{};
    ad.offset = 0;
    ad.formatDesc = half() ? cudaCreateChannelDescHalf4() : cudaCreateChannelDesc<uchar4>();
    ad.extent = make_cudaExtent(size_t(size_.width()), size_t(size_.height()), 0);
    ad.flags = cudaArraySurfaceLoadStore;
    ad.numLevels = 1;
    e = cudaExternalMemoryGetMappedMipmappedArray(&s.mip, s.mem, &ad);
    if (e != cudaSuccess) return fail(cudaText("cudaExternalMemoryGetMappedMipmappedArray", e));
    cudaArray_t arr = nullptr;
    e = cudaGetMipmappedArrayLevel(&arr, s.mip, 0);
    if (e != cudaSuccess) return fail(cudaText("cudaGetMipmappedArrayLevel", e));
    s.surf = surfaceFor(arr);
    if (!s.surf) return fail("cudaCreateSurfaceObject failed");
    return true;
}

bool CudaDisplay::resize(const QSize& dispPx, QString* error)
{
    cudaSetDevice(cudaDev_);
    synchronize();
    releaseSlots();
    size_ = dispPx;
    ++generation_;
    for (Slot& s : slots_)
        if (!createSlot(s, error)) return false;
    return true;
}

bool CudaDisplay::write(qint64 frame, int slot, double* cpuMs)
{
    const qint64 t0 = monoNowNs();
    Slot& s = slots_[slot];
    bool ok = true;
    bool mapped = false;

    if (opt_.fence) {
        if (s.readValue) {   // D3D11 がこの slot を読み終えるまで（GPU の上で待つ。CPU は止めない）
            cudaExternalSemaphoreWaitParams wp{};
            wp.params.fence.value = s.readValue;
            ok = ck(cudaWaitExternalSemaphoresAsync(&d3dReadSem_, &wp, 1, stream_), "cudaWaitExternalSemaphoresAsync");
        }
    } else {
        // D3D11 がこの slot を読み終えるまで待つのはドライバの仕事（ここで CPU が待たされることがある）
        mapped = ck(cudaGraphicsMapResources(1, &s.res, stream_), "cudaGraphicsMapResources");
        cudaArray_t arr = nullptr;
        ok = mapped && ck(cudaGraphicsSubResourceGetMappedArray(&arr, s.res, 0, 0), "cudaGraphicsSubResourceGetMappedArray");
        if (ok && arr != s.mappedArr) {   // map ごとに配列が変わることがある（変わったときだけ作り直す）
            if (s.surf) ck(cudaDestroySurfaceObject(s.surf), "cudaDestroySurfaceObject");
            s.surf = surfaceFor(arr);
            s.mappedArr = s.surf ? arr : nullptr;
        }
    }

    Ev& ev = ev_[frame % kEv];
    if (ok && s.surf) {
        ck(cudaEventRecord(ev.a, stream_), "cudaEventRecord");
        if (opt_.animate || !srcDrawn_) {
            proto::drawPattern(src_, srcPitch_, opt_.src.width(), opt_.src.height(), srcFmt_, frame, stream_);
            srcDrawn_ = true;
        }
        ck(cudaEventRecord(ev.b, stream_), "cudaEventRecord");
        proto::downscale(src_, srcPitch_, opt_.src.width(), opt_.src.height(), srcFmt_,
                         s.surf, size_.width(), size_.height(), dispFmt_, stream_);
        ok = ck(cudaGetLastError(), "kernel launch");
        ck(cudaEventRecord(ev.c, stream_), "cudaEventRecord");
        ev.frame = frame;
        ev.pending = true;
    }

    if (opt_.fence) {
        cudaExternalSemaphoreSignalParams sp{};
        sp.params.fence.value = ++cudaWroteValue_;
        if (ck(cudaSignalExternalSemaphoresAsync(&cudaWroteSem_, &sp, 1, stream_), "cudaSignalExternalSemaphoresAsync"))
            s.writtenValue = cudaWroteValue_;
        // WDDM は CUDA の命令をためてから GPU へ出すことがある。D3D11 が待つ合図をすぐ GPU へ出させる
        cudaStreamQuery(stream_);
    } else if (mapped) {
        ok = ck(cudaGraphicsUnmapResources(1, &s.res, stream_), "cudaGraphicsUnmapResources") && ok;
    }

    if (cpuMs) *cpuMs = double(monoNowNs() - t0) / 1e6;
    return ok;
}

void CudaDisplay::d3dWaitWritten(ID3D11DeviceContext4* ctx, int slot)
{
    if (!opt_.fence || !ctx) return;
    const Slot& s = slots_[slot];
    if (s.writtenValue) ctx->Wait(cudaWrote_.Get(), s.writtenValue);
}

void CudaDisplay::d3dSignalRead(ID3D11DeviceContext4* ctx, int slot)
{
    if (!opt_.fence || !ctx) return;
    ctx->Signal(d3dRead_.Get(), ++d3dReadValue_);
    slots_[slot].readValue = d3dReadValue_;
}

bool CudaDisplay::takeTiming(Timing& t)
{
    int oldest = -1;
    for (int i = 0; i < kEv; ++i)
        if (ev_[i].pending && (oldest < 0 || ev_[i].frame < ev_[oldest].frame)) oldest = i;
    if (oldest < 0) return false;
    Ev& ev = ev_[oldest];
    if (cudaEventQuery(ev.c) != cudaSuccess) { cudaGetLastError(); return false; }
    float g = -1.f, d = -1.f;
    if (cudaEventElapsedTime(&g, ev.a, ev.b) != cudaSuccess) { cudaGetLastError(); g = -1.f; }
    if (cudaEventElapsedTime(&d, ev.b, ev.c) != cudaSuccess) { cudaGetLastError(); d = -1.f; }
    ev.pending = false;
    t.frame = ev.frame;
    t.genMs = g;
    t.downMs = d;
    return true;
}
