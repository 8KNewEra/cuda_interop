#include "src/imageprocess/d3d11planes.h"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d11.h>
#include <dxgi1_2.h>
#include <cstring>

namespace {
QString hrText(const char* what, HRESULT hr)
{
    return QString("%1 失敗 (hr=0x%2)").arg(what).arg(quint32(hr), 8, 16, QChar('0'));
}
QString cudaText(const char* what, cudaError_t e)
{
    return QString("%1 失敗 (%2)").arg(what, cudaGetErrorString(e));
}
}

// CUDA のデバイスと同じアダプタ（LUID）に D3D11 のデバイスを作る
bool D3D11Planes::ensureDevice(int cudaDevice, QString* error)
{
    if (dev_ && devFor_ == cudaDevice) return true;
    destroyDevice();

    cudaDeviceProp prop{};
    const cudaError_t ce = cudaGetDeviceProperties(&prop, cudaDevice);
    if (ce != cudaSuccess) { if (error) *error = cudaText("cudaGetDeviceProperties", ce); return false; }

    IDXGIFactory1* factory = nullptr;
    HRESULT hr = CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory));
    if (FAILED(hr)) { if (error) *error = hrText("CreateDXGIFactory1", hr); return false; }
    IDXGIAdapter1* found = nullptr;
    for (UINT i = 0;; ++i) {
        IDXGIAdapter1* a = nullptr;
        if (factory->EnumAdapters1(i, &a) == DXGI_ERROR_NOT_FOUND) break;
        DXGI_ADAPTER_DESC1 d{};
        if (SUCCEEDED(a->GetDesc1(&d)) && std::memcmp(&d.AdapterLuid, prop.luid, sizeof(LUID)) == 0) { found = a; break; }
        a->Release();
    }
    factory->Release();
    if (!found) { if (error) *error = QString("CUDA のデバイス %1 と同じ LUID のアダプタが無い").arg(cudaDevice); return false; }

    const D3D_FEATURE_LEVEL levels[] = { D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0 };
    hr = D3D11CreateDevice(found, D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0, levels, 2, D3D11_SDK_VERSION, &dev_, nullptr, nullptr);
    found->Release();
    if (FAILED(hr)) { dev_ = nullptr; if (error) *error = hrText("D3D11CreateDevice", hr); return false; }
    devFor_ = cudaDevice;
    return true;
}

void D3D11Planes::destroyDevice()
{
    if (dev_) { dev_->Release(); dev_ = nullptr; }
    devFor_ = -1;
}

bool D3D11Planes::create(int cudaDevice, int w, int h, bool rgba16, bool bindUav, QString* error, bool hdrIn)
{
    release();
    if (!splitFits(w, h)) {
        if (error) *error = QString("%1x%2 は 2×2 の面（1 辺 %3 まで）に収まらない").arg(w).arg(h).arg(kSplitMaxEdge);
        return false;
    }
    if (!ensureDevice(cudaDevice, error)) return false;
    auto fail = [&](const QString& m) { if (error) *error = m; release(); return false; };

    const SplitGrid g = splitGrid(w, h);
    for (int img = 0; img < 2; img++) {
        const bool half = hdrIn && img == 0;   // 入力だけ RGBA16F
        for (int i = 0; i < g.count(); i++) {
            Plane& p = planes_[img][i];
            const int pw = g.planeW(i), ph = g.planeH(i);
            D3D11_TEXTURE2D_DESC td{};
            td.Width = UINT(pw);
            td.Height = UINT(ph);
            td.MipLevels = 1;
            td.ArraySize = 1;
            td.Format = half ? DXGI_FORMAT_R16G16B16A16_FLOAT : rgba16 ? DXGI_FORMAT_R16G16B16A16_UNORM : DXGI_FORMAT_R8G8B8A8_UNORM;
            td.SampleDesc.Count = 1;
            td.Usage = D3D11_USAGE_DEFAULT;
            td.BindFlags = D3D11_BIND_SHADER_RESOURCE | (bindUav ? D3D11_BIND_UNORDERED_ACCESS : D3D11_BIND_RENDER_TARGET);
            td.MiscFlags = D3D11_RESOURCE_MISC_SHARED_NTHANDLE | D3D11_RESOURCE_MISC_SHARED;
            HRESULT hr = dev_->CreateTexture2D(&td, nullptr, &p.tex);
            if (FAILED(hr)) { p.tex = nullptr; return fail(hrText("CreateTexture2D（全解像度）", hr)); }

            IDXGIResource1* r = nullptr;
            hr = p.tex->QueryInterface(__uuidof(IDXGIResource1), reinterpret_cast<void**>(&r));
            if (FAILED(hr)) return fail(hrText("IDXGIResource1", hr));
            HANDLE sh = nullptr;
            hr = r->CreateSharedHandle(nullptr, DXGI_SHARED_RESOURCE_READ | DXGI_SHARED_RESOURCE_WRITE, nullptr, &sh);
            r->Release();
            if (FAILED(hr)) return fail(hrText("IDXGIResource1::CreateSharedHandle", hr));

            cudaExternalMemoryHandleDesc md{};
            md.type = cudaExternalMemoryHandleTypeD3D11Resource;
            md.handle.win32.handle = sh;
            md.size = (unsigned long long)pw * ph * (rgba16 ? 8 : 4);
            md.flags = cudaExternalMemoryDedicated;
            cudaError_t e = cudaImportExternalMemory(&p.mem, &md);
            CloseHandle(sh);
            if (e != cudaSuccess) { p.mem = nullptr; return fail(cudaText("cudaImportExternalMemory (D3D11Resource)", e)); }

            cudaExternalMemoryMipmappedArrayDesc ad{};
            ad.offset = 0;
            ad.formatDesc = half ? cudaCreateChannelDescHalf4() : rgba16 ? cudaCreateChannelDesc<ushort4>() : cudaCreateChannelDesc<uchar4>();
            ad.extent = make_cudaExtent(size_t(pw), size_t(ph), 0);
            ad.flags = cudaArraySurfaceLoadStore;
            ad.numLevels = 1;
            e = cudaExternalMemoryGetMappedMipmappedArray(&p.mip, p.mem, &ad);
            if (e != cudaSuccess) { p.mip = nullptr; return fail(cudaText("cudaExternalMemoryGetMappedMipmappedArray", e)); }
            e = cudaGetMipmappedArrayLevel(&p.array, p.mip, 0);
            if (e != cudaSuccess) { p.array = nullptr; return fail(cudaText("cudaGetMipmappedArrayLevel", e)); }
            arrays_[img][i] = p.array;
        }
    }
    return true;
}

void D3D11Planes::release()
{
    bool released = false;
    for (int img = 0; img < 2; img++) {
        for (Plane& p : planes_[img]) {
            if (p.mip) cudaFreeMipmappedArray(p.mip);
            if (p.mem) cudaDestroyExternalMemory(p.mem);
            if (p.tex) { p.tex->Release(); released = true; }
            p = Plane{};
        }
        for (cudaArray_t& a : arrays_[img]) a = nullptr;
    }
    // D3D11 は Release したテクスチャの実体を、そのデバイスの immediate context が Flush するまで残す（遅延破棄）。
    //   このデバイスは描画に使わず Flush されないので、ここで Flush しないとファイルを開き直すたびに VRAM が残る
    if (released && dev_) {
        ID3D11DeviceContext* ctx = nullptr;
        dev_->GetImmediateContext(&ctx);
        if (ctx) { ctx->Flush(); ctx->Release(); }
    }
}
