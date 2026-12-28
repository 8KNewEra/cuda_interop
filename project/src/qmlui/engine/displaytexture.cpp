#include "src/qmlui/engine/displaytexture.h"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d11.h>
#include <dxgi1_2.h>
#include <atomic>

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

bool DisplayTexture::create(ID3D11Device* dev, const QSize& sz, QString* why)
{
    release();
    auto fail = [&](const QString& m) { if (why) *why = m; release(); return false; };
    if (!dev || sz.isEmpty()) return fail("D3D11 のデバイスか大きさが無い");

    D3D11_TEXTURE2D_DESC td{};
    td.Width = UINT(sz.width());
    td.Height = UINT(sz.height());
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    // RENDER_TARGET も付ける（ドライバがメモリを圧縮して持ち、CUDA の書き込みが速い。d3d11planes.h）
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET;
    td.MiscFlags = D3D11_RESOURCE_MISC_SHARED_NTHANDLE | D3D11_RESOURCE_MISC_SHARED;
    HRESULT hr = dev->CreateTexture2D(&td, nullptr, &tex);
    if (FAILED(hr)) { tex = nullptr; return fail(hrText("CreateTexture2D（表示の組）", hr) + QString("。大きさ %1x%2").arg(sz.width()).arg(sz.height())); }
    size = sz;

    IDXGIResource1* r = nullptr;
    hr = tex->QueryInterface(__uuidof(IDXGIResource1), reinterpret_cast<void**>(&r));
    if (FAILED(hr)) return fail(hrText("IDXGIResource1", hr));
    HANDLE sh = nullptr;
    hr = r->CreateSharedHandle(nullptr, DXGI_SHARED_RESOURCE_READ | DXGI_SHARED_RESOURCE_WRITE, nullptr, &sh);
    r->Release();
    if (FAILED(hr)) return fail(hrText("IDXGIResource1::CreateSharedHandle", hr));

    cudaExternalMemoryHandleDesc md{};
    md.type = cudaExternalMemoryHandleTypeD3D11Resource;
    md.handle.win32.handle = sh;
    md.size = (unsigned long long)bytes(sz);
    md.flags = cudaExternalMemoryDedicated;
    cudaError_t e = cudaImportExternalMemory(&mem, &md);
    CloseHandle(sh);
    if (e != cudaSuccess) { mem = nullptr; return fail(cudaText("cudaImportExternalMemory（表示の組）", e)); }

    cudaExternalMemoryMipmappedArrayDesc ad{};
    ad.formatDesc = cudaCreateChannelDescHalf4();
    ad.extent = make_cudaExtent(size_t(sz.width()), size_t(sz.height()), 0);
    ad.flags = cudaArraySurfaceLoadStore;
    ad.numLevels = 1;
    e = cudaExternalMemoryGetMappedMipmappedArray(&mip, mem, &ad);
    if (e != cudaSuccess) { mip = nullptr; return fail(cudaText("cudaExternalMemoryGetMappedMipmappedArray（表示の組）", e)); }
    cudaArray_t arr = nullptr;
    e = cudaGetMipmappedArrayLevel(&arr, mip, 0);
    if (e != cudaSuccess) return fail(cudaText("cudaGetMipmappedArrayLevel（表示の組）", e));
    cudaResourceDesc rd{};
    rd.resType = cudaResourceTypeArray;
    rd.res.array.array = arr;
    e = cudaCreateSurfaceObject(&surf, &rd);
    if (e != cudaSuccess) { surf = 0; return fail(cudaText("cudaCreateSurfaceObject（表示の組）", e)); }
    static std::atomic<quint64> nextId{0};   // 組は GUI スレッド、HMD の絵は HMD のスレッドが作る
    id = ++nextId;
    return true;
}

void DisplayTexture::release()
{
    if (surf) cudaDestroySurfaceObject(surf);
    if (mip)  cudaFreeMipmappedArray(mip);
    if (mem)  cudaDestroyExternalMemory(mem);
    if (tex)  tex->Release();
    *this = DisplayTexture{};
}
