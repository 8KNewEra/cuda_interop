#include "src/qmlui/present/hdrdisplay.h"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <cwchar>
#include <vector>

using Microsoft::WRL::ComPtr;

namespace {
// Windows の設定の「SDR コンテンツの明るさ」（nit）。取れなければ 0
float sdrWhiteNit(const wchar_t* gdiName)
{
    UINT32 np = 0, nm = 0;
    if (GetDisplayConfigBufferSizes(QDC_ONLY_ACTIVE_PATHS, &np, &nm) != ERROR_SUCCESS) return 0;
    std::vector<DISPLAYCONFIG_PATH_INFO> paths(np);
    std::vector<DISPLAYCONFIG_MODE_INFO> modes(nm);
    if (QueryDisplayConfig(QDC_ONLY_ACTIVE_PATHS, &np, paths.data(), &nm, modes.data(), nullptr) != ERROR_SUCCESS) return 0;
    for (UINT32 i = 0; i < np; ++i) {
        DISPLAYCONFIG_SOURCE_DEVICE_NAME src{};
        src.header.type = DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME;
        src.header.size = sizeof(src);
        src.header.adapterId = paths[i].sourceInfo.adapterId;
        src.header.id = paths[i].sourceInfo.id;
        if (DisplayConfigGetDeviceInfo(&src.header) != ERROR_SUCCESS || std::wcscmp(src.viewGdiDeviceName, gdiName) != 0) continue;
        struct { DISPLAYCONFIG_DEVICE_INFO_HEADER header; ULONG level; } w{};   // DISPLAYCONFIG_SDR_WHITE_LEVEL（1000 = 80 nit）
        w.header.type = static_cast<DISPLAYCONFIG_DEVICE_INFO_TYPE>(11);        // DISPLAYCONFIG_DEVICE_INFO_GET_SDR_WHITE_LEVEL
        w.header.size = sizeof(w);
        w.header.adapterId = paths[i].targetInfo.adapterId;
        w.header.id = paths[i].targetInfo.id;
        if (DisplayConfigGetDeviceInfo(&w.header) == ERROR_SUCCESS) return float(w.level) * 80.0f / 1000.0f;
    }
    return 0;
}

HdrDisplay::State query(IDXGIFactory1* f, HMONITOR mon)
{
    HdrDisplay::State s;
    ComPtr<IDXGIAdapter1> a;
    for (UINT i = 0; f->EnumAdapters1(i, a.ReleaseAndGetAddressOf()) == S_OK; ++i) {
        ComPtr<IDXGIOutput> o;
        for (UINT j = 0; a->EnumOutputs(j, o.ReleaseAndGetAddressOf()) == S_OK; ++j) {
            ComPtr<IDXGIOutput6> o6;
            DXGI_OUTPUT_DESC1 d{};
            if (FAILED(o.As(&o6)) || FAILED(o6->GetDesc1(&d)) || d.Monitor != mon) continue;
            s.hdrOn = d.ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
            s.maxNit = d.MaxLuminance;
            if (s.hdrOn) s.sdrWhiteNit = sdrWhiteNit(d.DeviceName);
            return s;
        }
    }
    return s;
}
} // namespace

struct HdrDisplay::D
{
    ComPtr<IDXGIFactory1> factory;   // 古くなった（IsCurrent が false）ら作り直す。古いままだと前の状態を返し続ける
    HMONITOR mon = nullptr;
};

HdrDisplay::HdrDisplay() : d_(new D) {}
HdrDisplay::~HdrDisplay() { delete d_; }

bool HdrDisplay::poll(void* hwnd, bool force)
{
    const HMONITOR mon = MonitorFromWindow(static_cast<HWND>(hwnd), MONITOR_DEFAULTTONEAREST);
    const bool stale = !d_->factory || !d_->factory->IsCurrent();
    if (!force && !stale && mon == d_->mon) return false;
    if (stale && FAILED(CreateDXGIFactory1(IID_PPV_ARGS(d_->factory.ReleaseAndGetAddressOf())))) return false;
    d_->mon = mon;
    const State s = query(d_->factory.Get(), mon);
    if (s == state_) return false;
    state_ = s;
    return true;
}
