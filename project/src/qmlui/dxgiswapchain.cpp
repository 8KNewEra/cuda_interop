#include "src/qmlui/dxgiswapchain.h"

#include <QDebug>
#include <algorithm>
#include <cstring>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d11.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#pragma comment(lib, "d3d11.lib")
#pragma comment(lib, "dxgi.lib")

using Microsoft::WRL::ComPtr;

namespace {
QString hrText(const char* what, HRESULT hr)
{
    return QString("%1 0x%2").arg(QString::fromLatin1(what)).arg(quint32(hr), 8, 16, QChar('0'));
}

// 窓があるモニターをつないでいる GPU
ComPtr<IDXGIAdapter1> adapterOfWindow(IDXGIFactory1* f, HWND hwnd)
{
    const HMONITOR mon = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
    for (UINT i = 0;; ++i) {
        ComPtr<IDXGIAdapter1> a;
        if (f->EnumAdapters1(i, &a) == DXGI_ERROR_NOT_FOUND) return nullptr;
        for (UINT j = 0;; ++j) {
            ComPtr<IDXGIOutput> o;
            if (a->EnumOutputs(j, &o) == DXGI_ERROR_NOT_FOUND) break;
            DXGI_OUTPUT_DESC od{};
            o->GetDesc(&od);
            if (od.Monitor == mon) return a;
        }
    }
}
} // namespace

struct DxgiSwapChain::D
{
    ComPtr<ID3D11Device>        dev;
    ComPtr<ID3D11DeviceContext> ctx;
    ComPtr<IDXGISwapChain2>     sc;
    ComPtr<ID3D11Texture2D>     canvas;
    HANDLE      waitable = nullptr;
    DXGI_FORMAT fmt = DXGI_FORMAT_R10G10B10A2_UNORM;
    UINT        flags = DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT;
    bool        vsync = true;
    bool        tearing = false;
    QSize       size;
    QString     adapterName;
    QString     adapterChoice;
};

DxgiSwapChain::DxgiSwapChain() : d_(new D) {}

DxgiSwapChain::~DxgiSwapChain()
{
    if (d_->waitable) CloseHandle(d_->waitable);
    delete d_;
}

bool DxgiSwapChain::create(void* hwndPtr, quint64 adapterLuid, bool tenBit, bool vsync, const QSize& px, QString* error)
{
    auto fail = [error](const QString& m) { if (error) *error = m; return false; };
    const HWND hwnd = static_cast<HWND>(hwndPtr);

    // ---- GPU ----
    ComPtr<IDXGIFactory4> f4;
    HRESULT hr = CreateDXGIFactory1(IID_PPV_ARGS(&f4));
    if (FAILED(hr)) return fail(hrText("CreateDXGIFactory1", hr));
    ComPtr<IDXGIAdapter1> adapter;
    if (adapterLuid) {
        LUID luid{};
        std::memcpy(&luid, &adapterLuid, sizeof(luid));
        f4->EnumAdapterByLuid(luid, IID_PPV_ARGS(&adapter));
        d_->adapterChoice = QStringLiteral("engine の CUDA と同じ GPU");
    }
    if (!adapter) {
        adapter = adapterOfWindow(f4.Get(), hwnd);
        d_->adapterChoice = QStringLiteral("窓のモニターの GPU");
    }
    hr = D3D11CreateDevice(adapter.Get(), adapter ? D3D_DRIVER_TYPE_UNKNOWN : D3D_DRIVER_TYPE_HARDWARE, nullptr, 0,
                           nullptr, 0, D3D11_SDK_VERSION, &d_->dev, nullptr, &d_->ctx);
    if (FAILED(hr)) return fail(hrText("D3D11CreateDevice", hr));
    if (adapter) {
        DXGI_ADAPTER_DESC1 ad{};
        adapter->GetDesc1(&ad);
        d_->adapterName = QString::fromWCharArray(ad.Description);
    }

    // ---- スワップチェーン ----
    d_->fmt = tenBit ? DXGI_FORMAT_R10G10B10A2_UNORM : DXGI_FORMAT_R8G8B8A8_UNORM;
    d_->vsync = vsync;
    ComPtr<IDXGIDevice> dxgiDev;
    d_->dev.As(&dxgiDev);
    ComPtr<IDXGIAdapter> scAdapter;
    dxgiDev->GetAdapter(&scAdapter);
    ComPtr<IDXGIFactory2> factory;
    scAdapter->GetParent(IID_PPV_ARGS(&factory));
    if (!vsync) {   // vsync オフ: ティアリングを許す（使えれば）
        ComPtr<IDXGIFactory5> f5;
        BOOL allow = FALSE;
        if (SUCCEEDED(factory.As(&f5))
            && SUCCEEDED(f5->CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING, &allow, sizeof(allow))) && allow) {
            d_->tearing = true;
            d_->flags |= DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING;
        }
    }
    d_->size = QSize((std::max)(1, px.width()), (std::max)(1, px.height()));
    DXGI_SWAP_CHAIN_DESC1 sd{};
    sd.Width = UINT(d_->size.width());
    sd.Height = UINT(d_->size.height());
    sd.Format = d_->fmt;
    sd.SampleDesc.Count = 1;
    sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    sd.BufferCount = 2;
    sd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    sd.AlphaMode = DXGI_ALPHA_MODE_IGNORE;
    sd.Flags = d_->flags;
    ComPtr<IDXGISwapChain1> sc1;
    hr = factory->CreateSwapChainForHwnd(d_->dev.Get(), hwnd, &sd, nullptr, nullptr, &sc1);
    if (FAILED(hr)) return fail(hrText("CreateSwapChainForHwnd", hr));
    factory->MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER);
    if (FAILED(sc1.As(&d_->sc))) return fail("IDXGISwapChain2 が無い");
    if (FAILED(d_->sc->SetMaximumFrameLatency(1)))   // 待ち行列が 1 枚にならない（待機ハンドルの合図の意味が変わる）
        qWarning() << "[present] SetMaximumFrameLatency(1) に失敗";
    d_->waitable = d_->sc->GetFrameLatencyWaitableObject();
    if (!d_->waitable) return fail("待機ハンドルを取れない");
    ComPtr<IDXGISwapChain3> sc3;
    if (SUCCEEDED(d_->sc.As(&sc3))) sc3->SetColorSpace1(DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709);   // SDR

    if (!createCanvas()) return fail("canvas を作れない");
    return true;
}

bool DxgiSwapChain::createCanvas()
{
    d_->canvas.Reset();
    D3D11_TEXTURE2D_DESC td{};
    td.Width = UINT(d_->size.width());
    td.Height = UINT(d_->size.height());
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = d_->fmt;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
    return SUCCEEDED(d_->dev->CreateTexture2D(&td, nullptr, &d_->canvas));
}

bool DxgiSwapChain::resize(const QSize& px)
{
    if (px.width() <= 0 || px.height() <= 0) return false;
    if (px == d_->size && d_->canvas) return true;
    d_->canvas.Reset();
    const HRESULT hr = d_->sc->ResizeBuffers(0, UINT(px.width()), UINT(px.height()), DXGI_FORMAT_UNKNOWN, d_->flags);
    if (FAILED(hr)) {
        qWarning().noquote() << "[present]" << hrText("ResizeBuffers", hr);
        return false;
    }
    d_->size = px;
    return createCanvas();
}

bool DxgiSwapChain::present()
{
    ComPtr<ID3D11Texture2D> bb;
    d_->sc->GetBuffer(0, IID_PPV_ARGS(&bb));
    if (bb && d_->canvas) d_->ctx->CopyResource(bb.Get(), d_->canvas.Get());
    bb.Reset();
    const UINT interval = d_->vsync ? 1 : 0;
    const UINT flags = (!d_->vsync && d_->tearing) ? DXGI_PRESENT_ALLOW_TEARING : 0;
    const HRESULT hr = d_->sc->Present(interval, flags);
    if (FAILED(hr)) {
        qWarning().noquote() << "[present]" << hrText("Present", hr);
        return false;
    }
    return true;
}

// QueryPerformanceCounter の値を mono_now_ns（std::chrono::steady_clock。MSVC では同じカウンタを同じ式で ns にする）の時計へ
static qint64 qpcToMonoNs(long long qpc)
{
    if (qpc <= 0) return 0;
    static const long long freq = [] { LARGE_INTEGER f; QueryPerformanceFrequency(&f); return f.QuadPart; }();
    if (freq <= 0) return 0;
    const long long whole = (qpc / freq) * 1000000000LL;
    const long long part  = (qpc % freq) * 1000000000LL / freq;
    return whole + part;
}

DxgiSwapChain::Stats DxgiSwapChain::stats() const
{
    Stats s;
    if (!d_->sc) return s;
    DXGI_FRAME_STATISTICS fs{};
    d_->sc->GetLastPresentCount(&s.lastPresent);
    if (SUCCEEDED(d_->sc->GetFrameStatistics(&fs))) {
        s.valid = true;
        s.shownPresent = fs.PresentCount;
        s.shownVblank = fs.SyncRefreshCount;
        s.shownQpcNs = qpcToMonoNs(fs.SyncQPCTime.QuadPart);
    }
    return s;
}

unsigned DxgiSwapChain::lastPresentCount() const
{
    UINT n = 0;
    if (d_->sc) d_->sc->GetLastPresentCount(&n);
    return n;
}

void*            DxgiSwapChain::waitableHandle() const { return d_->waitable; }
ID3D11Device*    DxgiSwapChain::device() const         { return d_->dev.Get(); }
ID3D11Texture2D* DxgiSwapChain::canvas() const         { return d_->canvas.Get(); }
ID3D11DeviceContext* DxgiSwapChain::context() const    { return d_->ctx.Get(); }
QSize            DxgiSwapChain::size() const           { return d_->size; }
int              DxgiSwapChain::bits() const           { return d_->fmt == DXGI_FORMAT_R8G8B8A8_UNORM ? 8 : 10; }
bool             DxgiSwapChain::tearing() const        { return d_->tearing; }
QString          DxgiSwapChain::adapterName() const    { return d_->adapterName; }
QString          DxgiSwapChain::adapterChoice() const  { return d_->adapterChoice; }
