#include "d3dswapchain.h"

#include <QDebug>
#include <algorithm>
#include <chrono>
#include <iterator>

using Microsoft::WRL::ComPtr;

QString hrText(const char* what, HRESULT hr)
{
    return QString("%1 0x%2").arg(QString::fromLatin1(what)).arg(quint32(hr), 8, 16, QChar('0'));
}

qint64 monoNowNs()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

// MSVC の steady_clock は QueryPerformanceCounter を同じ式で ns にしている
qint64 qpcToMonoNs(long long qpc)
{
    if (qpc <= 0) return 0;
    static const long long freq = [] { LARGE_INTEGER f; QueryPerformanceFrequency(&f); return f.QuadPart; }();
    if (freq <= 0) return 0;
    const long long whole = (qpc / freq) * 1000000000LL;
    const long long part  = (qpc % freq) * 1000000000LL / freq;
    return whole + part;
}

namespace {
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
            if (SUCCEEDED(o->GetDesc(&od)) && od.Monitor == mon) return a;
        }
    }
}
} // namespace

D3dSwapChain::~D3dSwapChain()
{
    if (waitable_) CloseHandle(waitable_);
}

bool D3dSwapChain::create(HWND hwnd, bool tenBit, const QSize& px, QString* error)
{
    auto fail = [error](const QString& m) { if (error) *error = m; return false; };

    // ---- GPU とデバイス ----
    ComPtr<IDXGIFactory2> factory;
    HRESULT hr = CreateDXGIFactory1(IID_PPV_ARGS(&factory));
    if (FAILED(hr)) return fail(hrText("CreateDXGIFactory1", hr));
    adapter_ = adapterOfWindow(factory.Get(), hwnd);
    if (!adapter_) return fail("no adapter drives the window's monitor");
    DXGI_ADAPTER_DESC1 ad{};
    adapter_->GetDesc1(&ad);
    adapterName_ = QString::fromWCharArray(ad.Description);

    const D3D_FEATURE_LEVEL levels[] = { D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0 };
    hr = D3D11CreateDevice(adapter_.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0, levels, UINT(std::size(levels)),
                           D3D11_SDK_VERSION, &dev_, nullptr, &ctx_);
    if (FAILED(hr)) return fail(hrText("D3D11CreateDevice", hr));
    dev_.As(&dev5_);
    ctx_.As(&ctx4_);
    // CUDA の interop がドライバの中で別のスレッドからデバイスに触ることがあるので、immediate context を守らせる
    ComPtr<ID3D11Multithread> mt;
    if (SUCCEEDED(ctx_.As(&mt))) mt->SetMultithreadProtected(TRUE);

    // ---- スワップチェーン ----
    fmt_ = tenBit ? DXGI_FORMAT_R10G10B10A2_UNORM : DXGI_FORMAT_R8G8B8A8_UNORM;
    size_ = QSize((std::max)(1, px.width()), (std::max)(1, px.height()));
    DXGI_SWAP_CHAIN_DESC1 sd{};
    sd.Width = UINT(size_.width());
    sd.Height = UINT(size_.height());
    sd.Format = fmt_;
    sd.SampleDesc.Count = 1;
    sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    sd.BufferCount = 2;
    sd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    sd.AlphaMode = DXGI_ALPHA_MODE_IGNORE;
    sd.Flags = flags_;
    ComPtr<IDXGISwapChain1> sc1;
    hr = factory->CreateSwapChainForHwnd(dev_.Get(), hwnd, &sd, nullptr, nullptr, &sc1);
    if (FAILED(hr)) return fail(hrText("CreateSwapChainForHwnd", hr));
    factory->MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER);
    if (FAILED(sc1.As(&sc_))) return fail("IDXGISwapChain2 not available");
    if (FAILED(sc_->SetMaximumFrameLatency(1))) qWarning() << "[swapchain] SetMaximumFrameLatency(1) failed";
    waitable_ = sc_->GetFrameLatencyWaitableObject();
    if (!waitable_) return fail("GetFrameLatencyWaitableObject failed");
    ComPtr<IDXGISwapChain3> sc3;
    if (SUCCEEDED(sc_.As(&sc3))) sc3->SetColorSpace1(DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709);   // SDR

    if (!createCanvas()) return fail("canvas texture creation failed");
    return true;
}

bool D3dSwapChain::createCanvas()
{
    canvas_.Reset();
    D3D11_TEXTURE2D_DESC td{};
    td.Width = UINT(size_.width());
    td.Height = UINT(size_.height());
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = fmt_;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
    return SUCCEEDED(dev_->CreateTexture2D(&td, nullptr, &canvas_));
}

// 新しい canvas を作る。呼ぶ側はこの後 QuickScene::setTarget で Qt Quick の描画先を差し替える
// （古い canvas は Qt Quick の描画先のビューが参照を持つので、差し替えまで消えない）
bool D3dSwapChain::resize(const QSize& px)
{
    if (px.width() <= 0 || px.height() <= 0) return false;
    if (px == size_ && canvas_) return true;
    canvas_.Reset();
    ctx_->Flush();   // バックバッファはどこにもつないでいない（CopyResource の写し先だけ）ので ClearState は要らない
                     // （Qt Quick の RHI が覚えているつなぎ方を壊さない）
    const HRESULT hr = sc_->ResizeBuffers(0, UINT(px.width()), UINT(px.height()), DXGI_FORMAT_UNKNOWN, flags_);
    if (FAILED(hr)) {
        qWarning().noquote() << "[swapchain]" << hrText("ResizeBuffers", hr);
        return false;
    }
    size_ = px;
    return createCanvas();
}

bool D3dSwapChain::copyCanvas()
{
    ComPtr<ID3D11Texture2D> bb;
    if (FAILED(sc_->GetBuffer(0, IID_PPV_ARGS(&bb))) || !bb || !canvas_) return false;
    ctx_->CopyResource(bb.Get(), canvas_.Get());
    return true;
}

void D3dSwapChain::waitIdle()
{
    D3D11_QUERY_DESC qd{ D3D11_QUERY_EVENT, 0 };
    ComPtr<ID3D11Query> q;
    if (FAILED(dev_->CreateQuery(&qd, &q))) { ctx_->Flush(); return; }
    ctx_->End(q.Get());
    BOOL done = FALSE;
    while (ctx_->GetData(q.Get(), &done, sizeof(done), 0) == S_FALSE)   // 0 = 待つ前に Flush させる
        Sleep(0);
}

bool D3dSwapChain::present()
{
    const HRESULT hr = sc_->Present(1, 0);
    if (FAILED(hr)) {
        qWarning().noquote() << "[swapchain]" << hrText("Present", hr);
        return false;
    }
    return true;
}

D3dSwapChain::Stats D3dSwapChain::stats() const
{
    Stats s;
    DXGI_FRAME_STATISTICS fs{};
    // まだ何も画面に出ていないうちは 0 が返ることがある（使うと最初の差が起動からの vblank の数になる）
    if (sc_ && SUCCEEDED(sc_->GetFrameStatistics(&fs)) && fs.PresentCount != 0 && fs.SyncRefreshCount != 0) {
        s.valid = true;
        s.shownPresent = fs.PresentCount;
        s.shownVblank = fs.SyncRefreshCount;
        s.shownQpcNs = qpcToMonoNs(fs.SyncQPCTime.QuadPart);
    }
    return s;
}
