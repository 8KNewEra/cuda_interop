#include "hdrswap.h"

#include <d3dcompiler.h>
#include <cstdio>
#include <cstring>

namespace {
constexpr DXGI_FORMAT kBackFmt = DXGI_FORMAT_R10G10B10A2_UNORM;
constexpr UINT        kFlags   = DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT;

template <class T> void drop(T*& p) { if (p) { p->Release(); p = nullptr; } }

std::string hrText(const char* what, HRESULT hr)
{
    char b[160];
    std::snprintf(b, sizeof(b), "%s failed (0x%08lx)", what, static_cast<unsigned long>(hr));
    return b;
}

// 画面いっぱいの三角形 1 つ ＋ 1 画素ごとの変換
const char kShader[] = R"(
Texture2D<float4> canvas : register(t0);
cbuffer C : register(b0) { float uiWhite; float hdr; float2 pad; };

float4 vs(uint id : SV_VertexID) : SV_Position
{
    float2 p = float2((id << 1) & 2, id & 2);
    return float4(p * float2(2, -2) + float2(-1, 1), 0, 1);
}

// 0..1 の外まで延ばした sRGB → リニア（負の値は符号を付け直す）
float3 toLinear(float3 v)
{
    float3 a = abs(v);
    float3 l = (a <= 0.04045) ? a / 12.92 : pow(max((a + 0.055) / 1.055, 1e-6), 2.4);
    return sign(v) * l;
}

float3 toPq(float3 y)     // 1.0 = 10000 nit
{
    float3 p = pow(max(y, 1e-10), 0.1593017578125);
    return pow((0.8359375 + 18.8515625 * p) / (1.0 + 18.6875 * p), 78.84375);
}

float4 ps(float4 pos : SV_Position) : SV_Target
{
    float3 v = canvas.Load(int3(pos.xy, 0)).rgb;
    if (hdr < 0.5) return float4(saturate(v), 1);
    float3 l = toLinear(v) * uiWhite;
    float3 w = float3(dot(l, float3(0.627404, 0.329283, 0.043313)),
                      dot(l, float3(0.069097, 0.919540, 0.011362)),
                      dot(l, float3(0.016391, 0.088013, 0.895595)));
    return float4(toPq(saturate(w / 10000.0)), 1);
}
)";

ID3DBlob* compile(const char* entry, const char* target, std::string* error)
{
    ID3DBlob *code = nullptr, *msg = nullptr;
    const HRESULT hr = D3DCompile(kShader, sizeof(kShader) - 1, "hdrswap", nullptr, nullptr, entry, target, D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &code, &msg);
    if (FAILED(hr) && error)
        *error = hrText("D3DCompile", hr) + (msg ? std::string(" ") + static_cast<const char*>(msg->GetBufferPointer()) : std::string());
    drop(msg);
    return SUCCEEDED(hr) ? code : nullptr;
}

IDXGIOutput* outputOf(IDXGIFactory1* f, HMONITOR mon, IDXGIAdapter1** adapter)
{
    IDXGIAdapter1* a = nullptr;
    for (UINT i = 0; f->EnumAdapters1(i, &a) == S_OK; ++i) {
        IDXGIOutput* o = nullptr;
        for (UINT j = 0; a->EnumOutputs(j, &o) == S_OK; ++j) {
            DXGI_OUTPUT_DESC d{};
            o->GetDesc(&d);
            if (d.Monitor == mon) {
                if (adapter) *adapter = a; else a->Release();
                return o;
            }
            o->Release();
        }
        a->Release();
    }
    return nullptr;
}

// Windows の「SDR コンテンツの明るさ」（nit）。取れなければ 0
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
} // namespace

HdrSwap::~HdrSwap()
{
    if (waitable_) CloseHandle(waitable_);
    drop(cb_); drop(ps_); drop(vs_); drop(canvasSrv_); drop(canvas_); drop(sc_);
    if (ctx_) { ctx_->ClearState(); ctx_->Flush(); }
    drop(ctx_); drop(dev_);
}

bool HdrSwap::create(HWND hwnd, int w, int h, std::string* error)
{
    auto fail = [error](const std::string& m) { if (error) *error = m; return false; };
    IDXGIFactory1* f = nullptr;
    HRESULT hr = CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&f));
    if (FAILED(hr)) return fail(hrText("CreateDXGIFactory1", hr));
    IDXGIAdapter1* adapter = nullptr;
    if (IDXGIOutput* o = outputOf(f, MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST), &adapter)) o->Release();
    f->Release();
    hr = D3D11CreateDevice(adapter, adapter ? D3D_DRIVER_TYPE_UNKNOWN : D3D_DRIVER_TYPE_HARDWARE, nullptr, 0, nullptr, 0,
                           D3D11_SDK_VERSION, &dev_, nullptr, &ctx_);
    drop(adapter);
    if (FAILED(hr)) return fail(hrText("D3D11CreateDevice", hr));

    IDXGIDevice* dd = nullptr;
    IDXGIAdapter* da = nullptr;
    IDXGIFactory2* f2 = nullptr;
    dev_->QueryInterface(__uuidof(IDXGIDevice), reinterpret_cast<void**>(&dd));
    if (dd) dd->GetAdapter(&da);
    if (da) da->GetParent(__uuidof(IDXGIFactory2), reinterpret_cast<void**>(&f2));
    drop(da); drop(dd);
    if (!f2) return fail("IDXGIFactory2 not available");

    w_ = w > 0 ? w : 1;
    h_ = h > 0 ? h : 1;
    DXGI_SWAP_CHAIN_DESC1 sd{};
    sd.Width = UINT(w_);
    sd.Height = UINT(h_);
    sd.Format = kBackFmt;
    sd.SampleDesc.Count = 1;
    sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    sd.BufferCount = 2;
    sd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    sd.AlphaMode = DXGI_ALPHA_MODE_IGNORE;
    sd.Flags = kFlags;
    IDXGISwapChain1* sc1 = nullptr;
    hr = f2->CreateSwapChainForHwnd(dev_, hwnd, &sd, nullptr, nullptr, &sc1);
    if (SUCCEEDED(hr)) f2->MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER);
    f2->Release();
    if (FAILED(hr)) return fail(hrText("CreateSwapChainForHwnd", hr));
    hr = sc1->QueryInterface(__uuidof(IDXGISwapChain3), reinterpret_cast<void**>(&sc_));
    sc1->Release();
    if (FAILED(hr)) return fail(hrText("IDXGISwapChain3", hr));
    sc_->SetMaximumFrameLatency(1);
    waitable_ = sc_->GetFrameLatencyWaitableObject();
    setHdr(false);
    if (!makeShaders(error)) return false;
    return makeCanvas() || fail("canvas (R16G16B16A16_FLOAT) could not be created");
}

bool HdrSwap::makeShaders(std::string* error)
{
    ID3DBlob* v = compile("vs", "vs_4_0", error);
    ID3DBlob* p = v ? compile("ps", "ps_4_0", error) : nullptr;
    bool ok = v && p && SUCCEEDED(dev_->CreateVertexShader(v->GetBufferPointer(), v->GetBufferSize(), nullptr, &vs_))
                     && SUCCEEDED(dev_->CreatePixelShader(p->GetBufferPointer(), p->GetBufferSize(), nullptr, &ps_));
    drop(v); drop(p);
    D3D11_BUFFER_DESC bd{};
    bd.ByteWidth = 16;
    bd.Usage = D3D11_USAGE_DEFAULT;
    bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    ok = ok && SUCCEEDED(dev_->CreateBuffer(&bd, nullptr, &cb_));
    if (!ok && error && error->empty()) *error = "shader creation failed";
    return ok;
}

bool HdrSwap::makeCanvas()
{
    drop(canvasSrv_);
    drop(canvas_);
    D3D11_TEXTURE2D_DESC td{};
    td.Width = UINT(w_);
    td.Height = UINT(h_);
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
    return SUCCEEDED(dev_->CreateTexture2D(&td, nullptr, &canvas_))
        && SUCCEEDED(dev_->CreateShaderResourceView(canvas_, nullptr, &canvasSrv_));
}

bool HdrSwap::resize(int w, int h)
{
    if (w <= 0 || h <= 0) return false;
    if (w == w_ && h == h_ && canvas_) return true;
    drop(canvasSrv_);
    drop(canvas_);
    if (FAILED(sc_->ResizeBuffers(0, UINT(w), UINT(h), DXGI_FORMAT_UNKNOWN, kFlags))) return false;
    w_ = w;
    h_ = h;
    return makeCanvas();
}

bool HdrSwap::setHdr(bool on)
{
    const DXGI_COLOR_SPACE_TYPE pq = DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
    hdr_ = false;
    if (on) {
        UINT can = 0;
        if (SUCCEEDED(sc_->CheckColorSpaceSupport(pq, &can)) && (can & DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT))
            hdr_ = SUCCEEDED(sc_->SetColorSpace1(pq));
    }
    if (!hdr_) sc_->SetColorSpace1(DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709);
    return hdr_;
}

bool HdrSwap::present(float uiWhiteNit, const std::vector<Px>* probes, std::vector<Rgb10>* out)
{
    ID3D11Texture2D* bb = nullptr;
    ID3D11RenderTargetView* rtv = nullptr;
    if (!canvasSrv_ || FAILED(sc_->GetBuffer(0, __uuidof(ID3D11Texture2D), reinterpret_cast<void**>(&bb)))) return false;
    if (FAILED(dev_->CreateRenderTargetView(bb, nullptr, &rtv))) { bb->Release(); return false; }

    const float c[4] = { uiWhiteNit, hdr_ ? 1.0f : 0.0f, 0, 0 };
    ctx_->UpdateSubresource(cb_, 0, nullptr, c, 0, 0);
    // Qt Quick と同じ immediate context なので、使う状態は全部ここで決め、終わったら外す
    const D3D11_VIEWPORT vp{ 0, 0, float(w_), float(h_), 0, 1 };
    ctx_->OMSetRenderTargets(1, &rtv, nullptr);
    ctx_->OMSetBlendState(nullptr, nullptr, 0xffffffffu);
    ctx_->OMSetDepthStencilState(nullptr, 0);
    ctx_->RSSetState(nullptr);
    ctx_->RSSetViewports(1, &vp);
    ctx_->IASetInputLayout(nullptr);
    ctx_->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ctx_->VSSetShader(vs_, nullptr, 0);
    ctx_->HSSetShader(nullptr, nullptr, 0);
    ctx_->DSSetShader(nullptr, nullptr, 0);
    ctx_->GSSetShader(nullptr, nullptr, 0);
    ctx_->PSSetShader(ps_, nullptr, 0);
    ctx_->PSSetShaderResources(0, 1, &canvasSrv_);
    ctx_->PSSetConstantBuffers(0, 1, &cb_);
    ctx_->Draw(3, 0);
    ctx_->ClearState();

    if (probes && out) readBack(bb, *probes, *out);
    rtv->Release();
    bb->Release();
    return SUCCEEDED(sc_->Present(1, 0));
}

void HdrSwap::readBack(ID3D11Texture2D* bb, const std::vector<Px>& probes, std::vector<Rgb10>& out)
{
    out.assign(probes.size(), Rgb10{});
    D3D11_TEXTURE2D_DESC td{};
    bb->GetDesc(&td);
    td.Usage = D3D11_USAGE_STAGING;
    td.BindFlags = 0;
    td.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    td.MiscFlags = 0;
    ID3D11Texture2D* st = nullptr;
    if (FAILED(dev_->CreateTexture2D(&td, nullptr, &st))) return;
    ctx_->CopyResource(st, bb);
    D3D11_MAPPED_SUBRESOURCE m{};
    if (SUCCEEDED(ctx_->Map(st, 0, D3D11_MAP_READ, 0, &m))) {
        for (size_t i = 0; i < probes.size(); ++i) {
            const Px p = probes[i];
            if (p.x < 0 || p.y < 0 || p.x >= w_ || p.y >= h_) continue;
            UINT32 v = 0;
            std::memcpy(&v, static_cast<const char*>(m.pData) + size_t(p.y) * m.RowPitch + size_t(p.x) * 4, 4);
            out[i] = { int(v & 1023), int((v >> 10) & 1023), int((v >> 20) & 1023) };
        }
        ctx_->Unmap(st, 0);
    }
    st->Release();
}

DisplayInfo HdrSwap::queryDisplay(HWND hwnd)
{
    DisplayInfo r;
    IDXGIFactory1* f = nullptr;   // 状態が変わったことを知るため毎回作る（古い factory は前の状態を返し続ける）
    if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&f)))) return r;
    IDXGIOutput* o = outputOf(f, MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST), nullptr);
    f->Release();
    if (!o) return r;
    IDXGIOutput6* o6 = nullptr;
    if (SUCCEEDED(o->QueryInterface(__uuidof(IDXGIOutput6), reinterpret_cast<void**>(&o6)))) {
        DXGI_OUTPUT_DESC1 d{};
        if (SUCCEEDED(o6->GetDesc1(&d))) {
            r.known = true;
            r.hdrOn = d.ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
            r.maxNit = d.MaxLuminance;
            r.maxFullNit = d.MaxFullFrameLuminance;
            r.minNit = d.MinLuminance;
            r.bits = int(d.BitsPerColor);
            r.name = d.DeviceName;
            r.sdrWhiteNit = sdrWhiteNit(d.DeviceName);
        }
        o6->Release();
    }
    o->Release();
    return r;
}
