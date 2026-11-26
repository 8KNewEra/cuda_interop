// dxgi10_test: 自前の DXGI フリップ型スワップチェーンで、ウィンドウ表示の SDR 10bit が出るかを確かめる
//
//   上半分: 灰色の細かいグラデーション（10bit の精度で描く）
//   下半分: 同じグラデーションを 8bit に丸めたもの（比較用。必ず段が見える）
//   10bit で出ていれば、上半分の段は下半分の約 1/4 の幅（4 倍細かい）になる。8bit なら上下が同じ段になる。
//   真ん中の白い縦線は動き続ける（毎 vblank present して Independent Flip に乗せるため）
//
//   起動: dxgi10_test.exe        … R10G10B10A2（10bit）
//         dxgi10_test.exe 8      … R8G8B8A8（8bit。比較用）
//   操作: Esc で終了。F11 で全画面風（枠なし最大化）とウィンドウの切り替え
//   ウィンドウのタイトル: 形式 / 待ち行列 / present の回数 / 実際に出た vblank の回数（GetFrameStatistics）/ 出るまでの vblank 数
//   コンソール: モニターの出力のビット数（IDXGIOutput6::GetDesc1）
//
//   ビルド（VS の x64 Native Tools Command Prompt で、このフォルダで）: build.bat
#define NOMINMAX
#include <windows.h>
#include <d3d11.h>
#include <dxgi1_6.h>
#include <d3dcompiler.h>
#include <wrl/client.h>
#include <cstdio>
#include <cstdint>
#include <string>

#pragma comment(lib, "d3d11.lib")
#pragma comment(lib, "dxgi.lib")
#pragma comment(lib, "d3dcompiler.lib")

using Microsoft::WRL::ComPtr;

static ComPtr<ID3D11Device>           g_dev;
static ComPtr<ID3D11DeviceContext>    g_ctx;
static ComPtr<IDXGISwapChain2>        g_sc;
static ComPtr<ID3D11RenderTargetView> g_rtv;
static ComPtr<ID3D11VertexShader>     g_vs;
static ComPtr<ID3D11PixelShader>      g_ps;
static ComPtr<ID3D11Buffer>           g_cb;
static HANDLE   g_waitable = nullptr;
static DXGI_FORMAT g_fmt = DXGI_FORMAT_R10G10B10A2_UNORM;
static UINT     g_w = 1600, g_h = 900;
static bool     g_resize = false;
static bool     g_borderless = false;
static RECT     g_savedRect{};
static const UINT kFlags = DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT;

static void fail(const char* what, HRESULT hr)
{
    char buf[256];
    std::snprintf(buf, sizeof(buf), "%s failed: 0x%08lX", what, (unsigned long)hr);
    MessageBoxA(nullptr, buf, "dxgi10_test", MB_OK | MB_ICONERROR);
    ExitProcess(1);
}

static const char* kShader = R"(
cbuffer C : register(b0) { float2 size; float t; float pad; };
struct VO { float4 pos : SV_Position; };
VO vs(uint id : SV_VertexID) {
    float2 p = float2((id << 1) & 2, id & 2);
    VO o; o.pos = float4(p * float2(2, -2) + float2(-1, 1), 0, 1); return o;
}
float4 ps(VO i) : SV_Target {
    float x = i.pos.x / size.x;
    float y = i.pos.y / size.y;
    // 0.30〜0.40 の狭い範囲を横幅いっぱいに引き伸ばす（8bit なら約 26 段、10bit なら約 102 段）
    float v = lerp(0.30, 0.40, x);
    if (y > 0.5) v = floor(v * 255.0 + 0.5) / 255.0;   // 下半分: 8bit に丸める（比較用）
    float3 c = v.xxx;
    if (abs(y - 0.5) < 0.004) c = float3(0.6, 0.1, 0.1);  // 上下の境の赤線
    float lx = frac(t * 0.25) * size.x;                   // 動く縦線
    if (abs(i.pos.x - lx) < 2.0) c = float3(1, 1, 1);
    return float4(c, 1);
}
)";

static void createRtv()
{
    ComPtr<ID3D11Texture2D> bb;
    HRESULT hr = g_sc->GetBuffer(0, IID_PPV_ARGS(&bb));
    if (FAILED(hr)) fail("GetBuffer", hr);
    hr = g_dev->CreateRenderTargetView(bb.Get(), nullptr, &g_rtv);
    if (FAILED(hr)) fail("CreateRenderTargetView", hr);
}

static void printOutputInfo()
{
    ComPtr<IDXGIOutput> out;
    if (FAILED(g_sc->GetContainingOutput(&out))) { std::printf("[output] GetContainingOutput 失敗\n"); return; }
    ComPtr<IDXGIOutput6> out6;
    if (SUCCEEDED(out.As(&out6))) {
        DXGI_OUTPUT_DESC1 d{};
        out6->GetDesc1(&d);
        std::printf("[output] %ls  BitsPerColor=%u  ColorSpace=%d（0 = SDR、12 = HDR10）\n",
                    d.DeviceName, d.BitsPerColor, int(d.ColorSpace));
    }
}

static LRESULT CALLBACK wndProc(HWND h, UINT m, WPARAM w, LPARAM l)
{
    switch (m) {
    case WM_SIZE:
        if (w != SIZE_MINIMIZED) { g_w = LOWORD(l); g_h = HIWORD(l); g_resize = true; }
        return 0;
    case WM_KEYDOWN:
        if (w == VK_ESCAPE) { DestroyWindow(h); return 0; }
        if (w == VK_F11) {
            g_borderless = !g_borderless;
            if (g_borderless) {
                GetWindowRect(h, &g_savedRect);
                HMONITOR mon = MonitorFromWindow(h, MONITOR_DEFAULTTONEAREST);
                MONITORINFO mi{ sizeof(mi) };
                GetMonitorInfo(mon, &mi);
                SetWindowLongPtrW(h, GWL_STYLE, WS_POPUP | WS_VISIBLE);
                SetWindowPos(h, HWND_TOP, mi.rcMonitor.left, mi.rcMonitor.top,
                             mi.rcMonitor.right - mi.rcMonitor.left, mi.rcMonitor.bottom - mi.rcMonitor.top,
                             SWP_FRAMECHANGED);
            } else {
                SetWindowLongPtrW(h, GWL_STYLE, WS_OVERLAPPEDWINDOW | WS_VISIBLE);
                SetWindowPos(h, nullptr, g_savedRect.left, g_savedRect.top,
                             g_savedRect.right - g_savedRect.left, g_savedRect.bottom - g_savedRect.top,
                             SWP_FRAMECHANGED | SWP_NOZORDER);
            }
            return 0;
        }
        break;
    case WM_DESTROY:
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProcW(h, m, w, l);
}

int main(int argc, char** argv)
{
    SetConsoleOutputCP(CP_UTF8);
    if (argc > 1 && std::string(argv[1]) == "8") g_fmt = DXGI_FORMAT_R8G8B8A8_UNORM;
    const bool ten = (g_fmt == DXGI_FORMAT_R10G10B10A2_UNORM);
    std::printf("[test] 形式 %s\n", ten ? "R10G10B10A2（10bit）" : "R8G8B8A8（8bit）");

    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    WNDCLASSW wc{};
    wc.lpfnWndProc = wndProc;
    wc.hInstance = GetModuleHandle(nullptr);
    wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
    wc.lpszClassName = L"dxgi10_test";
    RegisterClassW(&wc);
    RECT r{ 0, 0, LONG(g_w), LONG(g_h) };
    AdjustWindowRect(&r, WS_OVERLAPPEDWINDOW, FALSE);
    HWND hwnd = CreateWindowW(L"dxgi10_test", L"dxgi10_test", WS_OVERLAPPEDWINDOW | WS_VISIBLE,
                              CW_USEDEFAULT, CW_USEDEFAULT, r.right - r.left, r.bottom - r.top,
                              nullptr, nullptr, wc.hInstance, nullptr);

    // ウィンドウがあるモニターをつないでいる GPU で作る（GPU が複数あると、既定の GPU はモニターの GPU と違うことがある。
    //   違う GPU だと GPU 間のコピーが入り、Independent Flip にならない）
    ComPtr<IDXGIFactory1> f1;
    HRESULT hr = CreateDXGIFactory1(IID_PPV_ARGS(&f1));
    if (FAILED(hr)) fail("CreateDXGIFactory1", hr);
    const HMONITOR mon = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
    ComPtr<IDXGIAdapter1> pick;
    for (UINT i = 0; !pick; ++i) {
        ComPtr<IDXGIAdapter1> a;
        if (f1->EnumAdapters1(i, &a) == DXGI_ERROR_NOT_FOUND) break;
        for (UINT j = 0; ; ++j) {
            ComPtr<IDXGIOutput> o;
            if (a->EnumOutputs(j, &o) == DXGI_ERROR_NOT_FOUND) break;
            DXGI_OUTPUT_DESC od{}; o->GetDesc(&od);
            if (od.Monitor == mon) { pick = a; break; }
        }
    }
    if (!pick) std::printf("[test] ウィンドウのモニターの GPU が見つからない。既定の GPU を使う\n");
    hr = D3D11CreateDevice(pick.Get(), pick ? D3D_DRIVER_TYPE_UNKNOWN : D3D_DRIVER_TYPE_HARDWARE, nullptr, 0, nullptr, 0,
                           D3D11_SDK_VERSION, &g_dev, nullptr, &g_ctx);
    if (FAILED(hr)) fail("D3D11CreateDevice", hr);

    ComPtr<IDXGIDevice> dxgiDev; g_dev.As(&dxgiDev);
    ComPtr<IDXGIAdapter> adapter; dxgiDev->GetAdapter(&adapter);
    DXGI_ADAPTER_DESC ad{}; adapter->GetDesc(&ad);
    std::printf("[test] GPU %ls\n", ad.Description);
    ComPtr<IDXGIFactory2> factory; adapter->GetParent(IID_PPV_ARGS(&factory));

    DXGI_SWAP_CHAIN_DESC1 sd{};
    sd.Width = g_w; sd.Height = g_h;
    sd.Format = g_fmt;
    sd.SampleDesc.Count = 1;
    sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    sd.BufferCount = 2;
    sd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    sd.AlphaMode = DXGI_ALPHA_MODE_IGNORE;
    sd.Flags = kFlags;
    ComPtr<IDXGISwapChain1> sc1;
    hr = factory->CreateSwapChainForHwnd(g_dev.Get(), hwnd, &sd, nullptr, nullptr, &sc1);
    if (FAILED(hr)) fail("CreateSwapChainForHwnd", hr);
    factory->MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER);
    hr = sc1.As(&g_sc);
    if (FAILED(hr)) fail("IDXGISwapChain2", hr);
    g_sc->SetMaximumFrameLatency(1);                  // 待ち行列 1 枚
    g_waitable = g_sc->GetFrameLatencyWaitableObject();

    // SDR の色空間（sRGB ガンマ 2.2、BT.709）を明示する
    ComPtr<IDXGISwapChain3> sc3;
    if (SUCCEEDED(g_sc.As(&sc3))) {
        UINT support = 0;
        const DXGI_COLOR_SPACE_TYPE cs = DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709;
        if (SUCCEEDED(sc3->CheckColorSpaceSupport(cs, &support)) && (support & DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT))
            sc3->SetColorSpace1(cs);
        std::printf("[test] SDR 色空間の対応: %s\n", (support & 1) ? "あり" : "なし");
    }
    createRtv();
    printOutputInfo();

    ComPtr<ID3DBlob> vsb, psb, err;
    hr = D3DCompile(kShader, strlen(kShader), nullptr, nullptr, nullptr, "vs", "vs_5_0", 0, 0, &vsb, &err);
    if (FAILED(hr)) fail("D3DCompile vs", hr);
    hr = D3DCompile(kShader, strlen(kShader), nullptr, nullptr, nullptr, "ps", "ps_5_0", 0, 0, &psb, &err);
    if (FAILED(hr)) fail("D3DCompile ps", hr);
    g_dev->CreateVertexShader(vsb->GetBufferPointer(), vsb->GetBufferSize(), nullptr, &g_vs);
    g_dev->CreatePixelShader(psb->GetBufferPointer(), psb->GetBufferSize(), nullptr, &g_ps);
    D3D11_BUFFER_DESC bd{}; bd.ByteWidth = 16; bd.Usage = D3D11_USAGE_DEFAULT; bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    g_dev->CreateBuffer(&bd, nullptr, &g_cb);

    LARGE_INTEGER freq, t0; QueryPerformanceFrequency(&freq); QueryPerformanceCounter(&t0);
    UINT presents = 0;
    DWORD lastTitle = GetTickCount();
    MSG msg{};
    for (;;) {
        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
            if (msg.message == WM_QUIT) goto done;
            TranslateMessage(&msg); DispatchMessageW(&msg);
        }
        if (g_resize && g_w > 0 && g_h > 0) {
            g_resize = false;
            g_rtv.Reset();
            hr = g_sc->ResizeBuffers(0, g_w, g_h, DXGI_FORMAT_UNKNOWN, kFlags);
            if (FAILED(hr)) fail("ResizeBuffers", hr);
            createRtv();
            printOutputInfo();
        }
        // 前の絵が出る直前まで待つ（待ち行列 1 枚）
        WaitForSingleObjectEx(g_waitable, 1000, TRUE);

        LARGE_INTEGER now; QueryPerformanceCounter(&now);
        const float t = float(double(now.QuadPart - t0.QuadPart) / double(freq.QuadPart));
        const float cb[4] = { float(g_w), float(g_h), t, 0 };
        g_ctx->UpdateSubresource(g_cb.Get(), 0, nullptr, cb, 0, 0);
        D3D11_VIEWPORT vp{ 0, 0, float(g_w), float(g_h), 0, 1 };
        g_ctx->RSSetViewports(1, &vp);
        ID3D11RenderTargetView* rtv = g_rtv.Get();
        g_ctx->OMSetRenderTargets(1, &rtv, nullptr);
        g_ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        g_ctx->VSSetShader(g_vs.Get(), nullptr, 0);
        g_ctx->PSSetShader(g_ps.Get(), nullptr, 0);
        ID3D11Buffer* cbs = g_cb.Get();
        g_ctx->PSSetConstantBuffers(0, 1, &cbs);
        g_ctx->Draw(3, 0);
        hr = g_sc->Present(1, 0);
        if (FAILED(hr)) fail("Present", hr);
        ++presents;

        // 実際に画面に出た present（GetFrameStatistics）。全画面か Independent Flip のときだけ取れる
        if (GetTickCount() - lastTitle > 500) {
            lastTitle = GetTickCount();
            DXGI_FRAME_STATISTICS fs{};
            UINT lastPresentCount = 0;
            const HRESULT hs = g_sc->GetFrameStatistics(&fs);
            g_sc->GetLastPresentCount(&lastPresentCount);
            wchar_t title[256];
            if (SUCCEEDED(hs)) {
                swprintf(title, 256, L"dxgi10_test  %ls  待ち行列1  present %u  出た present %u（vblank %u）  出るまで %d 回",
                         ten ? L"10bit" : L"8bit", lastPresentCount, fs.PresentCount, fs.SyncRefreshCount,
                         int(lastPresentCount) - int(fs.PresentCount));
            } else {
                swprintf(title, 256, L"dxgi10_test  %ls  待ち行列1  present %u  表示統計なし（0x%08lX。合成を通っている）",
                         ten ? L"10bit" : L"8bit", lastPresentCount, (unsigned long)hs);
            }
            SetWindowTextW(hwnd, title);
        }
    }
done:
    if (g_waitable) CloseHandle(g_waitable);
    return 0;
}
