// gl_interop_test: OpenGL で描いた絵を、WGL_NV_DX_interop2 で D3D11 に渡し、自前の DXGI フリップ型スワップチェーン
//   （待ち行列 1 枚）で出す。ウィンドウ表示の SDR 10bit がそのまま出るか、表示の統計が取れるかを確かめる
//
//   上半分: OpenGL で描いた灰色の細かいグラデーション（頂点色の補間 = 10bit の精度）
//   下半分: 同じ範囲を 8bit の段（26 段）で塗ったもの（比較用）
//   10bit で出ていれば、上半分の段は下半分の約 1/4 の幅。8bit に落ちていれば上下が同じ段
//   真ん中の白い縦線は動き続ける（毎 vblank present する）
//
//   流れ（1 枚ごと）: 前の絵が出る直前まで待つ → GL の共有テクスチャを lock → GL で描く → unlock
//                    → D3D11 でバックバッファへコピー → Present
//   起動: gl_interop_test.exe     … R10G10B10A2（10bit）
//         gl_interop_test.exe 8   … R8G8B8A8（8bit。比較用）
//   Esc で終了。F11 で枠なし全画面とウィンドウの切り替え
#define NOMINMAX
#include <windows.h>
#include <d3d11.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <GL/gl.h>
#include <cstdio>
#include <string>

#pragma comment(lib, "d3d11.lib")
#pragma comment(lib, "dxgi.lib")
#pragma comment(lib, "opengl32.lib")
#pragma comment(lib, "gdi32.lib")
#pragma comment(lib, "user32.lib")

using Microsoft::WRL::ComPtr;

// ---- GL の拡張（wglGetProcAddress で取る）----
#define WGL_ACCESS_WRITE_DISCARD_NV 0x0002
#define GL_FRAMEBUFFER              0x8D40
#define GL_COLOR_ATTACHMENT0        0x8CE0
#define GL_FRAMEBUFFER_COMPLETE     0x8CD5
typedef BOOL   (WINAPI* PFN_wglDXSetResourceShareHandleNV)(void*, HANDLE);
typedef HANDLE (WINAPI* PFN_wglDXOpenDeviceNV)(void*);
typedef BOOL   (WINAPI* PFN_wglDXCloseDeviceNV)(HANDLE);
typedef HANDLE (WINAPI* PFN_wglDXRegisterObjectNV)(HANDLE, void*, GLuint, GLenum, GLenum);
typedef BOOL   (WINAPI* PFN_wglDXUnregisterObjectNV)(HANDLE, HANDLE);
typedef BOOL   (WINAPI* PFN_wglDXLockObjectsNV)(HANDLE, GLint, HANDLE*);
typedef BOOL   (WINAPI* PFN_wglDXUnlockObjectsNV)(HANDLE, GLint, HANDLE*);
typedef void   (APIENTRY* PFN_glGenFramebuffers)(GLsizei, GLuint*);
typedef void   (APIENTRY* PFN_glDeleteFramebuffers)(GLsizei, const GLuint*);
typedef void   (APIENTRY* PFN_glBindFramebuffer)(GLenum, GLuint);
typedef void   (APIENTRY* PFN_glFramebufferTexture2D)(GLenum, GLenum, GLenum, GLuint, GLint);
typedef GLenum (APIENTRY* PFN_glCheckFramebufferStatus)(GLenum);

static PFN_wglDXOpenDeviceNV        wglDXOpenDeviceNV;
static PFN_wglDXCloseDeviceNV       wglDXCloseDeviceNV;
static PFN_wglDXRegisterObjectNV    wglDXRegisterObjectNV;
static PFN_wglDXUnregisterObjectNV  wglDXUnregisterObjectNV;
static PFN_wglDXLockObjectsNV       wglDXLockObjectsNV;
static PFN_wglDXUnlockObjectsNV     wglDXUnlockObjectsNV;
static PFN_glGenFramebuffers        glGenFramebuffers_;
static PFN_glDeleteFramebuffers     glDeleteFramebuffers_;
static PFN_glBindFramebuffer        glBindFramebuffer_;
static PFN_glFramebufferTexture2D   glFramebufferTexture2D_;
static PFN_glCheckFramebufferStatus glCheckFramebufferStatus_;

// ---- D3D11 / DXGI ----
static ComPtr<ID3D11Device>        g_dev;
static ComPtr<ID3D11DeviceContext> g_ctx;
static ComPtr<IDXGISwapChain2>     g_sc;
static ComPtr<ID3D11Texture2D>     g_shared;     // GL が描き、D3D11 がバックバッファへコピーする
static HANDLE   g_waitable = nullptr;
static DXGI_FORMAT g_fmt = DXGI_FORMAT_R10G10B10A2_UNORM;
static UINT     g_w = 1600, g_h = 900;
static bool     g_resize = false;
static bool     g_borderless = false;
static RECT     g_savedRect{};
static const UINT kFlags = DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT;

// ---- GL ----
static HDC    g_glDC = nullptr;
static HGLRC  g_glRC = nullptr;
static HANDLE g_interopDev = nullptr;
static HANDLE g_interopObj = nullptr;
static GLuint g_glTex = 0, g_fbo = 0;

static void fail(const char* what, unsigned long code = 0)
{
    char buf[256];
    std::snprintf(buf, sizeof(buf), "%s failed (0x%08lX, GetLastError %lu)", what, code, GetLastError());
    MessageBoxA(nullptr, buf, "gl_interop_test", MB_OK | MB_ICONERROR);
    ExitProcess(1);
}

template <class T> static T loadGL(const char* name)
{
    T p = reinterpret_cast<T>(wglGetProcAddress(name));
    if (!p) fail(name);
    return p;
}

// 共有テクスチャ（D3D11）を作り、GL のテクスチャとして登録して FBO につなぐ
static void createShared()
{
    if (g_interopObj) { wglDXUnregisterObjectNV(g_interopDev, g_interopObj); g_interopObj = nullptr; }
    g_shared.Reset();
    D3D11_TEXTURE2D_DESC td{};
    td.Width = g_w; td.Height = g_h; td.MipLevels = 1; td.ArraySize = 1;
    td.Format = g_fmt; td.SampleDesc.Count = 1; td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
    HRESULT hr = g_dev->CreateTexture2D(&td, nullptr, &g_shared);
    if (FAILED(hr)) fail("CreateTexture2D (shared)", hr);

    if (!g_glTex) glGenTextures(1, &g_glTex);
    g_interopObj = wglDXRegisterObjectNV(g_interopDev, g_shared.Get(), g_glTex, GL_TEXTURE_2D, WGL_ACCESS_WRITE_DISCARD_NV);
    if (!g_interopObj) fail("wglDXRegisterObjectNV");

    if (!g_fbo) glGenFramebuffers_(1, &g_fbo);
    wglDXLockObjectsNV(g_interopDev, 1, &g_interopObj);
    glBindFramebuffer_(GL_FRAMEBUFFER, g_fbo);
    glFramebufferTexture2D_(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, g_glTex, 0);
    const GLenum st = glCheckFramebufferStatus_(GL_FRAMEBUFFER);
    glBindFramebuffer_(GL_FRAMEBUFFER, 0);
    wglDXUnlockObjectsNV(g_interopDev, 1, &g_interopObj);
    if (st != GL_FRAMEBUFFER_COMPLETE) fail("FBO incomplete", st);
}

// GL で描く（共有テクスチャへ）。座標の y は上から数える（y = 0 が画面の上）
static void drawGL(float t)
{
    glBindFramebuffer_(GL_FRAMEBUFFER, g_fbo);
    glViewport(0, 0, GLsizei(g_w), GLsizei(g_h));
    glMatrixMode(GL_PROJECTION); glLoadIdentity();
    // D3D11 のテクスチャは 0 行目が上、GL は 0 行目を下として書くので、GL の y を下向きにそろえる（y = 0 が 0 行目 = 画面の上）
    glOrtho(0, g_w, 0, g_h, -1, 1);
    glMatrixMode(GL_MODELVIEW); glLoadIdentity();
    glDisable(GL_DITHER);                                  // ディザで 8bit を誤魔化さない
    glShadeModel(GL_SMOOTH);
    const float W = float(g_w), H = float(g_h), half = H * 0.5f;

    // 上半分: 0.30〜0.40 の頂点色を補間（10bit の精度）
    glBegin(GL_QUADS);
    glColor3f(0.30f, 0.30f, 0.30f); glVertex2f(0, 0);
    glColor3f(0.40f, 0.40f, 0.40f); glVertex2f(W, 0);
    glColor3f(0.40f, 0.40f, 0.40f); glVertex2f(W, half);
    glColor3f(0.30f, 0.30f, 0.30f); glVertex2f(0, half);
    glEnd();

    // 下半分: 8bit の段で塗る（比較用）
    const int lo = int(0.30f * 255.0f + 0.5f), hi = int(0.40f * 255.0f + 0.5f);
    glBegin(GL_QUADS);
    for (int v = lo; v <= hi; ++v) {
        // その段が占める横の範囲（0.30〜0.40 の線形の上で、丸めて v になる区間）
        float a = ((v - 0.5f) / 255.0f - 0.30f) / 0.10f, b = ((v + 0.5f) / 255.0f - 0.30f) / 0.10f;
        a = a < 0 ? 0 : a; b = b > 1 ? 1 : b;
        const float c = v / 255.0f;
        glColor3f(c, c, c);
        glVertex2f(a * W, half); glVertex2f(b * W, half); glVertex2f(b * W, H); glVertex2f(a * W, H);
    }
    glEnd();

    // 上下の境の赤線と、動く白い縦線
    glColor3f(0.6f, 0.1f, 0.1f);
    glBegin(GL_QUADS); glVertex2f(0, half - 3); glVertex2f(W, half - 3); glVertex2f(W, half + 3); glVertex2f(0, half + 3); glEnd();
    const float lx = (t * 0.25f - float(int(t * 0.25f))) * W;
    glColor3f(1, 1, 1);
    glBegin(GL_QUADS); glVertex2f(lx - 2, 0); glVertex2f(lx + 2, 0); glVertex2f(lx + 2, H); glVertex2f(lx - 2, H); glEnd();

    glBindFramebuffer_(GL_FRAMEBUFFER, 0);
    glFlush();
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
                MONITORINFO mi{ sizeof(mi) };
                GetMonitorInfoW(MonitorFromWindow(h, MONITOR_DEFAULTTONEAREST), &mi);
                SetWindowLongPtrW(h, GWL_STYLE, WS_POPUP | WS_VISIBLE);
                SetWindowPos(h, HWND_TOP, mi.rcMonitor.left, mi.rcMonitor.top,
                             mi.rcMonitor.right - mi.rcMonitor.left, mi.rcMonitor.bottom - mi.rcMonitor.top, SWP_FRAMECHANGED);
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
    wc.hInstance = GetModuleHandleW(nullptr);
    wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
    wc.lpszClassName = L"gl_interop_test";
    RegisterClassW(&wc);
    RECT r{ 0, 0, LONG(g_w), LONG(g_h) };
    AdjustWindowRect(&r, WS_OVERLAPPEDWINDOW, FALSE);
    HWND hwnd = CreateWindowW(L"gl_interop_test", L"gl_interop_test", WS_OVERLAPPEDWINDOW | WS_VISIBLE,
                              CW_USEDEFAULT, CW_USEDEFAULT, r.right - r.left, r.bottom - r.top,
                              nullptr, nullptr, wc.hInstance, nullptr);

    // ---- D3D11: ウィンドウのモニターをつないでいる GPU で作る ----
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
    hr = D3D11CreateDevice(pick.Get(), pick ? D3D_DRIVER_TYPE_UNKNOWN : D3D_DRIVER_TYPE_HARDWARE, nullptr, 0, nullptr, 0,
                           D3D11_SDK_VERSION, &g_dev, nullptr, &g_ctx);
    if (FAILED(hr)) fail("D3D11CreateDevice", hr);
    if (pick) { DXGI_ADAPTER_DESC1 ad{}; pick->GetDesc1(&ad); std::printf("[test] D3D11 の GPU: %ls\n", ad.Description); }

    ComPtr<IDXGIDevice> dxgiDev; g_dev.As(&dxgiDev);
    ComPtr<IDXGIAdapter> adapter; dxgiDev->GetAdapter(&adapter);
    ComPtr<IDXGIFactory2> factory; adapter->GetParent(IID_PPV_ARGS(&factory));
    DXGI_SWAP_CHAIN_DESC1 sd{};
    sd.Width = g_w; sd.Height = g_h; sd.Format = g_fmt; sd.SampleDesc.Count = 1;
    sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT; sd.BufferCount = 2;
    sd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD; sd.AlphaMode = DXGI_ALPHA_MODE_IGNORE; sd.Flags = kFlags;
    ComPtr<IDXGISwapChain1> sc1;
    hr = factory->CreateSwapChainForHwnd(g_dev.Get(), hwnd, &sd, nullptr, nullptr, &sc1);
    if (FAILED(hr)) fail("CreateSwapChainForHwnd", hr);
    factory->MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER);
    sc1.As(&g_sc);
    g_sc->SetMaximumFrameLatency(1);
    g_waitable = g_sc->GetFrameLatencyWaitableObject();
    ComPtr<IDXGISwapChain3> sc3;
    if (SUCCEEDED(g_sc.As(&sc3))) sc3->SetColorSpace1(DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709);

    // ---- GL: 見えない小さなウィンドウで文脈を作る（同じモニターの上に置く。NVIDIA はウィンドウの位置で GPU を選ぶことがある）----
    MONITORINFO mi{ sizeof(mi) };
    GetMonitorInfoW(mon, &mi);
    WNDCLASSW wc2{}; wc2.lpfnWndProc = DefWindowProcW; wc2.hInstance = wc.hInstance; wc2.lpszClassName = L"gl_interop_dummy";
    wc2.style = CS_OWNDC;
    RegisterClassW(&wc2);
    HWND glWnd = CreateWindowW(L"gl_interop_dummy", L"", WS_POPUP, mi.rcMonitor.left + 10, mi.rcMonitor.top + 10, 16, 16,
                               nullptr, nullptr, wc.hInstance, nullptr);
    g_glDC = GetDC(glWnd);
    PIXELFORMATDESCRIPTOR pfd{ sizeof(pfd), 1 };
    pfd.dwFlags = PFD_DRAW_TO_WINDOW | PFD_SUPPORT_OPENGL | PFD_DOUBLEBUFFER;
    pfd.iPixelType = PFD_TYPE_RGBA; pfd.cColorBits = 32;
    const int pf = ChoosePixelFormat(g_glDC, &pfd);
    if (!pf || !SetPixelFormat(g_glDC, pf, &pfd)) fail("SetPixelFormat");
    g_glRC = wglCreateContext(g_glDC);
    if (!g_glRC || !wglMakeCurrent(g_glDC, g_glRC)) fail("wglCreateContext");
    std::printf("[test] GL の GPU: %s / %s\n", (const char*)glGetString(GL_RENDERER), (const char*)glGetString(GL_VERSION));

    wglDXOpenDeviceNV        = loadGL<PFN_wglDXOpenDeviceNV>("wglDXOpenDeviceNV");
    wglDXCloseDeviceNV       = loadGL<PFN_wglDXCloseDeviceNV>("wglDXCloseDeviceNV");
    wglDXRegisterObjectNV    = loadGL<PFN_wglDXRegisterObjectNV>("wglDXRegisterObjectNV");
    wglDXUnregisterObjectNV  = loadGL<PFN_wglDXUnregisterObjectNV>("wglDXUnregisterObjectNV");
    wglDXLockObjectsNV       = loadGL<PFN_wglDXLockObjectsNV>("wglDXLockObjectsNV");
    wglDXUnlockObjectsNV     = loadGL<PFN_wglDXUnlockObjectsNV>("wglDXUnlockObjectsNV");
    glGenFramebuffers_       = loadGL<PFN_glGenFramebuffers>("glGenFramebuffers");
    glDeleteFramebuffers_    = loadGL<PFN_glDeleteFramebuffers>("glDeleteFramebuffers");
    glBindFramebuffer_       = loadGL<PFN_glBindFramebuffer>("glBindFramebuffer");
    glFramebufferTexture2D_  = loadGL<PFN_glFramebufferTexture2D>("glFramebufferTexture2D");
    glCheckFramebufferStatus_= loadGL<PFN_glCheckFramebufferStatus>("glCheckFramebufferStatus");

    g_interopDev = wglDXOpenDeviceNV(g_dev.Get());
    if (!g_interopDev) fail("wglDXOpenDeviceNV（GL と D3D11 の GPU が違うと失敗することがある）");
    createShared();

    LARGE_INTEGER freq, t0; QueryPerformanceFrequency(&freq); QueryPerformanceCounter(&t0);
    DWORD lastTitle = GetTickCount();
    double glMsMax = 0;
    MSG msg{};
    for (;;) {
        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
            if (msg.message == WM_QUIT) goto done;
            TranslateMessage(&msg); DispatchMessageW(&msg);
        }
        if (g_resize && g_w > 0 && g_h > 0) {
            g_resize = false;
            hr = g_sc->ResizeBuffers(0, g_w, g_h, DXGI_FORMAT_UNKNOWN, kFlags);
            if (FAILED(hr)) fail("ResizeBuffers", hr);
            createShared();
        }
        WaitForSingleObjectEx(g_waitable, 1000, TRUE);   // 前の絵が出る直前まで待つ（待ち行列 1 枚）

        LARGE_INTEGER a, b; QueryPerformanceCounter(&a);
        const float t = float(double(a.QuadPart - t0.QuadPart) / double(freq.QuadPart));
        // GL で描く: lock 中は GL のもの、unlock で D3D11 に戻る（その間の同期はドライバが取る）
        if (!wglDXLockObjectsNV(g_interopDev, 1, &g_interopObj)) fail("wglDXLockObjectsNV");
        drawGL(t);
        if (!wglDXUnlockObjectsNV(g_interopDev, 1, &g_interopObj)) fail("wglDXUnlockObjectsNV");
        QueryPerformanceCounter(&b);
        const double glMs = double(b.QuadPart - a.QuadPart) * 1000.0 / double(freq.QuadPart);
        if (glMs > glMsMax) glMsMax = glMs;

        ComPtr<ID3D11Texture2D> bb;
        g_sc->GetBuffer(0, IID_PPV_ARGS(&bb));
        g_ctx->CopyResource(bb.Get(), g_shared.Get());
        hr = g_sc->Present(1, 0);
        if (FAILED(hr)) fail("Present", hr);

        if (GetTickCount() - lastTitle > 500) {
            lastTitle = GetTickCount();
            DXGI_FRAME_STATISTICS fs{};
            UINT last = 0;
            const HRESULT hs = g_sc->GetFrameStatistics(&fs);
            g_sc->GetLastPresentCount(&last);
            wchar_t title[256];
            if (SUCCEEDED(hs))
                swprintf(title, 256, L"gl_interop_test  %ls  待ち行列1  present %u  出た present %u（vblank %u）  出るまで %d 回  GL の受け渡し最大 %.1fms",
                         ten ? L"10bit" : L"8bit", last, fs.PresentCount, fs.SyncRefreshCount, int(last) - int(fs.PresentCount), glMsMax);
            else
                swprintf(title, 256, L"gl_interop_test  %ls  待ち行列1  present %u  表示統計なし（0x%08lX。合成を通っている）  GL の受け渡し最大 %.1fms",
                         ten ? L"10bit" : L"8bit", last, (unsigned long)hs, glMsMax);
            SetWindowTextW(hwnd, title);
            glMsMax = 0;
        }
    }
done:
    if (g_interopObj) wglDXUnregisterObjectNV(g_interopDev, g_interopObj);
    if (g_interopDev) wglDXCloseDeviceNV(g_interopDev);
    wglMakeCurrent(nullptr, nullptr);
    if (g_glRC) wglDeleteContext(g_glRC);
    if (g_waitable) CloseHandle(g_waitable);
    return 0;
}
