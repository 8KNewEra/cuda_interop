// OpenXR のランタイム（SteamVR など）を見つけて、関数を取り出す
//   ふつうは Khronos のローダー（openxr_loader.dll）がする仕事。DLL を増やさないため、同じ手順を自分でする:
//   レジストリの ActiveRuntime（または環境変数 XR_RUNTIME_JSON）→ JSON の library_path → DLL → xrNegotiateLoaderRuntimeInterface
//   ローダーとの違い: API レイヤー（OpenXR Toolkit など、間に挟まる追加機能）は読み込まない
#ifndef XRRUNTIME_H
#define XRRUNTIME_H

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <d3d11.h>
#define XR_NO_PROTOTYPES
#define XR_USE_PLATFORM_WIN32
#define XR_USE_GRAPHICS_API_D3D11
#include <openxr.h>
#include <openxr_platform.h>
#include <string>

// 使う関数の一覧（インスタンスを作った後に取るもの）
#define XR_FUNCTIONS(X) \
    X(DestroyInstance) X(GetInstanceProperties) X(GetSystem) X(GetSystemProperties) X(PollEvent) X(ResultToString) X(StringToPath) \
    X(CreateSession) X(DestroySession) X(BeginSession) X(EndSession) X(RequestExitSession) \
    X(EnumerateReferenceSpaces) X(CreateReferenceSpace) X(DestroySpace) X(CreateActionSpace) X(LocateSpace) X(EnumerateViewConfigurationViews) X(EnumerateEnvironmentBlendModes) \
    X(EnumerateSwapchainFormats) X(CreateSwapchain) X(DestroySwapchain) X(EnumerateSwapchainImages) \
    X(AcquireSwapchainImage) X(WaitSwapchainImage) X(ReleaseSwapchainImage) \
    X(WaitFrame) X(BeginFrame) X(EndFrame) X(LocateViews) \
    X(CreateActionSet) X(DestroyActionSet) X(CreateAction) X(SuggestInteractionProfileBindings) X(AttachSessionActionSets) X(SyncActions) X(GetActionStateBoolean) X(GetActionStateFloat) \
    X(GetD3D11GraphicsRequirementsKHR)

struct XrRuntime
{
    PFN_xrEnumerateInstanceExtensionProperties EnumerateInstanceExtensionProperties = nullptr;
    PFN_xrCreateInstance CreateInstance = nullptr;
#define X(n) PFN_xr##n n = nullptr;
    XR_FUNCTIONS(X)
#undef X

    std::string json;   // 登録されていた JSON（記録用）

    // DLL を読み込んで、インスタンスを作るまでに使う関数を取る
    bool load(std::string& error);
    // 残りの関数を取る。どれか 1 つでも無ければ false
    bool loadInstance(XrInstance instance, std::string& error);

private:
    PFN_xrGetInstanceProcAddr getProc_ = nullptr;
};

// 動いている SteamVR のプロセス（0 = 動いていない）。vrcompositor は HMD がつながってから動く
struct SteamVr
{
    DWORD server = 0, compositor = 0;
    bool operator==(const SteamVr& o) const { return server == o.server && compositor == o.compositor; }
    static bool isRuntime();     // 登録されている OpenXR のランタイムが SteamVR か
    static SteamVr find();       // 数 ms かかる
};
// SteamVR が動き出すのを待つ。動き出した直後につなぐと HMD の側からの起動とぶつかるので、落ち着くまで待つ
//   （理由は HmdSession::createInstance）。時刻は GetTickCount64
struct SteamVrWatch
{
    SteamVr   seen;              // 最後に見たもの
    ULONGLONG since = 0;         // それを見始めた時刻（0 = 始めから動いていた）
    bool update(const SteamVr& now, ULONGLONG ms) { if (now == seen) return false; seen = now; since = ms; return true; }   // true = 替わった
    // vrcompositor が見つからない環境でも、20 秒たてば試す
    bool ready(ULONGLONG ms) const { return seen.server && ms - since >= (seen.compositor ? 3000u : 20000u); }
};

std::string toUtf8(const std::wstring& s);
std::wstring toWide(const std::string& s);

#endif // XRRUNTIME_H
