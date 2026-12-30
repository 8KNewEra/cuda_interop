#include "src/qmlui/hmd/hmdsession.h"
#include "src/qmlui/hmd/hmdpanel.h"

#include <QDebug>
#include <tlhelp32.h>
#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>

namespace {
constexpr XrViewConfigurationType kStereo = XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO;
constexpr int kDot = 64;   // レーザーの点の絵（画素）
constexpr XrPosef kIdentity = { { 0, 0, 0, 1 }, { 0, 0, 0 } };

void logLine(const char* format, ...)
{
    char s[2048];
    va_list v;
    va_start(v, format);
    vsnprintf(s, sizeof(s), format, v);
    va_end(v);
    qInfo().noquote() << "[HMD]" << QString::fromUtf8(s);
}

const char* stateName(XrSessionState s)
{
    switch (s) {
    case XR_SESSION_STATE_IDLE:         return "待機";
    case XR_SESSION_STATE_READY:        return "準備完了";
    case XR_SESSION_STATE_SYNCHRONIZED: return "同期（まだ見えていない）";
    case XR_SESSION_STATE_VISIBLE:      return "表示中（操作はほかの画面）";
    case XR_SESSION_STATE_FOCUSED:      return "表示中";
    case XR_SESSION_STATE_STOPPING:     return "停止";
    case XR_SESSION_STATE_LOSS_PENDING: return "切断";
    case XR_SESSION_STATE_EXITING:      return "終了";
    default:                            return "不明";
    }
}
// SteamVR のプロセス。vrcompositor は HMD がつながってから動く
HmdSession::SteamVr findSteamVr()
{
    HmdSession::SteamVr s;
    const HANDLE h = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (h == INVALID_HANDLE_VALUE) return s;
    PROCESSENTRY32W e{};
    e.dwSize = sizeof(e);
    for (BOOL more = Process32FirstW(h, &e); more; more = Process32NextW(h, &e)) {
        if      (!_wcsicmp(e.szExeFile, L"vrserver.exe"))     s.server = e.th32ProcessID;
        else if (!_wcsicmp(e.szExeFile, L"vrcompositor.exe")) s.compositor = e.th32ProcessID;
    }
    CloseHandle(h);
    return s;
}
template <size_t N> void copyText(char (&to)[N], const char* from) { snprintf(to, N, "%s", from); }
} // namespace

std::string HmdSession::text(XrResult r) const
{
    char s[XR_MAX_RESULT_STRING_SIZE] = {};
    if (instance_ && xr_.ResultToString && XR_SUCCEEDED(xr_.ResultToString(instance_, r, s))) return s;
    return std::to_string(int(r));
}

bool HmdSession::ok(XrResult r, const char* what, std::string& error)
{
    if (XR_SUCCEEDED(r)) return true;
    if (r == XR_ERROR_INSTANCE_LOST || r == XR_ERROR_SESSION_LOST) lost_ = true;
    error = std::string(what) + ": " + text(r);
    return false;
}

bool HmdSession::open(const std::atomic<bool>& stop, std::string& error)
{
    if (!xr_.load(error)) return false;
    logLine("ランタイム: %s", xr_.json.c_str());
    steam_ = xr_.json.find("steamxr") != std::string::npos;
    if (!connect(stop, error)) return false;

    XrGraphicsBindingD3D11KHR gfx{ XR_TYPE_GRAPHICS_BINDING_D3D11_KHR };
    gfx.device = dev_.Get();
    XrSessionCreateInfo sc{ XR_TYPE_SESSION_CREATE_INFO };
    sc.next = &gfx;
    sc.systemId = system_;
    if (!ok(xr_.CreateSession(instance_, &sc, &session_), "xrCreateSession", error)) return false;
    return createSpace(error) && createPictures(error) && createActions(error);
}

bool HmdSession::createSpace(std::string& error)
{
    XrReferenceSpaceCreateInfo rs{ XR_TYPE_REFERENCE_SPACE_CREATE_INFO };
    // 部屋の床が基準の STAGE を使う。LOCAL は、SteamVR では上下が逆（180° 回った向き）で返ることがある（PICO 4 Ultra で確認）。
    //   どちらを使っても、正面は自分で合わせ直す（HmdOutput）
    uint32_t kinds = 0;
    XrReferenceSpaceType kind[16] = {};
    if (!ok(xr_.EnumerateReferenceSpaces(session_, 16, &kinds, kind), "xrEnumerateReferenceSpaces", error)) return false;
    const bool stage = std::find(kind, kind + kinds, XR_REFERENCE_SPACE_TYPE_STAGE) != kind + kinds;
    rs.referenceSpaceType = stage ? XR_REFERENCE_SPACE_TYPE_STAGE : XR_REFERENCE_SPACE_TYPE_LOCAL;
    logLine("位置の基準: %s", stage ? "STAGE（部屋の床）" : "LOCAL");
    rs.poseInReferenceSpace = kIdentity;
    return ok(xr_.CreateReferenceSpace(session_, &rs, &space_), "xrCreateReferenceSpace", error);
}

bool HmdSession::makeInstance(std::string& error)
{
    uint32_t n = 0;
    if (!ok(xr_.EnumerateInstanceExtensionProperties(nullptr, 0, &n, nullptr), "拡張の一覧", error)) return false;
    std::vector<XrExtensionProperties> ext(n, { XR_TYPE_EXTENSION_PROPERTIES });
    if (!ok(xr_.EnumerateInstanceExtensionProperties(nullptr, n, &n, ext.data()), "拡張の一覧", error)) return false;
    bool d3d11 = false;
    for (const XrExtensionProperties& e : ext) d3d11 = d3d11 || !strcmp(e.extensionName, XR_KHR_D3D11_ENABLE_EXTENSION_NAME);
    if (!d3d11) { error = "このランタイムは D3D11 に対応していない"; return false; }

    const char* use[] = { XR_KHR_D3D11_ENABLE_EXTENSION_NAME };
    XrInstanceCreateInfo ci{ XR_TYPE_INSTANCE_CREATE_INFO };
    copyText(ci.applicationInfo.applicationName, "CUDA Master VideoViewer");
    copyText(ci.applicationInfo.engineName, "CUDA Master VideoViewer");
    ci.applicationInfo.apiVersion = XR_API_VERSION_1_0;
    ci.enabledExtensionCount = 1;
    ci.enabledExtensionNames = use;
    if (!ok(xr_.CreateInstance(&ci, &instance_), "xrCreateInstance", error)) return false;
    return xr_.loadInstance(instance_, error);
}

void HmdSession::dropInstance()
{
    if (instance_ && xr_.DestroyInstance) xr_.DestroyInstance(instance_);
    instance_ = XR_NULL_HANDLE;
    system_ = XR_NULL_SYSTEM_ID;
    lost_ = false;
}

// HMD が見つかり、GPU が決まるまで。途中で SteamVR が起動し直したら、始めからやり直す
bool HmdSession::connect(const std::atomic<bool>& stop, std::string& error)
{
    for (;;) {
        if (!createInstance(stop, error)) return false;
        if (createDevice(stop, error)) return true;
        if (stop || !steam_ || findSteamVr() == steamVr_) return false;
        logLine("SteamVR が起動し直したので、つなぎ直す");
        dropInstance();
    }
}

bool HmdSession::createInstance(const std::atomic<bool>& stop, std::string& error)
{
    // HMD。つながるまで 3 分待つ
    //   SteamVR は、インスタンスを作ると起動する。HMD の側（PICO Connect など）からの起動とぶつかると「ゲームはすでに実行されています」になり、
    //   Steam ごと終了するまで直らない。そこで、こちらからは起動しない: SteamVR が HMD とつながって動き出すまで、インスタンスを作らずに待つ。
    //   前の SteamVR のときに作ったインスタンスは「HMD がない」と答え続けるので、プロセスが変わったら捨てる
    XrSystemGetInfo gi{ XR_TYPE_SYSTEM_GET_INFO };
    gi.formFactor = XR_FORM_FACTOR_HEAD_MOUNTED_DISPLAY;
    XrResult r = XR_ERROR_FORM_FACTOR_UNAVAILABLE;
    const ULONGLONG start = GetTickCount64();
    ULONGLONG since = 0;   // steamVr_ になった時刻（0 = 始めから動いていた）
    bool waited = false;
    if (steam_) steamVr_ = findSteamVr();
    while (!stop) {
        const ULONGLONG now = GetTickCount64();
        if (steam_)
            if (const SteamVr p = findSteamVr(); !(p == steamVr_)) {
                dropInstance();
                steamVr_ = p;
                since = now;
            }
        // 動き出した直後は待つ。vrcompositor が見つからない環境でも、20 秒たてば試す
        const bool ready = !steam_ || (steamVr_.server && now - since >= (steamVr_.compositor ? 3000u : 20000u));
        if (ready) {
            if (!instance_ && !makeInstance(error)) {
                if (!waited) return false;   // 待たずに失敗したのは、設定などの問題
                logLine("つなげないので、やり直す: %s", error.c_str());
                error.clear();
                dropInstance();
                since = now;
            } else {
                r = xr_.GetSystem(instance_, &gi, &system_);
                if (r == XR_ERROR_INSTANCE_LOST || r == XR_ERROR_RUNTIME_FAILURE) {   // SteamVR が終わりかけている
                    dropInstance();
                    since = now;
                    r = XR_ERROR_FORM_FACTOR_UNAVAILABLE;
                } else if (r != XR_ERROR_FORM_FACTOR_UNAVAILABLE) break;
            }
        }
        if (now - start >= 180000) break;
        if (!waited) logLine("HMD がつながるのを待つ（3 分まで%s）", !steam_ ? "" : steamVr_.server ? "。SteamVR は起動している" : "。SteamVR は起動していない");
        waited = true;
        for (int i = 0; i < 5 && !stop; ++i) Sleep(200);
    }
    if (stop) return false;
    if (waited && XR_SUCCEEDED(r)) logLine("HMD がつながった（%.0f 秒）", (GetTickCount64() - start) / 1000.0);
    if (r == XR_ERROR_FORM_FACTOR_UNAVAILABLE) { error = "HMD が見つかりません。HMD を PC につなぎ、SteamVR の部屋が見える状態にしてください。"; return false; }
    if (!ok(r, "xrGetSystem", error)) return false;
    XrInstanceProperties ip{ XR_TYPE_INSTANCE_PROPERTIES };
    if (XR_SUCCEEDED(xr_.GetInstanceProperties(instance_, &ip)))
        logLine("名前: %s %u.%u.%u", ip.runtimeName, unsigned(XR_VERSION_MAJOR(ip.runtimeVersion)), unsigned(XR_VERSION_MINOR(ip.runtimeVersion)), unsigned(XR_VERSION_PATCH(ip.runtimeVersion)));
    XrSystemProperties sp{ XR_TYPE_SYSTEM_PROPERTIES };
    if (XR_SUCCEEDED(xr_.GetSystemProperties(instance_, system_, &sp)))
        logLine("HMD: %s（絵の上限 %u×%u、レイヤー %u 枚）", sp.systemName, sp.graphicsProperties.maxSwapchainImageWidth, sp.graphicsProperties.maxSwapchainImageHeight,
                sp.graphicsProperties.maxLayerCount);

    // 不透明で出せること
    uint32_t m = 0;
    XrEnvironmentBlendMode modes[8] = {};
    if (!ok(xr_.EnumerateEnvironmentBlendModes(instance_, system_, kStereo, 8, &m, modes), "xrEnumerateEnvironmentBlendModes", error)) return false;
    if (std::find(modes, modes + m, XR_ENVIRONMENT_BLEND_MODE_OPAQUE) == modes + m) { error = "不透明の表示に対応していない"; return false; }
    return true;
}

// ランタイムが指定する GPU で D3D11 を用意する
bool HmdSession::createDevice(const std::atomic<bool>& stop, std::string& error)
{
    Microsoft::WRL::ComPtr<IDXGIFactory1> factory;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) { error = "DXGI を使えない"; return false; }
    DXGI_ADAPTER_DESC1 desc{};
    // HMD をつないだ直後は、GPU がまだ決まっていない（どの GPU とも合わない番号が返る）ことがあるので、30 秒まで聞き直す
    for (int t = 0; t < 60 && !stop; ++t) {
        if (t) Sleep(500);
        if (steam_ && !(findSteamVr() == steamVr_)) { error = "SteamVR が起動し直した"; return false; }
        XrGraphicsRequirementsD3D11KHR need{ XR_TYPE_GRAPHICS_REQUIREMENTS_D3D11_KHR };
        if (!ok(xr_.GetD3D11GraphicsRequirementsKHR(instance_, system_, &need), "xrGetD3D11GraphicsRequirementsKHR", error)) return false;
        for (UINT i = 0; factory->EnumAdapters1(i, adapter_.ReleaseAndGetAddressOf()) == S_OK; ++i) {
            adapter_->GetDesc1(&desc);
            if (desc.AdapterLuid.LowPart == need.adapterLuid.LowPart && desc.AdapterLuid.HighPart == need.adapterLuid.HighPart) break;
            adapter_.Reset();
        }
        if (adapter_) break;
        if (t == 0) logLine("HMD の GPU が決まるのを待つ（30 秒まで）。返ってきた番号: %08lx:%08lx", (unsigned long)need.adapterLuid.HighPart, (unsigned long)need.adapterLuid.LowPart);
    }
    if (!adapter_) { error = "HMD の準備ができていません。HMD の中に SteamVR の部屋が見える状態にしてから、もう一度オンにしてください。\n\n"
                             "部屋が見えないときや、SteamVR を閉じた後は、SteamVR・Steam・HMD の接続アプリ（PICO Connect など）をすべて終了し、"
                             "HMD をつなぎ直してから SteamVR を起動してください。"; return false; }
    logLine("GPU: %s", toUtf8(desc.Description).c_str());
    const D3D_FEATURE_LEVEL levels[] = { D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0 };
    const HRESULT hr = D3D11CreateDevice(adapter_.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr, D3D11_CREATE_DEVICE_BGRA_SUPPORT, levels, 2, D3D11_SDK_VERSION, &dev_, nullptr, &ctx_);
    if (FAILED(hr)) { error = "D3D11 のデバイスを作れない（" + std::to_string(hr) + "）"; return false; }
    Microsoft::WRL::ComPtr<ID3D10Multithread> mt;   // ランタイムが別のスレッドから使うことがある
    if (SUCCEEDED(dev_.As(&mt))) mt->SetMultithreadProtected(TRUE);
    return true;
}

bool HmdSession::createPictures(std::string& error)
{
    uint32_t n = 0;
    XrViewConfigurationView views[2] = { { XR_TYPE_VIEW_CONFIGURATION_VIEW }, { XR_TYPE_VIEW_CONFIGURATION_VIEW } };
    if (!ok(xr_.EnumerateViewConfigurationViews(instance_, system_, kStereo, 2, &n, views), "xrEnumerateViewConfigurationViews", error)) return false;
    // 8 の倍数にする（ランタイムが丸めると、コピーの大きさが合わなくなる）
    auto size = [&](uint32_t want, uint32_t most) { return int(std::min(want + 7, most) / 8 * 8); };
    eyeW_ = size(std::max(views[0].recommendedImageRectWidth, views[1].recommendedImageRectWidth), std::min(views[0].maxImageRectWidth, 8192u));
    eyeH_ = size(std::max(views[0].recommendedImageRectHeight, views[1].recommendedImageRectHeight), std::min(views[0].maxImageRectHeight, 16384u));
    logLine("片目の絵: おすすめ %u×%u → %d×%d", views[0].recommendedImageRectWidth, views[0].recommendedImageRectHeight, eyeW_, eyeH_);

    if (!ok(xr_.EnumerateSwapchainFormats(session_, 0, &n, nullptr), "xrEnumerateSwapchainFormats", error)) return false;
    std::vector<int64_t> formats(n);
    if (!ok(xr_.EnumerateSwapchainFormats(session_, n, &n, formats.data()), "xrEnumerateSwapchainFormats", error)) return false;
    if (std::find(formats.begin(), formats.end(), int64_t(DXGI_FORMAT_R16G16B16A16_FLOAT)) == formats.end()) { error = "RGBA16F の絵に対応していない"; return false; }

    if (!createChain(picture_, DXGI_FORMAT_R16G16B16A16_FLOAT, eyeW_ * 2, eyeH_, error)) return false;
    if (std::find(formats.begin(), formats.end(), int64_t(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB)) == formats.end()) { error = "RGBA8 sRGB の絵に対応していない"; return false; }
    if (!createChain(panel_, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, HmdPanel::kW, HmdPanel::kTallest, error)) return false;

    // レーザーと点の絵は変わらないので、ここで 1 回だけ書く。点は白い丸に暗い縁、レーザーは左右の端がぼけた帯
    if (!createChain(pointer_, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, kDot, kDot * 2, error)) return false;
    std::vector<uint8_t> px(size_t(kDot) * kDot * 2 * 4);
    for (int y = 0; y < kDot * 2; ++y)
        for (int x = 0; x < kDot; ++x) {
            const float cx = x + 0.5f - kDot / 2.0f, cy = y + 0.5f - kDot / 2.0f, r = std::sqrt(cx * cx + cy * cy);
            const bool  dot = y < kDot;
            const float in = std::clamp(kDot * 0.32f - r + 0.5f, 0.0f, 1.0f);
            const float cover = dot ? std::max(in, 0.7f * std::clamp((kDot * 0.46f - r) / 4.0f, 0.0f, 1.0f)) : 0.75f * std::clamp((kDot * 0.45f - std::fabs(cx)) / (kDot * 0.2f), 0.0f, 1.0f);
            uint8_t* p = &px[(size_t(y) * kDot + x) * 4];
            p[0] = p[1] = p[2] = uint8_t(std::lround(dot ? 255 * in : 230.0f));
            p[3] = uint8_t(std::lround(255 * cover));
        }
    return writeChain(pointer_, error, [&](ID3D11Texture2D* t) { ctx_->UpdateSubresource(t, 0, nullptr, px.data(), kDot * 4, 0); });
}

bool HmdSession::createChain(Chain& c, int64_t format, int w, int h, std::string& error)
{
    XrSwapchainCreateInfo ci{ XR_TYPE_SWAPCHAIN_CREATE_INFO };
    ci.usageFlags = XR_SWAPCHAIN_USAGE_SAMPLED_BIT | XR_SWAPCHAIN_USAGE_COLOR_ATTACHMENT_BIT | XR_SWAPCHAIN_USAGE_TRANSFER_DST_BIT;
    ci.format = format;
    ci.sampleCount = ci.faceCount = ci.arraySize = ci.mipCount = 1;
    ci.width = uint32_t(w);
    ci.height = uint32_t(h);
    if (!ok(xr_.CreateSwapchain(session_, &ci, &c.chain), "xrCreateSwapchain", error)) return false;
    uint32_t n = 0;
    if (!ok(xr_.EnumerateSwapchainImages(c.chain, 0, &n, nullptr), "xrEnumerateSwapchainImages", error)) return false;
    c.images.assign(n, { XR_TYPE_SWAPCHAIN_IMAGE_D3D11_KHR });
    if (!ok(xr_.EnumerateSwapchainImages(c.chain, n, &n, reinterpret_cast<XrSwapchainImageBaseHeader*>(c.images.data())), "xrEnumerateSwapchainImages", error)) return false;
    c.w = w;
    c.h = h;
    return true;
}

template <class Write> bool HmdSession::writeChain(Chain& c, std::string& error, Write write)
{
    uint32_t i = 0;
    XrSwapchainImageAcquireInfo ai{ XR_TYPE_SWAPCHAIN_IMAGE_ACQUIRE_INFO };
    if (!ok(xr_.AcquireSwapchainImage(c.chain, &ai, &i), "xrAcquireSwapchainImage", error)) return false;
    XrSwapchainImageWaitInfo wi{ XR_TYPE_SWAPCHAIN_IMAGE_WAIT_INFO };
    wi.timeout = XR_INFINITE_DURATION;
    if (!ok(xr_.WaitSwapchainImage(c.chain, &wi), "xrWaitSwapchainImage", error)) return false;
    if (i < c.images.size()) write(c.images[i].texture);
    XrSwapchainImageReleaseInfo ri{ XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO };
    return ok(xr_.ReleaseSwapchainImage(c.chain, &ri), "xrReleaseSwapchainImage", error);
}

bool HmdSession::createActions(std::string& error)
{
    XrActionSetCreateInfo si{ XR_TYPE_ACTION_SET_CREATE_INFO };
    copyText(si.actionSetName, "main");
    copyText(si.localizedActionSetName, "main");
    if (!ok(xr_.CreateActionSet(instance_, &si, &actions_), "xrCreateActionSet", error)) return false;
    const char *triggerName[2] = { "trigger_left", "trigger_right" }, *aimName[2] = { "aim_left", "aim_right" };
    auto make = [&](auto& b, const char* name, const char* label, XrActionType type) {
        XrActionCreateInfo ai{ XR_TYPE_ACTION_CREATE_INFO };
        copyText(ai.actionName, name);
        copyText(ai.localizedActionName, label);
        ai.actionType = type;
        return ok(xr_.CreateAction(actions_, &ai, &b.action), "xrCreateAction", error);
    };
    if (!make(play_, "play", "Play / Pause", XR_ACTION_TYPE_BOOLEAN_INPUT) || !make(recenter_, "recenter", "Recenter", XR_ACTION_TYPE_BOOLEAN_INPUT)
        || !make(stickX_, "stick_x", "Seek", XR_ACTION_TYPE_FLOAT_INPUT) || !make(stickY_, "stick_y", "Screen size", XR_ACTION_TYPE_FLOAT_INPUT)) return false;
    for (int i = 0; i < 2; ++i) {
        if (!make(trigger_[i], triggerName[i], i ? "Select (right)" : "Select (left)", XR_ACTION_TYPE_BOOLEAN_INPUT)
            || !make(aim_[i], aimName[i], i ? "Pointer (right)" : "Pointer (left)", XR_ACTION_TYPE_POSE_INPUT)) return false;
        XrActionSpaceCreateInfo ac{ XR_TYPE_ACTION_SPACE_CREATE_INFO };
        ac.action = aim_[i].action;
        ac.poseInActionSpace = kIdentity;
        if (!ok(xr_.CreateActionSpace(session_, &ac, &aim_[i].space), "xrCreateActionSpace", error)) return false;
    }

    struct Bind { XrAction action; const char* path; };
    auto suggest = [&](const char* profile, std::initializer_list<Bind> list) {
        std::vector<XrActionSuggestedBinding> v;
        XrPath p = XR_NULL_PATH;
        for (const Bind& b : list)
            if (XR_SUCCEEDED(xr_.StringToPath(instance_, b.path, &p))) v.push_back({ b.action, p });
        XrInteractionProfileSuggestedBinding s{ XR_TYPE_INTERACTION_PROFILE_SUGGESTED_BINDING };
        if (XR_FAILED(xr_.StringToPath(instance_, profile, &s.interactionProfile))) return;
        s.countSuggestedBindings = uint32_t(v.size());
        s.suggestedBindings = v.data();
        const XrResult r = xr_.SuggestInteractionProfileBindings(instance_, &s);
        if (XR_FAILED(r)) logLine("コントローラーの割り当てができない（%s）: %s", profile, text(r).c_str());   // 無くても映像は見られる
    };
    #define L_ "/user/hand/left/input/"
    #define R_ "/user/hand/right/input/"
    suggest("/interaction_profiles/khr/simple_controller", { { trigger_[0].action, L_ "select/click" }, { trigger_[1].action, R_ "select/click" },
        { aim_[0].action, L_ "aim/pose" }, { aim_[1].action, R_ "aim/pose" }, { recenter_.action, L_ "menu/click" }, { recenter_.action, R_ "menu/click" } });
    suggest("/interaction_profiles/oculus/touch_controller", {
        { trigger_[0].action, L_ "trigger/value" }, { trigger_[1].action, R_ "trigger/value" }, { aim_[0].action, L_ "aim/pose" }, { aim_[1].action, R_ "aim/pose" },
        { play_.action, L_ "x/click" }, { play_.action, R_ "a/click" },
        { recenter_.action, L_ "y/click" }, { recenter_.action, R_ "b/click" },
        { stickX_.action, L_ "thumbstick/x" }, { stickX_.action, R_ "thumbstick/x" }, { stickY_.action, L_ "thumbstick/y" }, { stickY_.action, R_ "thumbstick/y" } });
    #undef L_
    #undef R_
    XrSessionActionSetsAttachInfo at{ XR_TYPE_SESSION_ACTION_SETS_ATTACH_INFO };
    at.countActionSets = 1;
    at.actionSets = &actions_;
    return ok(xr_.AttachSessionActionSets(session_, &at), "xrAttachSessionActionSets", error);
}

void HmdSession::readButtons()
{
    for (Button* b : { &play_, &recenter_, &trigger_[0], &trigger_[1] }) b->pressed = false;
    stickX_.value = stickY_.value = 0;
    if (state_ != XR_SESSION_STATE_FOCUSED) { trigger_[0].down = trigger_[1].down = false; return; }
    const XrActiveActionSet set = { actions_, XR_NULL_PATH };
    XrActionsSyncInfo si{ XR_TYPE_ACTIONS_SYNC_INFO };
    si.countActiveActionSets = 1;
    si.activeActionSets = &set;
    if (xr_.SyncActions(session_, &si) != XR_SUCCESS) return;
    XrActionStateGetInfo gi{ XR_TYPE_ACTION_STATE_GET_INFO };
    for (Button* b : { &play_, &recenter_, &trigger_[0], &trigger_[1] }) {
        gi.action = b->action;
        XrActionStateBoolean s{ XR_TYPE_ACTION_STATE_BOOLEAN };
        const bool down = XR_SUCCEEDED(xr_.GetActionStateBoolean(session_, &gi, &s)) && s.isActive && s.currentState;
        b->pressed = down && !b->down;
        b->down = down;
    }
    for (Axis* x : { &stickX_, &stickY_ }) {   // 左右のうち、大きく倒した方の値になる
        gi.action = x->action;
        XrActionStateFloat s{ XR_TYPE_ACTION_STATE_FLOAT };
        if (XR_SUCCEEDED(xr_.GetActionStateFloat(session_, &gi, &s)) && s.isActive) x->value = s.currentState;
    }
}

// トリガーと、コントローラーの指す向き（readButtons の後に）
void HmdSession::readHands(XrTime time)
{
    for (int i = 0; i < 2; ++i) {
        Hand& h = hand_[i];
        h = Hand();
        if (state_ != XR_SESSION_STATE_FOCUSED) continue;
        h.down = trigger_[i].down;
        h.pressed = trigger_[i].pressed;
        XrSpaceLocation at{ XR_TYPE_SPACE_LOCATION };
        constexpr XrSpaceLocationFlags need = XR_SPACE_LOCATION_ORIENTATION_VALID_BIT | XR_SPACE_LOCATION_POSITION_VALID_BIT;
        h.tracked = XR_SUCCEEDED(xr_.LocateSpace(aim_[i].space, space_, time, &at)) && (at.locationFlags & need) == need;
        if (h.tracked) h.aim = at.pose;
    }
}

void HmdSession::close()
{
    for (Chain* c : { &picture_, &panel_, &pointer_ }) {
        if (c->chain) xr_.DestroySwapchain(c->chain);
        *c = Chain();
    }
    for (Aim& a : aim_) {
        if (a.space) xr_.DestroySpace(a.space);
        a = Aim();
    }
    if (space_) xr_.DestroySpace(space_);
    if (session_) xr_.DestroySession(session_);
    if (actions_) xr_.DestroyActionSet(actions_);
    dropInstance();
    space_ = XR_NULL_HANDLE;
    session_ = XR_NULL_HANDLE;
    actions_ = XR_NULL_HANDLE;
    running_ = hasPicture_ = false;

    // D3D11 は、放したテクスチャを次に命令を出すときまで残す。デバイスはランタイムが持ったままになるので（SteamVR）、
    //   ここで出しておかないと、オンにするたびに約 0.75 GB 残る
    if (ctx_) { ctx_->ClearState(); ctx_->Flush(); }
    ctx_.Reset();
    dev_.Reset();
}

void HmdSession::requestExit()
{
    if (!running_ || XR_FAILED(xr_.RequestExitSession(session_))) ended_ = true;
}

bool HmdSession::poll()
{
    for (;;) {
        XrEventDataBuffer e{ XR_TYPE_EVENT_DATA_BUFFER };
        const XrResult r = xr_.PollEvent(instance_, &e);
        if (r == XR_EVENT_UNAVAILABLE) break;
        if (XR_FAILED(r)) { logLine("xrPollEvent: %s", text(r).c_str()); lost_ = true; return false; }
        if (e.type == XR_TYPE_EVENT_DATA_INSTANCE_LOSS_PENDING) { logLine("ランタイムが終了した"); lost_ = true; return false; }
        if (e.type != XR_TYPE_EVENT_DATA_SESSION_STATE_CHANGED) continue;
        state_ = reinterpret_cast<const XrEventDataSessionStateChanged&>(e).state;
        logLine("[状態] %s", stateName(state_));
        if (state_ == XR_SESSION_STATE_READY) {
            XrSessionBeginInfo bi{ XR_TYPE_SESSION_BEGIN_INFO };
            bi.primaryViewConfigurationType = kStereo;
            const XrResult b = xr_.BeginSession(session_, &bi);
            if (XR_FAILED(b)) { logLine("xrBeginSession: %s", text(b).c_str()); lost_ = true; return false; }
            running_ = true;
        } else if (state_ == XR_SESSION_STATE_STOPPING) {
            running_ = false;
            if (const XrResult b = xr_.EndSession(session_); XR_FAILED(b)) logLine("xrEndSession: %s", text(b).c_str());   // この後 EXITING か LOSS_PENDING が来る
        } else if (state_ == XR_SESSION_STATE_EXITING || state_ == XR_SESSION_STATE_LOSS_PENDING) {
            running_ = false;
            return false;
        }
    }
    return !ended_;
}

bool HmdSession::beginFrame(Frame& f, std::string& error)
{
    f = Frame();
    XrFrameWaitInfo wi{ XR_TYPE_FRAME_WAIT_INFO };
    XrFrameState fs{ XR_TYPE_FRAME_STATE };
    if (!ok(xr_.WaitFrame(session_, &wi, &fs), "xrWaitFrame", error)) return false;
    f.time = fs.predictedDisplayTime;
    f.period = fs.predictedDisplayPeriod;
    f.draw = fs.shouldRender;
    XrFrameBeginInfo bi{ XR_TYPE_FRAME_BEGIN_INFO };
    if (!ok(xr_.BeginFrame(session_, &bi), "xrBeginFrame", error)) return false;
    readButtons();
    readHands(f.time);

    XrViewLocateInfo li{ XR_TYPE_VIEW_LOCATE_INFO };
    li.viewConfigurationType = kStereo;
    li.displayTime = f.time;
    li.space = space_;
    XrViewState vs{ XR_TYPE_VIEW_STATE };
    XrView v[2] = { { XR_TYPE_VIEW }, { XR_TYPE_VIEW } };
    uint32_t n = 0;
    const XrResult r = xr_.LocateViews(session_, &li, &vs, 2, &n, v);
    const bool tracked = XR_SUCCEEDED(r) && n == 2 && (vs.viewStateFlags & XR_VIEW_STATE_ORIENTATION_VALID_BIT);
    const bool position = vs.viewStateFlags & XR_VIEW_STATE_POSITION_VALID_BIT;
    for (int i = 0; i < 2; ++i) {
        f.eye[i].pose = tracked ? v[i].pose : kIdentity;
        if (!position) f.eye[i].pose.position = { 0, 0, 0 };
        const XrFovf& a = v[i].fov;
        f.eye[i].fov = a.angleRight > a.angleLeft && a.angleUp > a.angleDown ? a : XrFovf{ -0.8f, 0.8f, 0.8f, -0.8f };   // 取れないとき（黒い絵にだけ使う）
    }
    f.draw = f.draw && tracked;
    return true;
}

bool HmdSession::submit(const Frame& f, ID3D11Texture2D* picture, std::string& error)
{
    const bool done = writeChain(picture_, error, [&](ID3D11Texture2D* t) {
        const D3D11_BOX box = { 0, 0, 0, UINT(eyeW_ * 2), UINT(eyeH_), 1 };
        ctx_->CopySubresourceRegion(t, 0, 0, 0, 0, picture, 0, &box);
    });
    if (!done) return false;
    shown_[0] = f.eye[0];
    shown_[1] = f.eye[1];
    hasPicture_ = true;
    return true;
}

bool HmdSession::submitBlack(const Frame& f, std::string& error)
{
    HRESULT hr = S_OK;
    const bool done = writeChain(picture_, error, [&](ID3D11Texture2D* t) {
        const CD3D11_RENDER_TARGET_VIEW_DESC desc(D3D11_RTV_DIMENSION_TEXTURE2D, DXGI_FORMAT_R16G16B16A16_FLOAT);   // ランタイムの絵は、型の決まっていない形式のことがある
        Microsoft::WRL::ComPtr<ID3D11RenderTargetView> view;
        hr = dev_->CreateRenderTargetView(t, &desc, &view);
        const float black[4] = { 0, 0, 0, 1 };
        if (SUCCEEDED(hr)) ctx_->ClearRenderTargetView(view.Get(), black);
    });
    if (!done) return false;
    if (FAILED(hr)) { error = "黒い絵を作れない（" + std::to_string(hr) + "）"; return false; }
    shown_[0] = f.eye[0];
    shown_[1] = f.eye[1];
    hasPicture_ = true;
    return true;
}

bool HmdSession::submitPanel(const void* rgba, int bytesPerLine, int height, std::string& error)
{
    return writeChain(panel_, error, [&](ID3D11Texture2D* t) {
        const D3D11_BOX box = { 0, 0, 0, UINT(panel_.w), UINT(height), 1 };
        ctx_->UpdateSubresource(t, 0, &box, rgba, UINT(bytesPerLine), 0);
    });
}

// 手から当たった所までの細い板。長い辺がレーザーに沿い、面が目を向く
static XrPosef rayPose(const XrVector3f& from, const XrVector3f& to, const XrVector3f& eye, float& length)
{
    auto sub = [](const XrVector3f& a, const XrVector3f& b) { return XrVector3f{ a.x - b.x, a.y - b.y, a.z - b.z }; };
    auto dot = [](const XrVector3f& a, const XrVector3f& b) { return a.x * b.x + a.y * b.y + a.z * b.z; };
    auto unit = [&](XrVector3f v) { const float n = std::sqrt(std::max(dot(v, v), 1e-12f)); return XrVector3f{ v.x / n, v.y / n, v.z / n }; };
    const XrVector3f d = sub(to, from), mid = { 0.5f * (from.x + to.x), 0.5f * (from.y + to.y), 0.5f * (from.z + to.z) };
    length = std::sqrt(dot(d, d));
    const XrVector3f y = unit(d);
    XrVector3f z = sub(eye, mid);
    const float k = dot(z, y);
    z = { z.x - k * y.x, z.y - k * y.y, z.z - k * y.z };
    if (dot(z, z) < 1e-8f) z = std::fabs(y.y) < 0.9f ? XrVector3f{ -y.x * y.y, 1 - y.y * y.y, -y.z * y.y } : XrVector3f{ 1 - y.x * y.x, -y.x * y.y, -y.x * y.z };   // 目がレーザーの線の上にある
    z = unit(z);
    const XrVector3f x = { y.y * z.z - y.z * z.y, y.z * z.x - y.x * z.z, y.x * z.y - y.y * z.x };
    // 直交する 3 つの向き → 四元数（一番大きい成分から求める）
    const float w2 = 1 + x.x + y.y + z.z, x2 = 1 + x.x - y.y - z.z, y2 = 1 - x.x + y.y - z.z, z2 = 1 - x.x - y.y + z.z;
    const float most = std::max({ w2, x2, y2, z2 }), s = 0.5f / std::sqrt(most);
    XrQuaternionf q;
    if (most == w2)      q = { (y.z - z.y) * s, (z.x - x.z) * s, (x.y - y.x) * s, w2 * s };
    else if (most == x2) q = { x2 * s, (y.x + x.y) * s, (z.x + x.z) * s, (y.z - z.y) * s };
    else if (most == y2) q = { (y.x + x.y) * s, y2 * s, (z.y + y.z) * s, (z.x - x.z) * s };
    else                 q = { (z.x + x.z) * s, (z.y + y.z) * s, z2 * s, (x.y - y.x) * s };
    return { q, mid };
}

bool HmdSession::endFrame(const Frame& f, bool show, const Overlay& o, std::string& error)
{
    XrCompositionLayerProjectionView pv[2] = {};
    for (int i = 0; i < 2; ++i) {
        pv[i].type = XR_TYPE_COMPOSITION_LAYER_PROJECTION_VIEW;
        pv[i].pose = shown_[i].pose;
        pv[i].fov = shown_[i].fov;
        pv[i].subImage.swapchain = picture_.chain;
        pv[i].subImage.imageRect = { { i * eyeW_, 0 }, { eyeW_, eyeH_ } };
    }
    XrCompositionLayerProjection proj{ XR_TYPE_COMPOSITION_LAYER_PROJECTION };
    proj.space = space_;
    proj.viewCount = 2;
    proj.views = pv;
    // 後のものほど手前
    const XrCompositionLayerBaseHeader* layers[4];
    uint32_t count = 0;
    if (show && hasPicture_) layers[count++] = reinterpret_cast<const XrCompositionLayerBaseHeader*>(&proj);
    XrCompositionLayerQuad quad[3];
    int quads = 0;
    auto add = [&](const Chain& c, const XrRect2Di& part, const XrPosef& pose, float w, float h) {
        XrCompositionLayerQuad& q = quad[quads++];
        q = { XR_TYPE_COMPOSITION_LAYER_QUAD };
        q.layerFlags = XR_COMPOSITION_LAYER_BLEND_TEXTURE_SOURCE_ALPHA_BIT | XR_COMPOSITION_LAYER_UNPREMULTIPLIED_ALPHA_BIT;
        q.space = space_;
        q.eyeVisibility = XR_EYE_VISIBILITY_BOTH;
        q.subImage.swapchain = c.chain;
        q.subImage.imageRect = part;
        q.pose = pose;
        q.size = { w, h };
        layers[count++] = reinterpret_cast<const XrCompositionLayerBaseHeader*>(&q);
    };
    if (o.show && f.draw) {
        add(panel_, { { 0, 0 }, { panel_.w, o.pixels } }, o.pose, o.w, o.h);
        if (o.ray) {
            float length = 0;
            const XrPosef pose = rayPose(o.from, o.to, f.head(), length);
            if (length > 0.01f) add(pointer_, { { 0, kDot }, { kDot, kDot } }, pose, 0.005f, length);
        }
        if (o.dot) add(pointer_, { { 0, 0 }, { kDot, kDot } }, { o.pose.orientation, o.to }, 0.022f, 0.022f);
    }
    XrFrameEndInfo ei{ XR_TYPE_FRAME_END_INFO };
    ei.displayTime = f.time;
    ei.environmentBlendMode = XR_ENVIRONMENT_BLEND_MODE_OPAQUE;
    ei.layerCount = count;
    ei.layers = layers;
    return ok(xr_.EndFrame(session_, &ei), "xrEndFrame", error);
}
