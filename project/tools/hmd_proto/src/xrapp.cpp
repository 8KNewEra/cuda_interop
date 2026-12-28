#include "xrapp.h"
#include "eye_render.h"   // eyeTo8
#include "log.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace {
constexpr XrViewConfigurationType kStereo = XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO;
constexpr XrPosef kIdentity = { { 0, 0, 0, 1 }, { 0, 0, 0 } };

double nowMs() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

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
const char* formatName(int64_t f)
{
    switch (f) {
    case DXGI_FORMAT_R16G16B16A16_FLOAT:  return "RGBA16F";
    case DXGI_FORMAT_R10G10B10A2_UNORM:   return "RGB10A2";
    case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: return "RGBA8_SRGB";
    case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB: return "BGRA8_SRGB";
    case DXGI_FORMAT_R8G8B8A8_UNORM:      return "RGBA8";
    case DXGI_FORMAT_B8G8R8A8_UNORM:      return "BGRA8";
    case DXGI_FORMAT_R32G32B32A32_FLOAT:  return "RGBA32F";
    case DXGI_FORMAT_D32_FLOAT:           return "D32F";
    case DXGI_FORMAT_D16_UNORM:           return "D16";
    default:                              return nullptr;
    }
}
template <size_t N> void copyText(char (&to)[N], const char* from) { snprintf(to, N, "%s", from); }
} // namespace

std::string XrApp::text(XrResult r) const
{
    char s[XR_MAX_RESULT_STRING_SIZE] = {};
    if (instance_ && xr_.ResultToString && XR_SUCCEEDED(xr_.ResultToString(instance_, r, s))) return s;
    return std::to_string(int(r));
}

bool XrApp::ok(XrResult r, const char* what, std::string& error)
{
    if (XR_SUCCEEDED(r)) return true;
    error = std::string(what) + ": " + text(r);
    return false;
}

bool XrApp::open(float scale, bool force8, std::string& error)
{
    if (!xr_.load(error)) return false;
    logLine("ランタイム: %s", xr_.json.c_str());
    if (!createInstance(error) || !createDevice(error)) return false;

    XrGraphicsBindingD3D11KHR gfx{ XR_TYPE_GRAPHICS_BINDING_D3D11_KHR };
    gfx.device = dev_.Get();
    XrSessionCreateInfo sc{ XR_TYPE_SESSION_CREATE_INFO };
    sc.next = &gfx;
    sc.systemId = system_;
    if (!ok(xr_.CreateSession(instance_, &sc, &session_), "xrCreateSession", error)) return false;
    XrReferenceSpaceCreateInfo rs{ XR_TYPE_REFERENCE_SPACE_CREATE_INFO };
    // 部屋の床が基準の STAGE を使う。LOCAL は、SteamVR では上下が逆（180° 回った向き）で返ることがある（PICO 4 Ultra で確認）。
    //   どちらを使っても、正面は自分で合わせ直す（main.cpp）
    uint32_t kinds = 0;
    XrReferenceSpaceType kind[16] = {};
    if (!ok(xr_.EnumerateReferenceSpaces(session_, 16, &kinds, kind), "xrEnumerateReferenceSpaces", error)) return false;
    const bool stage = std::find(kind, kind + kinds, XR_REFERENCE_SPACE_TYPE_STAGE) != kind + kinds;
    rs.referenceSpaceType = stage ? XR_REFERENCE_SPACE_TYPE_STAGE : XR_REFERENCE_SPACE_TYPE_LOCAL;
    logLine("位置の基準: %s", stage ? "STAGE（部屋の床）" : "LOCAL");
    rs.poseInReferenceSpace = kIdentity;
    if (!ok(xr_.CreateReferenceSpace(session_, &rs, &space_), "xrCreateReferenceSpace", error)) return false;
    return createPictures(scale, force8, error) && createActions(error);
}

bool XrApp::createInstance(std::string& error)
{
    uint32_t n = 0;
    if (!ok(xr_.EnumerateInstanceExtensionProperties(nullptr, 0, &n, nullptr), "拡張の一覧", error)) return false;
    std::vector<XrExtensionProperties> ext(n, { XR_TYPE_EXTENSION_PROPERTIES });
    if (!ok(xr_.EnumerateInstanceExtensionProperties(nullptr, n, &n, ext.data()), "拡張の一覧", error)) return false;
    bool d3d11 = false;
    std::string list;
    for (const XrExtensionProperties& e : ext) {
        d3d11 = d3d11 || !strcmp(e.extensionName, XR_KHR_D3D11_ENABLE_EXTENSION_NAME);
        list += (list.empty() ? "" : " ") + std::string(e.extensionName);
    }
    logLine("拡張: %s", list.c_str());
    if (!d3d11) { error = "このランタイムは D3D11 に対応していない"; return false; }

    const char* use[] = { XR_KHR_D3D11_ENABLE_EXTENSION_NAME };
    XrInstanceCreateInfo ci{ XR_TYPE_INSTANCE_CREATE_INFO };
    copyText(ci.applicationInfo.applicationName, "hmd_proto");
    copyText(ci.applicationInfo.engineName, "CUDA Master VideoViewer");
    ci.applicationInfo.apiVersion = XR_API_VERSION_1_0;
    ci.enabledExtensionCount = 1;
    ci.enabledExtensionNames = use;
    if (!ok(xr_.CreateInstance(&ci, &instance_), "xrCreateInstance", error)) return false;
    if (!xr_.loadInstance(instance_, error)) return false;
    XrInstanceProperties ip{ XR_TYPE_INSTANCE_PROPERTIES };
    if (XR_SUCCEEDED(xr_.GetInstanceProperties(instance_, &ip)))
        logLine("名前: %s %u.%u.%u", ip.runtimeName, unsigned(XR_VERSION_MAJOR(ip.runtimeVersion)), unsigned(XR_VERSION_MINOR(ip.runtimeVersion)), unsigned(XR_VERSION_PATCH(ip.runtimeVersion)));

    // HMD。つながるまで 3 分待つ
    XrSystemGetInfo gi{ XR_TYPE_SYSTEM_GET_INFO };
    gi.formFactor = XR_FORM_FACTOR_HEAD_MOUNTED_DISPLAY;
    XrResult r = xr_.GetSystem(instance_, &gi, &system_);
    for (int i = 0; r == XR_ERROR_FORM_FACTOR_UNAVAILABLE && i < 180; ++i) {
        if (i == 0) logLine("HMD を待っています（3 分まで）。PICO Connect でつなぎ、HMD の中に SteamVR の部屋が見える状態にしてください");
        Sleep(1000);
        r = xr_.GetSystem(instance_, &gi, &system_);
    }
    if (!ok(r, "HMD が見つからない", error)) return false;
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
bool XrApp::createDevice(std::string& error)
{
    XrGraphicsRequirementsD3D11KHR need{ XR_TYPE_GRAPHICS_REQUIREMENTS_D3D11_KHR };
    if (!ok(xr_.GetD3D11GraphicsRequirementsKHR(instance_, system_, &need), "xrGetD3D11GraphicsRequirementsKHR", error)) return false;
    Microsoft::WRL::ComPtr<IDXGIFactory1> factory;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) { error = "DXGI を使えない"; return false; }
    DXGI_ADAPTER_DESC1 desc{};
    for (UINT i = 0; factory->EnumAdapters1(i, adapter_.ReleaseAndGetAddressOf()) == S_OK; ++i) {
        adapter_->GetDesc1(&desc);
        if (desc.AdapterLuid.LowPart == need.adapterLuid.LowPart && desc.AdapterLuid.HighPart == need.adapterLuid.HighPart) break;
        adapter_.Reset();
    }
    if (!adapter_) { error = "HMD の GPU が見つからない"; return false; }
    logLine("GPU: %s", toUtf8(desc.Description).c_str());
    const D3D_FEATURE_LEVEL levels[] = { D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0 };
    const HRESULT hr = D3D11CreateDevice(adapter_.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr, D3D11_CREATE_DEVICE_BGRA_SUPPORT, levels, 2, D3D11_SDK_VERSION, &dev_, nullptr, &ctx_);
    if (FAILED(hr)) { error = "D3D11 のデバイスを作れない（" + std::to_string(hr) + "）"; return false; }
    Microsoft::WRL::ComPtr<ID3D10Multithread> mt;   // ランタイムが別のスレッドから使うことがある
    if (SUCCEEDED(dev_.As(&mt))) mt->SetMultithreadProtected(TRUE);
    return true;
}

bool XrApp::imagesOf(XrSwapchain chain, std::vector<XrSwapchainImageD3D11KHR>& images, std::string& error)
{
    uint32_t n = 0;
    if (!ok(xr_.EnumerateSwapchainImages(chain, 0, &n, nullptr), "xrEnumerateSwapchainImages", error)) return false;
    images.assign(n, { XR_TYPE_SWAPCHAIN_IMAGE_D3D11_KHR });
    return ok(xr_.EnumerateSwapchainImages(chain, n, &n, reinterpret_cast<XrSwapchainImageBaseHeader*>(images.data())), "xrEnumerateSwapchainImages", error);
}

bool XrApp::createPictures(float scale, bool force8, std::string& error)
{
    uint32_t n = 0;
    XrViewConfigurationView views[2] = { { XR_TYPE_VIEW_CONFIGURATION_VIEW }, { XR_TYPE_VIEW_CONFIGURATION_VIEW } };
    if (!ok(xr_.EnumerateViewConfigurationViews(instance_, system_, kStereo, 2, &n, views), "xrEnumerateViewConfigurationViews", error)) return false;
    // 8 の倍数にする（ランタイムが丸めると、コピーの大きさが合わなくなる）
    auto size = [&](uint32_t want, uint32_t most) { return int(std::min(uint32_t(std::lround(float(want) * scale)) + 7, most) / 8 * 8); };
    eyeW_ = size(std::max(views[0].recommendedImageRectWidth, views[1].recommendedImageRectWidth), std::min(views[0].maxImageRectWidth, 8192u));
    eyeH_ = size(std::max(views[0].recommendedImageRectHeight, views[1].recommendedImageRectHeight), std::min(views[0].maxImageRectHeight, 16384u));
    logLine("片目の絵: おすすめ %u×%u → %d×%d", views[0].recommendedImageRectWidth, views[0].recommendedImageRectHeight, eyeW_, eyeH_);

    if (!ok(xr_.EnumerateSwapchainFormats(session_, 0, &n, nullptr), "xrEnumerateSwapchainFormats", error)) return false;
    std::vector<int64_t> formats(n);
    if (!ok(xr_.EnumerateSwapchainFormats(session_, n, &n, formats.data()), "xrEnumerateSwapchainFormats", error)) return false;
    std::string list;
    for (int64_t f : formats) list += (list.empty() ? "" : " ") + (formatName(f) ? std::string(formatName(f)) : std::to_string(f));
    logLine("絵の形式: %s", list.c_str());
    auto has = [&](int64_t f) { return std::find(formats.begin(), formats.end(), f) != formats.end(); };
    format_ = !force8 && has(DXGI_FORMAT_R16G16B16A16_FLOAT) ? DXGI_FORMAT_R16G16B16A16_FLOAT : DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
    if (!has(format_)) { error = "使える絵の形式が無い"; return false; }

    XrSwapchainCreateInfo ci{ XR_TYPE_SWAPCHAIN_CREATE_INFO };
    ci.usageFlags = XR_SWAPCHAIN_USAGE_SAMPLED_BIT | XR_SWAPCHAIN_USAGE_COLOR_ATTACHMENT_BIT | XR_SWAPCHAIN_USAGE_TRANSFER_DST_BIT;
    ci.format = format_;
    ci.sampleCount = ci.faceCount = ci.arraySize = ci.mipCount = 1;
    ci.width = uint32_t(eyeW_ * 2);
    ci.height = uint32_t(eyeH_);
    if (!ok(xr_.CreateSwapchain(session_, &ci, &chain_), "xrCreateSwapchain", error) || !imagesOf(chain_, images_, error)) return false;
    D3D11_TEXTURE2D_DESC td{};
    images_[0].texture->GetDesc(&td);
    logLine("出す絵: %s、%u×%u × %zu 枚（テクスチャの形式 %d）", formatName(format_), td.Width, td.Height, images_.size(), int(td.Format));
    return true;
}

bool XrApp::createActions(std::string& error)
{
    XrActionSetCreateInfo si{ XR_TYPE_ACTION_SET_CREATE_INFO };
    copyText(si.actionSetName, "main");
    copyText(si.localizedActionSetName, "main");
    if (!ok(xr_.CreateActionSet(instance_, &si, &actions_), "xrCreateActionSet", error)) return false;
    auto make = [&](Button& b, const char* name, const char* label) {
        XrActionCreateInfo ai{ XR_TYPE_ACTION_CREATE_INFO };
        copyText(ai.actionName, name);
        copyText(ai.localizedActionName, label);
        ai.actionType = XR_ACTION_TYPE_BOOLEAN_INPUT;
        return ok(xr_.CreateAction(actions_, &ai, &b.action), "xrCreateAction", error);
    };
    if (!make(next_, "next", "Next") || !make(recenter_, "recenter", "Recenter")) return false;

    struct Bind { const Button* b; const char* path; };
    auto suggest = [&](const char* profile, std::initializer_list<Bind> list) {
        std::vector<XrActionSuggestedBinding> v;
        XrPath p = XR_NULL_PATH;
        for (const Bind& b : list)
            if (XR_SUCCEEDED(xr_.StringToPath(instance_, b.path, &p))) v.push_back({ b.b->action, p });
        XrInteractionProfileSuggestedBinding s{ XR_TYPE_INTERACTION_PROFILE_SUGGESTED_BINDING };
        if (XR_FAILED(xr_.StringToPath(instance_, profile, &s.interactionProfile))) return;
        s.countSuggestedBindings = uint32_t(v.size());
        s.suggestedBindings = v.data();
        const XrResult r = xr_.SuggestInteractionProfileBindings(instance_, &s);
        if (XR_FAILED(r)) logLine("コントローラーの割り当てができない（%s）: %s", profile, text(r).c_str());   // 無くてもキーボードで動かせる
    };
    suggest("/interaction_profiles/khr/simple_controller", { { &next_, "/user/hand/left/input/select/click" }, { &next_, "/user/hand/right/input/select/click" },
                                                             { &recenter_, "/user/hand/left/input/menu/click" }, { &recenter_, "/user/hand/right/input/menu/click" } });
    suggest("/interaction_profiles/oculus/touch_controller", { { &next_, "/user/hand/left/input/trigger/value" }, { &next_, "/user/hand/right/input/trigger/value" },
                                                               { &recenter_, "/user/hand/left/input/x/click" }, { &recenter_, "/user/hand/right/input/a/click" } });
    XrSessionActionSetsAttachInfo at{ XR_TYPE_SESSION_ACTION_SETS_ATTACH_INFO };
    at.countActionSets = 1;
    at.actionSets = &actions_;
    return ok(xr_.AttachSessionActionSets(session_, &at), "xrAttachSessionActionSets", error);
}

void XrApp::readButtons()
{
    next_.pressed = recenter_.pressed = false;
    if (state_ != XR_SESSION_STATE_FOCUSED) return;
    const XrActiveActionSet set = { actions_, XR_NULL_PATH };
    XrActionsSyncInfo si{ XR_TYPE_ACTIONS_SYNC_INFO };
    si.countActiveActionSets = 1;
    si.activeActionSets = &set;
    if (xr_.SyncActions(session_, &si) != XR_SUCCESS) return;
    for (Button* b : { &next_, &recenter_ }) {
        XrActionStateGetInfo gi{ XR_TYPE_ACTION_STATE_GET_INFO };
        gi.action = b->action;
        XrActionStateBoolean s{ XR_TYPE_ACTION_STATE_BOOLEAN };
        const bool down = XR_SUCCEEDED(xr_.GetActionStateBoolean(session_, &gi, &s)) && s.isActive && s.currentState;
        b->pressed = down && !b->down;
        b->down = down;
    }
}

void XrApp::close()
{
    if (screenChain_) xr_.DestroySwapchain(screenChain_);
    if (chain_) xr_.DestroySwapchain(chain_);
    if (space_) xr_.DestroySpace(space_);
    if (session_) xr_.DestroySession(session_);
    if (actions_) xr_.DestroyActionSet(actions_);
    if (instance_ && xr_.DestroyInstance) xr_.DestroyInstance(instance_);
    screenChain_ = chain_ = XR_NULL_HANDLE;
    space_ = XR_NULL_HANDLE;
    session_ = XR_NULL_HANDLE;
    actions_ = XR_NULL_HANDLE;
    instance_ = XR_NULL_HANDLE;
    images_.clear();
    running_ = false;
}

void XrApp::requestExit()
{
    if (!running_ || XR_FAILED(xr_.RequestExitSession(session_))) ended_ = true;
}

bool XrApp::poll()
{
    for (;;) {
        XrEventDataBuffer e{ XR_TYPE_EVENT_DATA_BUFFER };
        const XrResult r = xr_.PollEvent(instance_, &e);
        if (r == XR_EVENT_UNAVAILABLE) break;
        if (XR_FAILED(r)) { logLine("xrPollEvent: %s", text(r).c_str()); return false; }
        if (e.type == XR_TYPE_EVENT_DATA_INSTANCE_LOSS_PENDING) { logLine("ランタイムが終了した"); return false; }
        if (e.type != XR_TYPE_EVENT_DATA_SESSION_STATE_CHANGED) continue;
        state_ = reinterpret_cast<const XrEventDataSessionStateChanged&>(e).state;
        logLine("[状態] %s", stateName(state_));
        if (state_ == XR_SESSION_STATE_READY) {
            XrSessionBeginInfo bi{ XR_TYPE_SESSION_BEGIN_INFO };
            bi.primaryViewConfigurationType = kStereo;
            const XrResult b = xr_.BeginSession(session_, &bi);
            if (XR_FAILED(b)) { logLine("xrBeginSession: %s", text(b).c_str()); return false; }
            running_ = true;
        } else if (state_ == XR_SESSION_STATE_STOPPING) {
            running_ = false;
            xr_.EndSession(session_);
        } else if (state_ == XR_SESSION_STATE_EXITING || state_ == XR_SESSION_STATE_LOSS_PENDING) {
            running_ = false;
            return false;
        }
    }
    return !ended_;
}

bool XrApp::beginFrame(Frame& f, std::string& error)
{
    XrFrameWaitInfo wi{ XR_TYPE_FRAME_WAIT_INFO };
    XrFrameState fs{ XR_TYPE_FRAME_STATE };
    const double t0 = nowMs();
    if (!ok(xr_.WaitFrame(session_, &wi, &fs), "xrWaitFrame", error)) return false;
    f = Frame();
    const double t1 = nowMs();
    f.waitMs = t1 - t0;
    f.time = fs.predictedDisplayTime;
    f.period = fs.predictedDisplayPeriod;
    f.draw = fs.shouldRender;
    XrFrameBeginInfo bi{ XR_TYPE_FRAME_BEGIN_INFO };
    if (!ok(xr_.BeginFrame(session_, &bi), "xrBeginFrame", error)) return false;
    readButtons();

    XrViewLocateInfo li{ XR_TYPE_VIEW_LOCATE_INFO };
    li.viewConfigurationType = kStereo;
    li.displayTime = f.time;
    li.space = space_;
    XrViewState vs{ XR_TYPE_VIEW_STATE };
    XrView v[2] = { { XR_TYPE_VIEW }, { XR_TYPE_VIEW } };
    uint32_t n = 0;
    const XrResult r = xr_.LocateViews(session_, &li, &vs, 2, &n, v);
    f.tracked = XR_SUCCEEDED(r) && n == 2 && (vs.viewStateFlags & XR_VIEW_STATE_ORIENTATION_VALID_BIT);
    const bool position = vs.viewStateFlags & XR_VIEW_STATE_POSITION_VALID_BIT;
    for (int i = 0; i < 2; ++i) {
        f.eye[i].pose = f.tracked ? v[i].pose : kIdentity;
        if (!position) f.eye[i].pose.position = { 0, 0, 0 };
        f.eye[i].fov = v[i].fov;
    }
    f.draw = f.draw && f.tracked;
    times_ = Times();
    times_.locate = nowMs() - t1;
    return true;
}

template <typename F>
bool XrApp::withImage(XrSwapchain chain, const std::vector<XrSwapchainImageD3D11KHR>& images, F use, std::string& error)
{
    const double t0 = nowMs();
    uint32_t i = 0;
    XrSwapchainImageAcquireInfo ai{ XR_TYPE_SWAPCHAIN_IMAGE_ACQUIRE_INFO };
    if (!ok(xr_.AcquireSwapchainImage(chain, &ai, &i), "xrAcquireSwapchainImage", error)) return false;
    XrSwapchainImageWaitInfo wi{ XR_TYPE_SWAPCHAIN_IMAGE_WAIT_INFO };
    wi.timeout = XR_INFINITE_DURATION;
    if (!ok(xr_.WaitSwapchainImage(chain, &wi), "xrWaitSwapchainImage", error)) return false;
    const double t1 = nowMs();
    if (i < images.size()) use(images[i].texture);
    XrSwapchainImageReleaseInfo ri{ XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO };
    const bool good = ok(xr_.ReleaseSwapchainImage(chain, &ri), "xrReleaseSwapchainImage", error);
    times_.acquire = t1 - t0;
    times_.copy = nowMs() - t1;
    return good;
}

bool XrApp::setScreen(const Image& im, std::string& error)
{
    XrSwapchainCreateInfo ci{ XR_TYPE_SWAPCHAIN_CREATE_INFO };
    ci.usageFlags = XR_SWAPCHAIN_USAGE_SAMPLED_BIT | XR_SWAPCHAIN_USAGE_COLOR_ATTACHMENT_BIT | XR_SWAPCHAIN_USAGE_TRANSFER_DST_BIT;
    ci.format = DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
    ci.sampleCount = ci.faceCount = ci.arraySize = 1;
    ci.width = uint32_t(im.w);
    ci.height = uint32_t(im.h);
    ci.mipCount = 1;
    for (int s = std::min(im.w, im.h); s > 64; s /= 2) ++ci.mipCount;   // 縮小して映るので、縮めた絵も持たせる
    const XrResult made = xr_.CreateSwapchain(session_, &ci, &screenChain_);
    if (XR_FAILED(made)) {
        logLine("縮めた絵を持つスクリーンは作れない: %s", text(made).c_str());
        ci.mipCount = 1;
        if (!ok(xr_.CreateSwapchain(session_, &ci, &screenChain_), "スクリーンの絵", error)) return false;
    }
    std::vector<XrSwapchainImageD3D11KHR> images;
    if (!imagesOf(screenChain_, images, error)) return false;
    D3D11_TEXTURE2D_DESC td{};
    images[0].texture->GetDesc(&td);
    screenW_ = im.w;
    screenH_ = im.h;
    screenMips_ = int(std::min(td.MipLevels, ci.mipCount));
    return withImage(screenChain_, images, [&](ID3D11Texture2D* t) {
        Image m = im;
        for (int i = 0; i < screenMips_; ++i) {
            if (i > 0) m = halfSize(m);
            ctx_->UpdateSubresource(t, UINT(i), nullptr, m.px.data(), UINT(m.w * 4), 0);
        }
        ctx_->Flush();
    }, error);
}

Image XrApp::readBack(ID3D11Texture2D* picture)
{
    Image im;
    D3D11_TEXTURE2D_DESC td{};
    picture->GetDesc(&td);
    td.Usage = D3D11_USAGE_STAGING;
    td.BindFlags = td.MiscFlags = 0;
    td.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    Microsoft::WRL::ComPtr<ID3D11Texture2D> copy;
    if (FAILED(dev_->CreateTexture2D(&td, nullptr, &copy))) return im;
    ctx_->CopyResource(copy.Get(), picture);
    D3D11_MAPPED_SUBRESOURCE m{};
    if (FAILED(ctx_->Map(copy.Get(), 0, D3D11_MAP_READ, 0, &m))) return im;
    im.w = int(td.Width / 2);
    im.h = int(td.Height / 2);
    im.px.assign(size_t(im.w) * im.h * 4, 255);
    for (int y = 0; y < im.h; ++y) {
        const uint8_t* row = static_cast<const uint8_t*>(m.pData) + size_t(y) * 2 * m.RowPitch;
        for (int x = 0; x < im.w; ++x)
            for (int k = 0; k < 3; ++k) {
                uint8_t& to = im.px[(size_t(y) * im.w + x) * 4 + k];
                if (!linear()) { to = row[x * 8 + k]; continue; }
                const uint16_t h = reinterpret_cast<const uint16_t*>(row)[x * 8 + k];   // 16bit 浮動小数（0 以上）
                const int e = (h >> 10) & 31;
                const float v = h & 0x8000 ? 0.0f : e ? std::ldexp(1.0f + float(h & 1023) / 1024.0f, e - 15) : float(h) / 16777216.0f;
                to = eyeTo8(v <= 0.0031308f ? v * 12.92f : 1.055f * std::pow(v, 1.0f / 2.4f) - 0.055f, 0.5f);
            }
    }
    ctx_->Unmap(copy.Get(), 0);
    return im;
}

bool XrApp::endFrame(const Frame& f, ID3D11Texture2D* picture, const Screen& screen, std::string& error)
{
    XrCompositionLayerProjectionView pv[2] = {};
    XrCompositionLayerProjection proj{ XR_TYPE_COMPOSITION_LAYER_PROJECTION };
    XrCompositionLayerQuad quad{ XR_TYPE_COMPOSITION_LAYER_QUAD };
    const XrCompositionLayerBaseHeader* layers[2] = {};
    uint32_t count = 0;
    bool good = true;
    if (picture && f.draw) {
        good = withImage(chain_, images_, [&](ID3D11Texture2D* t) {
            const D3D11_BOX box = { 0, 0, 0, UINT(eyeW_ * 2), UINT(eyeH_), 1 };
            ctx_->CopySubresourceRegion(t, 0, 0, 0, 0, picture, 0, &box);
        }, error);
        for (int i = 0; i < 2; ++i) {
            pv[i].type = XR_TYPE_COMPOSITION_LAYER_PROJECTION_VIEW;
            pv[i].pose = f.eye[i].pose;
            pv[i].fov = f.eye[i].fov;
            pv[i].subImage.swapchain = chain_;
            pv[i].subImage.imageRect = { { i * eyeW_, 0 }, { eyeW_, eyeH_ } };
        }
        proj.space = space_;
        proj.viewCount = 2;
        proj.views = pv;
        if (good) layers[count++] = reinterpret_cast<const XrCompositionLayerBaseHeader*>(&proj);
        if (good && screen.on && screenChain_) {
            quad.space = space_;
            quad.eyeVisibility = XR_EYE_VISIBILITY_BOTH;
            quad.subImage.swapchain = screenChain_;
            quad.subImage.imageRect = { { 0, 0 }, { screenW_, screenH_ } };
            const float s = std::sin(screen.yaw), c = std::cos(screen.yaw);
            quad.pose.orientation = { 0, -std::sin(screen.yaw * 0.5f), 0, std::cos(screen.yaw * 0.5f) };
            quad.pose.position = { screen.center.x + s * screen.dist, screen.center.y, screen.center.z - c * screen.dist };
            quad.size = { screen.width, screen.width * float(screenH_) / float(screenW_) };
            layers[count++] = reinterpret_cast<const XrCompositionLayerBaseHeader*>(&quad);
        }
    }
    // 始めたコマは、失敗しても必ず終わらせる
    XrFrameEndInfo ei{ XR_TYPE_FRAME_END_INFO };
    ei.displayTime = f.time;
    ei.environmentBlendMode = XR_ENVIRONMENT_BLEND_MODE_OPAQUE;
    ei.layerCount = count;
    ei.layers = layers;
    std::string e2;
    const double t0 = nowMs();
    const XrResult ended = xr_.EndFrame(session_, &ei);
    times_.end = nowMs() - t0;
    if (!ok(ended, "xrEndFrame", e2)) { if (good) error = e2; return false; }
    return good;
}
