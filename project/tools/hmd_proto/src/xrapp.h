// OpenXR のセッション 1 つ分: HMD をつかむ → D3D11 の絵を用意する → コマを回す
//   使い方: open → 毎コマ poll（false なら終わり）→ running なら beginFrame → 描く → endFrame → 最後に close
#ifndef XRAPP_H
#define XRAPP_H

#include "xrruntime.h"
#include <dxgi1_2.h>
#include <wrl/client.h>
#include <vector>
#include "image.h"

struct XrEye
{
    XrPosef pose{};
    XrFovf  fov{};
};

class XrApp
{
public:
    ~XrApp() { close(); }

    // scale: 描く大きさ（ランタイムのおすすめに対する倍率）、force8: 8bit の絵にする
    bool open(float scale, bool force8, std::string& error);
    void close();

    // 出来事を受け取る。false = 終わり（HMD が切れた・ランタイムが終了した）
    bool poll();
    bool running() const { return running_; }
    bool visible() const { return state_ == XR_SESSION_STATE_VISIBLE || state_ == XR_SESSION_STATE_FOCUSED; }
    void requestExit();

    struct Frame
    {
        XrTime     time = 0;       // このコマが目に入る予定の時刻
        XrDuration period = 0;     // HMD の 1 コマの長さ（ns）
        bool       draw = false;   // 描く必要がある（かぶっていない間などは false）
        bool       tracked = false;
        XrEye      eye[2];
        double     waitMs = 0;     // xrWaitFrame で待った時間
    };
    // 次のコマの番まで待ち、頭の位置を聞く。false = 失敗
    bool beginFrame(Frame& f, std::string& error);
    // picture（両目を横に並べた eyeW × 2 × eyeH）を HMD に出す。nullptr なら何も出さない
    // screen: 平らなスクリーンをランタイムに描いてもらう（setScreen の絵）。dist・width は m、yaw は正面の向き
    struct Screen { bool on = false; float dist = 2, width = 2, yaw = 0; XrVector3f center{}; };
    bool endFrame(const Frame& f, ID3D11Texture2D* picture, const Screen& screen, std::string& error);
    // ランタイムに描いてもらうスクリーンの絵を渡す（最初に 1 回）
    bool setScreen(const Image& im, std::string& error);

    // ランタイムへ渡す絵（両目を横に並べたもの）を読み戻す。縦横半分の 8bit
    Image readBack(ID3D11Texture2D* picture);

    // 直前のコマの内訳（ms）
    struct Times { double locate = 0, acquire = 0, copy = 0, end = 0; };
    const Times& times() const { return times_; }

    // コントローラーのボタンが今押されたか（beginFrame の後に見る）
    bool nextPressed() const { return next_.pressed; }
    bool recenterPressed() const { return recenter_.pressed; }

    ID3D11Device* device() const { return dev_.Get(); }
    IDXGIAdapter* adapter() const { return adapter_.Get(); }
    int  eyeW() const { return eyeW_; }
    int  eyeH() const { return eyeH_; }
    bool linear() const { return format_ == DXGI_FORMAT_R16G16B16A16_FLOAT; }
    int  screenMips() const { return screenMips_; }

private:
    struct Button { XrAction action = XR_NULL_HANDLE; bool down = false, pressed = false; };
    bool ok(XrResult r, const char* what, std::string& error);
    std::string text(XrResult r) const;
    bool createInstance(std::string& error);
    bool createDevice(std::string& error);
    bool createPictures(float scale, bool force8, std::string& error);
    bool createActions(std::string& error);
    void readButtons();
    // スワップチェーンの絵を 1 枚借りて use(絵) を呼び、返す
    template <typename F> bool withImage(XrSwapchain chain, const std::vector<XrSwapchainImageD3D11KHR>& images, F use, std::string& error);
    bool imagesOf(XrSwapchain chain, std::vector<XrSwapchainImageD3D11KHR>& images, std::string& error);

    XrRuntime  xr_;
    XrInstance instance_ = XR_NULL_HANDLE;
    XrSystemId system_ = XR_NULL_SYSTEM_ID;
    XrSession  session_ = XR_NULL_HANDLE;
    XrSpace    space_ = XR_NULL_HANDLE;   // 頭の位置の基準（部屋に固定）
    XrSessionState state_ = XR_SESSION_STATE_UNKNOWN;
    bool running_ = false, ended_ = false;
    Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter_;
    Microsoft::WRL::ComPtr<ID3D11Device> dev_;
    Microsoft::WRL::ComPtr<ID3D11DeviceContext> ctx_;

    DXGI_FORMAT format_ = DXGI_FORMAT_UNKNOWN;
    int eyeW_ = 0, eyeH_ = 0;
    XrSwapchain chain_ = XR_NULL_HANDLE, screenChain_ = XR_NULL_HANDLE;
    std::vector<XrSwapchainImageD3D11KHR> images_;
    int screenW_ = 0, screenH_ = 0, screenMips_ = 0;

    Times times_;
    XrActionSet actions_ = XR_NULL_HANDLE;
    Button next_, recenter_;
};

#endif // XRAPP_H
