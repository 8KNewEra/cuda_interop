// ==============================================================
// OpenXR のセッション 1 つ分: HMD をつかむ → D3D11 の絵を用意する → コマを回す（docs/RENDER_CORE.md 10）
//   使い方: open → 毎コマ poll（false なら終わり）→ running なら beginFrame → 描く → submit → endFrame → 最後に close
//   すべて HmdOutput のスレッドから。D3D11 のデバイスは画面のものとは別（同じ GPU）
// ==============================================================
#ifndef HMDSESSION_H
#define HMDSESSION_H

#include "src/qmlui/hmd/xrruntime.h"
#include <dxgi1_2.h>
#include <wrl/client.h>
#include <atomic>
#include <string>
#include <vector>

class HmdSession
{
public:
    ~HmdSession() { close(); }

    // HMD がつながるまで待つ（stop が立つか 3 分まで）。失敗したら false と理由（画面に出す文）
    bool open(const std::atomic<bool>& stop, std::string& error);
    void close();

    // 出来事を受け取る。false = 終わり（HMD が切れた・ランタイムが終了した・requestExit の後）
    bool poll();
    bool running() const { return running_; }
    bool lost() const    { return state_ == XR_SESSION_STATE_LOSS_PENDING || lost_; }   // 接続が切れて終わった
    bool visible() const { return state_ == XR_SESSION_STATE_VISIBLE || state_ == XR_SESSION_STATE_FOCUSED; }
    void requestExit();

    struct SteamVr   // 動いている SteamVR のプロセス（0 = 動いていない）
    {
        DWORD server = 0, compositor = 0;
        bool operator==(const SteamVr& o) const { return server == o.server && compositor == o.compositor; }
    };

    struct Eye { XrPosef pose{}; XrFovf fov{}; };
    struct Frame
    {
        XrTime     time = 0;       // このコマが目に入る予定の時刻
        XrDuration period = 0;     // HMD の 1 コマの長さ（ns）
        bool       draw = false;   // 描く必要がある（かぶっていない間などは false）
        Eye        eye[2];
        XrVector3f head() const    // 両目のまん中
        {
            const XrVector3f &l = eye[0].pose.position, &r = eye[1].pose.position;
            return { 0.5f * (l.x + r.x), 0.5f * (l.y + r.y), 0.5f * (l.z + r.z) };
        }
    };
    // 次のコマの番まで待ち、頭の位置とボタンを読む。false = 失敗
    bool beginFrame(Frame& f, std::string& error);
    // 描いた絵（両目を横に並べた eyeW × 2 × eyeH）をランタイムの絵へ写す
    bool submit(const Frame& f, ID3D11Texture2D* picture, std::string& error);
    // 何も映さない間の、真っ黒の絵。レイヤーを 1 枚も渡さないコマがあると、次に渡したとき SteamVR が約 0.4 GB の GPU のメモリを取り、
    //   SteamVR を終えるまで放さない（ファイルを替えるたび、HMD を外すたびに増えた）。そこで、外している間もいつも同じレイヤーを渡し続ける
    bool submitBlack(const Frame& f, std::string& error);
    bool hasPicture() const { return hasPicture_; }
    // 操作パネルの板と、コントローラーから伸びるレーザー（映像の手前に、ランタイムが重ねる）
    struct Overlay
    {
        bool  show = false;           // 板を出す（先に submitPanel）
        XrPosef pose = { { 0, 0, 0, 1 }, { 0, 0, 0 } };
        float w = 0, h = 0;           // 板の大きさ（m）
        int   pixels = 0;             // 渡してある絵の高さ（画素）
        bool  ray = false, dot = false;   // レーザーと、当たっている所の点（板が出ているときだけ）
        XrVector3f from{}, to{};
    };
    // 板の絵（HmdPanel::kW × height の RGBA8。sRGB、アルファは掛けていない）
    bool submitPanel(const void* rgba, int bytesPerLine, int height, std::string& error);
    // コマを終える。show なら最後に submit した絵を、描いたときの向きのまま出す（向きのずれはランタイムが直す）
    bool endFrame(const Frame& f, bool show, const Overlay& o, std::string& error);

    // コントローラー（beginFrame の時点）
    struct Hand { bool tracked = false, down = false, pressed = false; XrPosef aim{}; };   // 指す向き（前は -z）とトリガー
    const Hand& hand(int i) const { return hand_[i]; }            // 0 = 左、1 = 右
    bool  playPressed() const     { return play_.pressed; }       // A / X
    bool  recenterPressed() const { return recenter_.pressed; }   // B / Y
    float stickX() const { return stickX_.value; }
    float stickY() const { return stickY_.value; }

    ID3D11Device*        device() const  { return dev_.Get(); }
    ID3D11DeviceContext* context() const { return ctx_.Get(); }
    IDXGIAdapter*        adapter() const { return adapter_.Get(); }
    int  eyeW() const { return eyeW_; }
    int  eyeH() const { return eyeH_; }

private:
    struct Button { XrAction action = XR_NULL_HANDLE; bool down = false, pressed = false; };
    struct Axis   { XrAction action = XR_NULL_HANDLE; float value = 0; };
    struct Aim    { XrAction action = XR_NULL_HANDLE; XrSpace space = XR_NULL_HANDLE; };
    struct Chain  { XrSwapchain chain = XR_NULL_HANDLE; std::vector<XrSwapchainImageD3D11KHR> images; int w = 0, h = 0; };
    bool ok(XrResult r, const char* what, std::string& error);
    std::string text(XrResult r) const;
    bool connect(const std::atomic<bool>& stop, std::string& error);          // createInstance と createDevice
    bool makeInstance(std::string& error);
    void dropInstance();
    bool createInstance(const std::atomic<bool>& stop, std::string& error);
    bool createDevice(const std::atomic<bool>& stop, std::string& error);
    bool createSpace(std::string& error);
    bool createPictures(std::string& error);
    bool createActions(std::string& error);
    bool createChain(Chain& c, int64_t format, int w, int h, std::string& error);
    // ランタイムの絵を 1 枚借り、write(テクスチャ) で書いて返す
    template <class Write> bool writeChain(Chain& c, std::string& error, Write write);
    void readButtons();
    void readHands(XrTime time);

    XrRuntime  xr_;
    XrInstance instance_ = XR_NULL_HANDLE;
    XrSystemId system_ = XR_NULL_SYSTEM_ID;
    bool    steam_ = false;     // ランタイムは SteamVR
    SteamVr steamVr_;           // instance_ を作ったときの（待っている間は、最後に見た）SteamVR
    XrSession  session_ = XR_NULL_HANDLE;
    XrSpace    space_ = XR_NULL_HANDLE;   // 頭の位置の基準（部屋に固定）
    XrSessionState state_ = XR_SESSION_STATE_UNKNOWN;
    bool running_ = false, ended_ = false, lost_ = false;
    Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter_;
    Microsoft::WRL::ComPtr<ID3D11Device> dev_;
    Microsoft::WRL::ComPtr<ID3D11DeviceContext> ctx_;

    int eyeW_ = 0, eyeH_ = 0;
    Chain picture_, panel_, pointer_;   // 両目の絵、操作パネル、レーザーと点（上半分が点、下半分がレーザー）
    Eye  shown_[2];             // 最後に submit した絵を描いたときの目
    bool hasPicture_ = false;

    XrActionSet actions_ = XR_NULL_HANDLE;
    Button play_, recenter_, trigger_[2];
    Aim    aim_[2];
    Hand   hand_[2];
    Axis   stickX_, stickY_;
};

#endif // HMDSESSION_H
