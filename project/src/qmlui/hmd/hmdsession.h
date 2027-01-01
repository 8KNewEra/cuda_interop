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
    bool spaceMoved(XrTime now);   // 位置の基準が替わった（HMD のメニューで正面を合わせたなど）。1 回だけ true
    void requestExit();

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
    // 何も映さない間の、真っ黒の絵。外している間も、映すものが無くても、いつも同じレイヤーを渡し続ける:
    //   1 枚も渡さないコマを挟むと、SteamVR が絵の分の GPU のメモリを取り直し、前の分を放さない（RENDER_CORE.md 10.5）
    bool submitBlack(const Frame& f, std::string& error);
    // 渡してある絵（真っ黒）を、今の頭の向きと位置で描いたことにする。毎コマ呼ぶ。
    //   ランタイムは板とレーザーも絵の向きと位置を基準に重ねるので、古いままだと手や頭とずれて見える（SteamVR ＋ PICO 4 Ultra。2027-01-02）
    void movePicture(const Frame& f);
    bool hasPicture() const { return hasPicture_; }
    // 操作パネルの板と、コントローラーから伸びるレーザー（映像の手前に、ランタイムが重ねる）
    struct Overlay
    {
        bool  show = false;           // 板を出す（先に submitPanel）
        XrPosef pose = { { 0, 0, 0, 1 }, { 0, 0, 0 } };
        float w = 0, h = 0;           // 板の大きさ（m）
        bool  ray = false, dot = false;   // レーザーと、当たっている所の点（板が出ているときだけ）
        XrVector3f from{}, to{};
    };
    // 板の絵（HmdPanel::kW × kTallest の RGBA8。sRGB、アルファは掛けていない）
    bool submitPanel(const void* rgba, int bytesPerLine, std::string& error);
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
    SteamVr steamVr_;           // instance_ を作ったときの SteamVR
    XrSession  session_ = XR_NULL_HANDLE;
    XrSpace    space_ = XR_NULL_HANDLE;   // 頭の位置の基準（部屋に固定）
    XrSessionState state_ = XR_SESSION_STATE_UNKNOWN;
    XrReferenceSpaceType spaceType_ = XR_REFERENCE_SPACE_TYPE_STAGE;
    XrTime spaceMoveAt_ = 0;   // 位置の基準が替わる時刻（0 = 無い）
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
