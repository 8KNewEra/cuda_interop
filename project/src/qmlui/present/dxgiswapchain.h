#ifndef DXGISWAPCHAIN_H
#define DXGISWAPCHAIN_H

// ==============================================================
// DxgiSwapChain（Windows のみ）
//
//   責任: 自前の DXGI フリップ型スワップチェーンで 1 枚ずつ画面に出すこと。
//     ・D3D11 デバイス（指定の GPU。分からなければ窓のモニターの GPU）
//     ・スワップチェーン（FLIP_DISCARD・バッファ 2 枚・待ち行列 1 枚・待機ハンドル付き。10bit = R10G10B10A2 / 8bit = R8G8B8A8、SDR）
//     ・canvas: 描く先のテクスチャ（バックバッファと同じ大きさ・形式）。present() でバックバッファへコピーして Present する
//     ・表示の統計（どの present がどの vblank に出たか）
//     ・計測（setCopyTiming で入れたときだけ）: canvas → バックバッファのコピーの GPU の時間（D3D11 の timestamp）
//   Qt Quick は同じデバイスと immediate context で canvas に描く（PresentHost）
//
//   待機ハンドル（waitableHandle）: 前に Present した絵が画面に入り、次を積んでよくなると合図が来る（待ち行列 1 枚）。
//     合図 1 回につき Present 1 回。待つのは呼ぶ側（PresentHost は QWinEventNotifier で受ける）
// ==============================================================

#include <QSize>
#include <QString>
#include <QtGlobal>

struct ID3D11Device;
struct ID3D11DeviceContext;
struct ID3D11Texture2D;

class DxgiSwapChain
{
public:
    struct Stats {
        bool     valid = false;        // 取れない（画面合成を通っている等）なら false
        unsigned lastPresent = 0;      // 最後に Present した番号
        unsigned shownPresent = 0;     // 画面に出ている present の番号
        unsigned shownVblank = 0;      // その present が出た vblank の番号
        qint64   shownQpcNs = 0;       // その vblank の時刻（mono_now_ns と同じ時計。0 = なし）
    };

    DxgiSwapChain();
    ~DxgiSwapChain();
    DxgiSwapChain(const DxgiSwapChain&) = delete;
    DxgiSwapChain& operator=(const DxgiSwapChain&) = delete;

    // hwnd: 出す窓。adapterLuid: この GPU で作る（0 なら窓のモニターの GPU）。px: 物理画素の大きさ
    bool create(void* hwnd, quint64 adapterLuid, bool tenBit, bool vsync, const QSize& px, QString* error);

    // 大きさを変える（バックバッファと canvas を作り直す）。canvas を描く先にしているなら、呼ぶ側が差し替える
    bool resize(const QSize& px);
    // canvas をバックバッファへコピーして Present
    bool present();

    // 計測: コピーの GPU の時間を測るか（RENDER_DEBUG のときだけ入れる。クエリを作れなければ測らない）
    void setCopyTiming(bool on);
    // その present のコピーの GPU の時間（ms）。まだ GPU が終えていない・測っていない・古すぎるなら false
    bool copyGpuMs(unsigned presentId, double& ms) const;

    void*            waitableHandle() const;
    ID3D11Device*    device() const;
    ID3D11DeviceContext* context() const;   // immediate context（Qt Quick・D3D11FrameSync と共用）
    ID3D11Texture2D* canvas() const;
    QSize            size() const;
    int              bits() const;           // 10 / 8
    bool             tearing() const;        // vsync オフでティアリングを許しているか
    QString          adapterName() const;
    QString          adapterChoice() const;  // GPU をどう選んだか（ログ用）
    Stats            stats() const;
    unsigned         lastPresentCount() const;   // 最後に Present した番号（stats の lastPresent と同じ。統計は読まない）

private:
    bool createCanvas();
    struct D;
    D* d_;
};

#endif // DXGISWAPCHAIN_H
