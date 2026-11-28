#ifndef PRESENTHOST_H
#define PRESENTHOST_H

// ==============================================================
// PresentHost（Qt Quick 版 UI の表示の窓。Windows のみ。既定の経路）
//
//   責任: 見える窓を持ち、Qt Quick の UI（映像を含む）を 1 枚ずつ描いて自前のスワップチェーンで出す「いつ描くか」を決めること。
//   部品（それぞれの責任はヘッダーの冒頭）:
//     ・DxgiSwapChain      … D3D11 とスワップチェーン（待ち行列 1 枚・待機ハンドル）、描く先の canvas、Present
//     ・GlDxInterop        … canvas を GL のテクスチャとして使う（WGL_NV_DX_interop2）
//     ・DrawOrderFence     … 描画の後に合図を積み、次のコマの CUDA の仕事にそれを GPU で待たせる（描画と処理の順番）
//     ・QuickInputForwarder… 見える窓の入力を見えない QQuickWindow へ渡す
//     ・QQuickRenderControl… 見えない QQuickWindow を GL で canvas へ描く
//     ・PresentTimeline    … どの present がどの vblank に出たか（表示の統計）。映像のコマが予定の vblank に出たかを engine が判定する
//     ・PresentTrace       … 診断（CUDA_VIEWER_PRESENT_TRACE）。Present ごとに、遅れたならどこで vblank を越えたか
//
//   なぜ: NVIDIA の OpenGL のウィンドウ表示（10bit）は、ドライバ内部の DXGI の待ち行列（3〜4 枚・アプリから制御できない）を
//   通って出ていて、重い処理で表示の間隔が乱れ、UI の上に映像が出るちらつきもあった（docs/IMG_PROCESS_CORE.md 3.1）
//
//   1 枚の流れ（GUI スレッド。描画スレッドは無い）:
//     待機ハンドルの合図（前の絵が画面に入った）→ polish → lock → beginFrame → sync → render → endFrame → unlock → Present
//   描くのは描くものがあるときだけ（UI の変更・engine の拍）。合図がまだなら合図が来てから描く。
//   GUI スレッドは待たない（合図は QWinEventNotifier で受ける）
//
//   初期化に失敗したら、呼ぶ側（qmlapp.cpp）が理由を出して終わる（以前あった Qt の窓の経路は削除した）
// ==============================================================

#include "src/qmlui/dxgiswapchain.h"
#include "src/qmlui/gldxinterop.h"
#include "src/qmlui/draworderfence.h"
#include "src/qmlui/presenttimeline.h"
#include "src/qmlui/presenttrace.h"

#include <QWindow>
#include <QPointer>
#include <QSize>

class QOpenGLContext;
class QOffscreenSurface;
class QQuickRenderControl;
class QQuickWindow;
class QQuickItem;
class QWinEventNotifier;
class QTimer;

class PresentHost : public QWindow
{
    Q_OBJECT
public:
    explicit PresentHost(QWindow* parent = nullptr);
    ~PresentHost() override;

    // GL・スワップチェーン・GL との受け渡し・見えない QQuickWindow を作る（QML を読む前に 1 回）。失敗したら false
    bool initialize(QString* error);
    // 終わる前に（QML のルートを消す前に）呼ぶ
    void shutdown();

    QQuickWindow* quickWindow() const { return qw_; }
    // QML のルート（MainView）を載せる。大きさは窓に合わせる
    void setRootItem(QQuickItem* item);
    int displayBits() const { return swapChain_.bits(); }

    // engine の拍（kickPresent の UpdateRequest。見えない QQuickWindow が受けて呼ぶ）: 描けるならその場で 1 枚
    void kick();

protected:
    bool event(QEvent* e) override;
    void exposeEvent(QExposeEvent* e) override;
    void resizeEvent(QResizeEvent* e) override;
    QObject* focusObject() const override;

private:
    // ---- 作る ----
    bool createGl(QString* error);
    bool createQuick(QString* error);
    void startSlotNotifier();

    // ---- いつ描くか ----
    void requestFrame();            // UI の変更: 次に描ける時に 1 枚
    void scheduleRender();          // 同じ回のイベント処理の中では 1 回にまとめる
    bool wantsRender() const;       // 自分から描いてよいものがあるか（engine の拍の最中は UI の変更だけでは描かない）
    void onSlot();                  // 待機ハンドルの合図: 前の絵が画面に入った
    void onWatchdog();              // 合図が来ない: 固まらないように空いたことにする
    void notifyEngineShown();       // engine へ「前の Present が画面に入った」（待機ハンドルの合図）と、その present の番号
    void sampleDisplayStats();      // 表示の統計を timeline_ に控える（合図のたびと Present の前）

    // ---- 1 枚描いて出す ----
    void renderFrame();
    bool drawScene();               // Qt Quick を canvas へ描く
    bool syncTargetSize();          // 窓の大きさ・DPI に canvas と描く先を合わせる
    void resizeScene();             // 見えない QQuickWindow・その中身（contentItem）・QML のルートを窓の大きさ（論理）に合わせる
    QSize pixelSize() const;

    void logStats();
    void noteSlotToPresent(qint64 presentNs);   // 描けるようになってから Present までの時間（診断。logStats が出す）
    void noteWant();                            // 描くものができた（wantAtNs_）

    DxgiSwapChain        swapChain_;
    GlDxInterop          interop_;
    DrawOrderFence       drawOrder_;   // 描画と次のコマの処理の順番を GPU で決める（描画の後に合図。VideoEngine::upload が待つ）
    PresentTimeline      timeline_;
    PresentTrace         trace_;
    QOpenGLContext*      ctx_ = nullptr;
    QOffscreenSurface*   surface_ = nullptr;
    QQuickRenderControl* rc_ = nullptr;
    QQuickWindow*        qw_ = nullptr;
    QPointer<QQuickItem> root_;
    QWinEventNotifier*   slotNotifier_ = nullptr;
    QTimer*              watchdog_ = nullptr;

    bool ready_ = false;
    bool slotAvailable_ = false;        // 待ち行列に空きがある（最初の合図で true）
    bool presentOutstanding_ = false;   // Present したが、まだ画面に入った合図が来ていない
    unsigned outstandingPresentId_ = 0; // その Present の番号（DXGI の present の数え方）
    bool dirty_ = true;                 // 前に描いた後に UI が変わった
    bool kickPending_ = false;          // engine の拍が描くように頼んだが、まだ描けていない（待ち行列が空くのを待つ）
    // 診断（PresentTrace）: 描くように頼んだ拍の時刻（VblankClock）・GUI がその拍を受けた時刻・頼まれたときに描けず空きを待ったか
    qint64 kickTickVbNs_ = 0, kickTickRecvNs_ = 0, kickTickPostNs_ = 0;
    GuiActivity::Blame kickGui_;        // 拍が送られてから GUI に届くまで GUI スレッドを塞いでいた処理
    bool   kickWaitedSlot_ = false;
    quint64 lastFrontSerial_ = 0;       // 前に描いたときの表のコマ（新しいコマを運んだ present か）
    bool renderPosted_ = false;
    bool sizeDirty_ = true;
    bool inRender_ = false;
    QSize targetSize_;                  // 描く先（canvas）の大きさ（物理画素）

    // 計測（5 秒ごとのログ）
    qint64 statsAtNs_ = 0;
    int    presents_ = 0;
    double renderMsMax_ = 0;
    int    watchdogHits_ = 0;
    // 表示側の遅れの診断: 描けるようになってから（合図の後に描くものができた時刻か、合図の時刻の遅い方）Present までの時間。
    //   1 周期を超えると次の vblank に間に合わない。拍の最中は描かない vblank があるので、合図からだけでは測れない
    qint64 slotAtNs_ = 0;
    qint64 wantAtNs_ = 0;               // 前の Present の後に、描くものができた最初の時刻（engine の拍・UI の変更）
    double slotToPresentMaxMs_ = 0;
    int    slotToPresentOver_ = 0;      // 1 周期を超えた回数
};

#endif // PRESENTHOST_H
