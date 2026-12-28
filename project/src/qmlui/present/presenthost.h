#ifndef PRESENTHOST_H
#define PRESENTHOST_H

// ==============================================================
// PresentHost（Qt Quick 版 UI の表示の窓。Windows のみ）
//   見える窓を持ち、Qt Quick の UI（映像を含む）を 1 枚ずつ D3D11 で描いて自前のスワップチェーンで出す。いつ描くかを決める。
//   部品: DxgiSwapChain（D3D11・待ち行列 1 枚・待機ハンドル）、D3D11FrameSync（描画と engine の CUDA の順番。共有フェンス）、
//   QuickInputForwarder（入力）、QQuickRenderControl（見えない窓を swapchain と同じ D3D11 のデバイスで描く）、
//   PresentTimeline（表示の統計）、PresentTrace（診断）。
//   1 枚の流れ（GUI スレッド）: 合図 → polish → beginFrame → sync → render → endFrame → Present。GUI スレッドは待たない。
//   理由・経緯は docs/RENDER_CORE.md 1.1
// ==============================================================

#include "src/qmlui/present/dxgiswapchain.h"
#include "src/qmlui/present/d3d11framesync.h"
#include "src/qmlui/present/presenttimeline.h"
#include "src/qmlui/present/hdrdisplay.h"
#include "src/qmlui/diag/presenttrace.h"

#include <QWindow>
#include <QPointer>
#include <QSize>
#include <functional>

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

    // スワップチェーン・engine との順番のフェンス・見えない QQuickWindow を作る（QML を読む前に 1 回。engine の初期化の後）。
    //   失敗したら false
    bool initialize(QString* error);
    // 終わる前に（QML のルートを消す前に）呼ぶ
    void shutdown();

    QQuickWindow* quickWindow() const { return qw_; }
    // QML のルート（MainView）を載せる。大きさは窓に合わせる
    void setRootItem(QQuickItem* item);
    int displayBits() const { return swapChain_.bits(); }
    // swapchain の D3D11 のデバイス（DisplayProbe が画面合成を調べるのに使い回す）
    ID3D11Device* d3dDevice() const { return swapChain_.device(); }

    // ---- HDR で出す（docs/RENDER_CORE.md 1.5・1.10）----
    // HDR 素材の表示モード（HdrDisplayMode）。HDR で出すのは、SDR 以外のモードで Windows の HDR がオンのときだけ
    void setHdrMode(int mode);
    // 「モニターに合わせる」の最大（nit）。0 = Windows の値
    void setHdrMaxNit(int nit);
    // SDR 素材の HDR 化の強さ（%。0 = しない。docs/RENDER_CORE.md 1.10）。効くのは Windows の HDR がオンのときだけ
    void setSdrExpand(int percent);
    const HdrDisplay::State& hdrState() const { return hdrDisplay_.state(); }

    // engine の拍（kickPresent の UpdateRequest。見えない QQuickWindow が受けて呼ぶ）: 描けるならその場で 1 枚
    void kick();
    // 閉じる操作（閉じるボタン・Alt+F4・タスクバー）を受けてよいか。false なら閉じない（書き出し中の確認。qmlapp.cpp）
    void setCloseGuard(std::function<bool()> guard) { closeGuard_ = std::move(guard); }

signals:
    void hdrStateChanged();   // 窓があるモニターの HDR の状態が変わった（hdrState）

protected:
    bool event(QEvent* e) override;
    void exposeEvent(QExposeEvent* e) override;
    void resizeEvent(QResizeEvent* e) override;
    QObject* focusObject() const override;

private:
    std::function<bool()> closeGuard_;

    // ---- 作る ----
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
    void attachCanvas();            // 今の canvas を Qt Quick の描く先にする
    void pollHdrDisplay(bool force);   // モニターの HDR の状態を見る
    void updateHdrOut();            // 表示モードとモニターの状態から出し方を決めて engine に渡す
    bool matchHdrCanvas();          // 今描いた表のコマ（HDR 用 / SDR 用）に canvas を合わせる。変えたら描き直す
    void resizeScene();             // 見えない QQuickWindow・その中身（contentItem）・QML のルートを sceneSize に合わせる
    QSize pixelSize() const;
    QSizeF sceneSize() const;      // Qt Quick の場面の大きさ（論理）。普段は size()、実寸と 2px 以上ずれていれば実寸から
    void logSizes(const char* where) const;   // 診断: Win32 の実寸と Qt の大きさを並べて出す（全画面から戻ったときの下の白い帯）

    void logStats();
    void noteSlotToPresent(qint64 presentNs);   // 描けるようになってから Present までの時間（診断。logStats が出す）
    void noteWant();                            // 描くものができた（wantAtNs_）

    DxgiSwapChain        swapChain_;
    D3D11FrameSync       frameSync_;   // 描画と engine の CUDA の順番（描画の後に合図・engine が書き終えた合図を描画が待つ）
    PresentTimeline      timeline_;
    PresentTrace         trace_;
    QQuickRenderControl* rc_ = nullptr;
    QQuickWindow*        qw_ = nullptr;
    QPointer<QQuickItem> root_;
    QWinEventNotifier*   slotNotifier_ = nullptr;
    QTimer*              watchdog_ = nullptr;
    HdrDisplay           hdrDisplay_;
    QTimer*              hdrPoll_ = nullptr;
    int                  hdrMaxNit_ = 0;    // setHdrMaxNit
    int                  sdrExpand_ = 0;    // setSdrExpand
    int                  hdrMode_ = 0;      // HdrDisplayMode（setHdrMode）
    bool                 hdrFailed_ = false;   // スワップチェーンを HDR にできなかった（モニターの状態が変わるまで SDR で出す）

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
    mutable int lastSizeLogKey_ = -1;   // 診断: logSizes が最後に出したときの visibility と一致/食い違い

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
