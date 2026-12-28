#include "src/qmlui/present/presenthost.h"
#include "src/qmlui/present/quickinputforwarder.h"
#include "src/qmlui/engine/videoengine.h"
#include "src/main/__global__.h"
#include "src/main/renderdebug.h"

#include <QQuickRenderControl>
#include <QQuickRenderTarget>
#include <QQuickGraphicsDevice>
#include <QQuickWindow>
#include <QQuickItem>
#include <QWinEventNotifier>
#include <QTimer>
#include <QScreen>
#include <QDebug>
#include <algorithm>
#include <cstdlib>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

namespace {
constexpr int      kWatchdogMs  = 250;
constexpr int      kHdrPollMs   = 1000;      // モニターの HDR の状態を見る間隔（変わっていなければ軽い）

// 見えない QQuickWindow の「本当の窓」を PresentHost にする。
//   Qt Quick はこれを見て、フォーカス（Shortcut の対象・activeFocus）、カーソル、DPI、mapToGlobal（メニューの位置）を決める
class HostRenderControl : public QQuickRenderControl
{
public:
    explicit HostRenderControl(QWindow* w) : win_(w) {}
    QWindow* renderWindow(QPoint* offset) override
    {
        if (offset) *offset = QPoint(0, 0);
        return win_;
    }
private:
    QWindow* win_;
};

// engine の拍（kickPresent）は見えない QQuickWindow へ UpdateRequest を送ってくる（engine の eventFilter が先に見る）。
//   ここで受けて PresentHost に渡す
class HostQuickWindow : public QQuickWindow
{
public:
    HostQuickWindow(QQuickRenderControl* rc, PresentHost* host) : QQuickWindow(rc), host_(host) {}
protected:
    bool event(QEvent* e) override
    {
        if (e->type() == QEvent::UpdateRequest) { host_->kick(); return true; }
        return QQuickWindow::event(e);
    }
private:
    PresentHost* host_;
};
// 画面の実画素の大きさ
QSize screenPx(const QScreen* s)
{
    return s ? (QSizeF(s->geometry().size()) * s->devicePixelRatio()).toSize() : QSize();
}
} // namespace

// ==============================================================
// 作る・壊す
// ==============================================================

PresentHost::PresentHost(QWindow* parent)
    : QWindow(parent)
{
    // 素の窓（DXGI のフリップ型スワップチェーンを載せる）
    setSurfaceType(QSurface::Direct3DSurface);
}

PresentHost::~PresentHost()
{
    shutdown();
    delete slotNotifier_;   // 待機ハンドル（swapChain_ が持つ）を閉じる前に
    slotNotifier_ = nullptr;
    delete rc_;  rc_ = nullptr;
    delete qw_;  qw_ = nullptr;
    if (VideoEngine* eng = VideoEngine::instance()) eng->detachDisplay();   // engine の CUDA の仕事を終え、組を放してから
    frameSync_.destroy();
}

bool PresentHost::initialize(QString* error)
{
    VideoEngine* eng = VideoEngine::instance();
    create();   // HWND
    const bool tenBit = qgetenv("CUDA_VIEWER_DISPLAY_BITS") != "8";   // 8 で従来どおり 8bit（問題が出たとき用）
    // engine の CUDA と同じ GPU で作る（組のテクスチャ・フェンスを共有する）
    if (!swapChain_.create(reinterpret_cast<void*>(winId()), eng ? eng->displayAdapterLuid() : 0, tenBit,
                           g_vsync_swap_interval > 0, pixelSize(), error))
        return false;
    // 描画と engine の CUDA の順番（共有フェンス 2 本。CUDA に読み込めなければ表示できない）
    QString why;
    if (!frameSync_.create(swapChain_.device(), swapChain_.context(), &why)) {
        if (error) *error = "描画と CUDA の順番のフェンスを作れない: " + why;
        return false;
    }
    if (eng) {
        eng->attachDisplay(&frameSync_);
        eng->setScreenPx(screenPx(screen()));
    }
    trace_.setFrameSync(&frameSync_);
    trace_.setSwapChain(&swapChain_);
    if (!createQuick(error)) return false;
    if (!syncTargetSize()) { if (error) *error = "描く先のテクスチャを作れない"; return false; }
    startSlotNotifier();

    // モニターの HDR の状態: 1 秒ごとと、窓に戻ってきたとき（Windows の設定を変えて戻ってきた）に見る
    pollHdrDisplay(true);
    hdrPoll_ = new QTimer(this);
    hdrPoll_->setInterval(kHdrPollMs);
    connect(hdrPoll_, &QTimer::timeout, this, [this] { pollHdrDisplay(false); });
    hdrPoll_->start();
    connect(this, &QWindow::activeChanged, this, [this] { if (isActive()) pollHdrDisplay(true); });

    ready_ = true;
    RENDER_LOG << QString("[present] 自前の表示: DXGI フリップ（%1bit、待ち行列 1 枚、vsync %2%3）。D3D11: %4（%5）。Qt Quick も D3D11")
                          .arg(swapChain_.bits())
                          .arg(g_vsync_swap_interval > 0 ? "オン" : "オフ")
                          .arg(swapChain_.tearing() ? "・ティアリング可" : "")
                          .arg(swapChain_.adapterName(), swapChain_.adapterChoice());
    return true;
}

// 見えない QQuickWindow（QQuickRenderControl で、swapchain と同じ D3D11 のデバイス・immediate context に描く）
bool PresentHost::createQuick(QString* error)
{
    rc_ = new HostRenderControl(this);
    qw_ = new HostQuickWindow(rc_, this);
    qw_->setGraphicsDevice(QQuickGraphicsDevice::fromDeviceAndContext(swapChain_.device(), swapChain_.context()));
    if (!rc_->initialize()) {
        if (error) *error = "QQuickRenderControl::initialize に失敗";
        return false;
    }
    connect(rc_, &QQuickRenderControl::renderRequested, this, &PresentHost::requestFrame);
    connect(rc_, &QQuickRenderControl::sceneChanged,    this, &PresentHost::requestFrame);
    connect(this, &QWindow::screenChanged, this, [this](QScreen* s) {
        qw_->setScreen(s);
        if (VideoEngine* eng = VideoEngine::instance()) eng->setScreenPx(screenPx(s));
        sizeDirty_ = true;
        pollHdrDisplay(true);
        requestFrame();
    });
    return true;
}

// 待機ハンドルの合図を GUI スレッドのイベントとして受ける（待たない）。最初の合図は「空いている」
void PresentHost::startSlotNotifier()
{
    slotNotifier_ = new QWinEventNotifier(static_cast<HANDLE>(swapChain_.waitableHandle()));
    connect(slotNotifier_, &QWinEventNotifier::activated, this, &PresentHost::onSlot);
    slotNotifier_->setEnabled(true);
    watchdog_ = new QTimer(this);
    watchdog_->setSingleShot(true);
    connect(watchdog_, &QTimer::timeout, this, &PresentHost::onWatchdog);
}

void PresentHost::shutdown()
{
    if (!ready_) return;
    ready_ = false;
    if (slotNotifier_) slotNotifier_->setEnabled(false);
    if (watchdog_) watchdog_->stop();
    if (hdrPoll_) hdrPoll_->stop();
    if (rc_) rc_->invalidate();
}

void PresentHost::setRootItem(QQuickItem* item)
{
    root_ = item;
    if (!item) return;
    item->setParentItem(qw_->contentItem());
    resizeScene();
    requestFrame();
}

// ==============================================================
// いつ描くか
// ==============================================================

// UI の変更（renderRequested / sceneChanged・窓の大きさ）: 次に描ける時に 1 枚。
//   拍の最中は自分では描かず、engine に印を付けてもらい次にコマを出す vblank で一緒に描く（docs/RENDER_CORE.md 1.2）
void PresentHost::requestFrame()
{
    dirty_ = true;
    if (VideoEngine* eng = VideoEngine::instance(); eng && eng->holdUiRender()) return;
    noteWant();
    if (slotAvailable_) scheduleRender();
}

bool PresentHost::wantsRender() const
{
    if (kickPending_) return true;
    const VideoEngine* eng = VideoEngine::instance();
    return dirty_ && !(eng && eng->heartbeatOn());
}

void PresentHost::scheduleRender()
{
    if (renderPosted_) return;
    renderPosted_ = true;
    QMetaObject::invokeMethod(this, [this] {
        renderPosted_ = false;
        if (wantsRender() && slotAvailable_) renderFrame();
    }, Qt::QueuedConnection);
}

// engine の拍: 描けるならその場で。描けなければ次の合図で
void PresentHost::kick()
{
    if (!kickPending_) {
        if (const VideoEngine* eng = VideoEngine::instance()) {
            kickTickVbNs_ = eng->lastSyncNs();
            kickTickRecvNs_ = eng->lastTickRecvNs();
            kickTickPostNs_ = eng->lastTickPostNs();
            kickGui_ = trace_.enabled() ? GuiActivity::blame(kickTickPostNs_, kickTickRecvNs_) : GuiActivity::Blame{};
        }
    }
    kickPending_ = true;
    dirty_ = true;
    noteWant();
    if (slotAvailable_ && !inRender_) renderFrame();
    if (kickPending_) kickWaitedSlot_ = true;   // 描けなかった: 前の Present が画面に入るのを待つ（診断）
}

void PresentHost::onSlot()
{
    GuiActivity::Scope gui("presentSlot");
    if (!ready_) return;
    slotNotifier_->setEnabled(false);   // 合図 1 回につき Present 1 回。次は Present の後に受ける
    watchdog_->stop();
    slotAvailable_ = true;
    slotAtNs_ = mono_now_ns();
    sampleDisplayStats();
    notifyEngineShown();
    logStats();
    if (wantsRender()) scheduleRender();
}

void PresentHost::onWatchdog()
{
    if (!presentOutstanding_) return;
    if (++watchdogHits_ <= 5)
        qWarning() << "[present] 待機ハンドルの合図が" << kWatchdogMs << "ms 来ない。空いたことにして続ける（" << watchdogHits_ << "回目）";
    slotNotifier_->setEnabled(false);
    slotAvailable_ = true;
    notifyEngineShown();
    if (wantsRender()) scheduleRender();
}

void PresentHost::notifyEngineShown()
{
    if (!presentOutstanding_) return;
    presentOutstanding_ = false;
    if (VideoEngine* eng = VideoEngine::instance()) eng->onPresentShown(outstandingPresentId_, &timeline_);
}

// 表示の統計は「最後に画面に出た present」しか教えないので、取りこぼさないよう合図のたびと Present の直前に見る
void PresentHost::sampleDisplayStats()
{
    const DxgiSwapChain::Stats s = swapChain_.stats();
    timeline_.noteStats(s);
    if (trace_.enabled()) trace_.noteStats(s);
}

// ==============================================================
// 1 枚描いて出す
// ==============================================================

void PresentHost::renderFrame()
{
    GuiActivity::Scope gui("render");
    if (!ready_ || inRender_ || !slotAvailable_) return;
    if (!isExposed()) return;   // 最小化中などは描かない（dirty_ は残す。見えたら描く）
    if (!syncTargetSize()) return;

    inRender_ = true;
    const qint64 t0 = mono_now_ns();
    sampleDisplayStats();
    if (trace_.enabled())   // 拍が頼んだ描画だけ、その拍から測る
        trace_.beginDraw(t0, kickPending_ ? kickTickVbNs_ : 0, kickPending_ ? kickTickRecvNs_ : 0,
                         kickPending_ ? kickTickPostNs_ : 0, kickPending_ ? kickGui_ : GuiActivity::Blame{}, kickPending_ && kickWaitedSlot_);
    if (drawScene() && matchHdrCanvas() && swapChain_.present()) {
        slotAvailable_ = false;
        kickPending_ = false;
        kickWaitedSlot_ = false;
        presentOutstanding_ = true;
        outstandingPresentId_ = swapChain_.lastPresentCount();
        slotNotifier_->setEnabled(true);
        watchdog_->start(kWatchdogMs);
        ++presents_;
        const qint64 t1 = mono_now_ns();
        renderMsMax_ = (std::max)(renderMsMax_, (t1 - t0) / 1e6);
        noteSlotToPresent(t1);
        VideoEngine* eng = VideoEngine::instance();
        if (trace_.enabled()) {
            const quint64 serial = eng ? eng->frontSerial() : 0;
            trace_.presented(outstandingPresentId_, t1, serial != 0 && serial != lastFrontSerial_);
            lastFrontSerial_ = serial;
        }
        if (eng) eng->notePresentIssued();   // 次のコマの処理はこの描画の後に積む
    } else {
        dirty_ = true;   // 次の機会にもう一度
        if (trace_.enabled()) trace_.abandon();
    }
    inRender_ = false;
}

// Qt Quick を canvas へ描く（swapchain と同じ immediate context。endFrame で描画のコマンドが出る）。
//   描画の GPU の時間は endFrame の前後で測り（D3D11FrameSync::beginDraw / endDraw）、endDraw の合図の後に engine の
//   次のコマの CUDA の仕事が GPU で動く（VideoEngine::noteDrawSubmitted）
bool PresentHost::drawScene()
{
    const qint64 cpuBeginNs = mono_now_ns();
    rc_->polishItems();
    dirty_ = false;   // ここより後の変更は次の 1 枚
    rc_->beginFrame();
    rc_->sync();
    trace_.noteSynced();   // 診断: QML の変更をシーングラフへ写し終えた
    rc_->render();
    frameSync_.beginDraw();
    rc_->endFrame();
    const quint64 drawn = frameSync_.endDraw();
    trace_.endDraw(drawn);   // 診断: 描画のコマンドの終わり
    if (VideoEngine* eng = VideoEngine::instance()) eng->noteDrawSubmitted(drawn, cpuBeginNs);
    return drawn != 0;
}

// 窓の大きさ・DPI が変わったら canvas を作り直し、Qt Quick の描く先を差し替える
bool PresentHost::syncTargetSize()
{
    const QSize px = pixelSize();
    if (px.width() <= 0 || px.height() <= 0) return false;
    if (!sizeDirty_ && px == targetSize_) return true;

    // 描く先を外してから作り直す（Qt Quick が古い canvas を持ったまま ResizeBuffers しない）
    qw_->setRenderTarget(QQuickRenderTarget());
    if (!swapChain_.resize(px)) return false;
    attachCanvas();
    resizeScene();
    logSizes("canvas");
    targetSize_ = px;
    sizeDirty_ = false;
    return true;
}

void PresentHost::attachCanvas()
{
    QQuickRenderTarget rt = QQuickRenderTarget::fromD3D11Texture(swapChain_.canvas(), swapChain_.canvasFormat(), swapChain_.size());
    rt.setDevicePixelRatio(devicePixelRatio());
    qw_->setRenderTarget(rt);
}

// ==============================================================
// HDR で出す（docs/RENDER_CORE.md 1.5）
// ==============================================================

void PresentHost::setHdrMode(int mode)
{
    if (mode == hdrMode_) return;
    hdrMode_ = mode;
    updateHdrOut();
}

void PresentHost::setHdrMaxNit(int nit)
{
    if (nit == hdrMaxNit_) return;
    hdrMaxNit_ = nit;
    updateHdrOut();
}

void PresentHost::setSdrExpand(int percent)
{
    if (percent == sdrExpand_) return;
    sdrExpand_ = percent;
    updateHdrOut();
}

void PresentHost::pollHdrDisplay(bool force)
{
    if (!handle() || !hdrDisplay_.poll(reinterpret_cast<void*>(winId()), force)) return;
    const HdrDisplay::State& s = hdrDisplay_.state();
    RENDER_LOG << QString("[present] モニターの HDR: %1、SDR の白 %2 nit、最大 %3 nit")
                          .arg(s.hdrOn ? "オン" : "オフ").arg(s.sdrWhiteNit, 0, 'f', 0).arg(s.maxNit, 0, 'f', 0);
    hdrFailed_ = false;
    updateHdrOut();
    emit hdrStateChanged();
}

// 次に作るコマから効く。止まっていれば engine が今のコマを作り直す
void PresentHost::updateHdrOut()
{
    const HdrDisplay::State& s = hdrDisplay_.state();
    VideoEngine::HdrOut out, sdr;
    if (s.hdrOn && !hdrFailed_) {
        const float white = s.sdrWhiteNit > 0 ? s.sdrWhiteNit : kHdrWhiteNit;   // 取れなければ 203
        const float most  = hdrMaxNit_ > 0 ? float(hdrMaxNit_) : s.maxNit > 0 ? s.maxNit : kHdrDefaultPeakNit;
        if (hdrMode_ != HDR_SHOW_SDR) out.whiteNit = white;
        if (hdrMode_ == HDR_SHOW_FIT) out.maxNit = most;
        sdr.whiteNit = white;
        if (sdrExpand_ > 0) { sdr.maxNit = most; sdr.expand = float(sdrExpand_) / 100.0f; }
    }
    if (VideoEngine* eng = VideoEngine::instance()) eng->setHdrOut(out, sdr);
}

// canvas の形式は表のコマに合わせる: 先に作ってあるコマがあるので、設定を変えた瞬間ではなく、そのコマが表に入ったときに切り替える。
//   どちらのコマが表に入るかは sync で決まるので、違っていたら canvas を作り直してもう一度描く（切り替わりの 1 回だけ）
bool PresentHost::matchHdrCanvas()
{
    const VideoEngine* eng = VideoEngine::instance();
    const float white = eng ? eng->frontHdrWhite() : 0.0f;
    if (white > 0) swapChain_.setUiWhite(white);
    const bool want = white > 0 && !hdrFailed_;
    if (want == swapChain_.hdr()) return true;
    qw_->setRenderTarget(QQuickRenderTarget());
    if (!swapChain_.setHdr(want)) {
        if (!want) { sizeDirty_ = true; return false; }   // 次の描画で canvas から作り直す（syncTargetSize）
        qWarning() << "[present] スワップチェーンを HDR にできない（SDR で出す）";
        hdrFailed_ = true;
        updateHdrOut();
    }
    if (!swapChain_.canvas()) { sizeDirty_ = true; return false; }
    attachCanvas();
    RENDER_LOG << (swapChain_.hdr() ? QString("[present] 出力: HDR（PQ / BT.2020、UI の白 %1 nit）").arg(white, 0, 'f', 0)
                                    : QString("[present] 出力: SDR"));
    return drawScene();
}

// 見えない QQuickWindow は大きさを変えても resizeEvent が来ないので、窓・contentItem・ルートを明示して合わせる
//   （合わせないと Overlay が窓の中央に置かれ、メニューが中央に出る）
void PresentHost::resizeScene()
{
    if (!qw_) return;
    const QSizeF s = sceneSize();
    qw_->setGeometry(QRect(QPoint(0, 0), s.toSize()));
    qw_->contentItem()->setSize(s);
    if (root_) root_->setSize(s);
}

// Qt の size() は実寸とずれることがある（1px の端数は除く。docs/RENDER_CORE.md 1.1 の「大きさ」）:
//   ・表示倍率 500% など: 論理の整数では数 px の端数が出る
//   ・最大化のまま倍率の違う画面へ移った: 窓の枠は前の倍率の幅のまま、Qt は今の倍率の幅で計算する
//   ずれたまま使うと、場面の右や下が窓の外に切れるか、canvas の端が白く残る
QSizeF PresentHost::sceneSize() const
{
    const QSize client = pixelSize();
    const qreal dpr = devicePixelRatio();
    const QSize scene = (QSizeF(size()) * dpr).toSize();
    if (client.isEmpty() || dpr <= 0
        || (std::abs(client.width() - scene.width()) <= 1 && std::abs(client.height() - scene.height()) <= 1))
        return size();
    return QSizeF(client) / dpr;
}

QSize PresentHost::pixelSize() const
{
    RECT r{};
    if (handle() && GetClientRect(reinterpret_cast<HWND>(winId()), &r))
        return QSize(int(r.right - r.left), int(r.bottom - r.top));
    return size() * devicePixelRatio();
}

// 診断: canvas（GetClientRect の実寸）と Qt の窓の大きさ（size() × DPR）の食い違い。
//   場面は sceneSize が実寸に合わせる（合わせないと場面が切れるか、覆わない canvas の端が白く残る）。
//   全画面の出入りで Qt が持つ大きさ・枠の幅と Win32 の実寸がずれていないかを並べて出す
void PresentHost::logSizes(const char* where) const
{
    if (!handle()) return;
    HWND hwnd = reinterpret_cast<HWND>(winId());
    RECT cr{}, wr{};
    GetClientRect(hwnd, &cr);
    GetWindowRect(hwnd, &wr);
    const qreal dpr = devicePixelRatio();
    const QSize client(int(cr.right - cr.left), int(cr.bottom - cr.top));
    const QSize scene = (QSizeF(size()) * dpr).toSize();
    const QRect g = geometry(), fg = frameGeometry();
    const QMargins m = frameMargins();
    static const char* const kVis[] = { "Hidden", "AutomaticVisibility", "Windowed", "Minimized", "Maximized", "FullScreen" };
    const int v = int(visibility());
    // 表示倍率が 1.5 などのとき、Qt の大きさは論理の整数なので物理画素では 1px の端数が出る（Qt の窓ならどれも同じ）。
    //   これは食い違いとみなさない。出すのは 2px 以上ずれている間と、表示状態（全画面など）か一致/食い違いが変わったときだけ
    const bool off = std::abs(client.width() - scene.width()) > 1 || std::abs(client.height() - scene.height()) > 1;
    const int key = v * 2 + (off ? 1 : 0);
    if (!off && key == lastSizeLogKey_) return;
    lastSizeLogKey_ = key;
    qInfo().noquote() << QString("[size] %1: %2 / client %3x%4 / Qt %5x%6（論理 %7x%8 × %9）%10 / "
                                 "窓 (%11,%12) %13x%14 / Qt geometry (%15,%16) %17x%18・frame (%19,%20) %21x%22・枠 %23,%24,%25,%26 / zoomed %27")
        .arg(QLatin1String(where), QLatin1String(v >= 0 && v < 6 ? kVis[v] : "?"))
        .arg(client.width()).arg(client.height())
        .arg(scene.width()).arg(scene.height())
        .arg(width()).arg(height()).arg(dpr)
        .arg(!off ? QString("一致") : QString("食い違い（%1, %2）→ 場面は実寸に合わせた").arg(client.width() - scene.width()).arg(client.height() - scene.height()))
        .arg(wr.left).arg(wr.top).arg(wr.right - wr.left).arg(wr.bottom - wr.top)
        .arg(g.x()).arg(g.y()).arg(g.width()).arg(g.height())
        .arg(fg.x()).arg(fg.y()).arg(fg.width()).arg(fg.height())
        .arg(m.left()).arg(m.top()).arg(m.right()).arg(m.bottom())
        .arg(IsZoomed(hwnd) ? 1 : 0);
}

void PresentHost::noteWant()
{
    if (wantAtNs_ == 0) wantAtNs_ = mono_now_ns();
}

void PresentHost::noteSlotToPresent(qint64 presentNs)
{
    const qint64 from = (std::max)(slotAtNs_, wantAtNs_);
    slotAtNs_ = 0;
    wantAtNs_ = 0;
    if (from <= 0) return;
    const double ms = (presentNs - from) / 1e6;
    slotToPresentMaxMs_ = (std::max)(slotToPresentMaxMs_, ms);
    qint64 vb = 0; double per = 0;
    VideoEngine* eng = VideoEngine::instance();
    if (eng && eng->vblankGrid(vb, per) && ms * 1e6 > per) ++slotToPresentOver_;
}

// 5 秒ごと: 何枚出したか、待ち行列の深さ（出るまで何回か）、1 枚の描画にかかった時間、
//   表示側の遅れの手がかり（描けるようになってから Present まで・予定の vblank に遅れたコマ）
void PresentHost::logStats()
{
    const qint64 now = mono_now_ns();
    if (statsAtNs_ == 0) { statsAtNs_ = now; return; }
    if (now - statsAtNs_ < 5000000000LL) return;
    const double secs = (now - statsAtNs_) / 1e9;
    statsAtNs_ = now;
    if (!RenderDebug::enabled()) {   // ログは出さないが、数えた値は 5 秒ごとに捨てる（溜め続けない）
        int compared = 0, late = 0;
        timeline_.takeLateCount(compared, late);
        presents_ = 0; renderMsMax_ = 0; slotToPresentMaxMs_ = 0; slotToPresentOver_ = 0;
        return;
    }
    const DxgiSwapChain::Stats s = swapChain_.stats();
    const QString perSec = QString::number(presents_ / secs, 'f', 1);
    const QString render = QString::number(renderMsMax_, 'f', 1);
    int compared = 0, late = 0;
    timeline_.takeLateCount(compared, late);
    const QString slot = QString("描けるようになってから Present まで 最大 %1 ms（1 周期超え %2 回）")
                         .arg(slotToPresentMaxMs_, 0, 'f', 1).arg(slotToPresentOver_);
    if (s.valid)
        qDebug().noquote() << QString("[present] %1 枚/秒、最後の present %2・画面に出た present %3（vblank %4、出るまで %5 回）、1 枚の描画 最大 %6 ms、"
                                      "%7、予定の vblank に遅れたコマ %8/%9")
                              .arg(perSec).arg(s.lastPresent).arg(s.shownPresent).arg(s.shownVblank)
                              .arg(int(s.lastPresent) - int(s.shownPresent)).arg(render, slot).arg(late).arg(compared);
    else
        qDebug().noquote() << QString("[present] %1 枚/秒、表示の統計なし（画面合成を通っている）、1 枚の描画 最大 %2 ms、%3").arg(perSec, render, slot);
    const QString trace = trace_.takeSummary();
    if (!trace.isEmpty()) {
        qDebug().noquote() << "[present]" << trace;
        // 診断: GUI スレッドの主な処理の回数と時間（GuiActivity の印。この 5 秒）
        const QString gui = GuiActivity::takeStats();
        if (!gui.isEmpty()) qDebug().noquote() << "[present] GUI スレッド:" << gui;
    }
    presents_ = 0;
    renderMsMax_ = 0;
    slotToPresentMaxMs_ = 0;
    slotToPresentOver_ = 0;
}

// ==============================================================
// 窓のイベント
// ==============================================================

void PresentHost::exposeEvent(QExposeEvent*)
{
    if (isExposed()) requestFrame();
}

void PresentHost::resizeEvent(QResizeEvent*)
{
    sizeDirty_ = true;
    resizeScene();
    logSizes("resizeEvent");
    requestFrame();
}

QObject* PresentHost::focusObject() const
{
    // 文字入力（IME）とショートカットの対象は Qt Quick のフォーカスのある item
    return qw_ ? qw_->focusObject() : QWindow::focusObject();
}

bool PresentHost::event(QEvent* e)
{
    if (QuickInputForwarder::forward(e, qw_)) return true;
    switch (e->type()) {
    case QEvent::DevicePixelRatioChange:
        sizeDirty_ = true;
        requestFrame();
        break;
    case QEvent::UpdateRequest:   // requestUpdate（DisplayProbe の描き直しなど）
        requestFrame();
        return true;
    case QEvent::Close:           // 閉じる操作。書き出し中なら閉じずに確認を出す（closeGuard_）
        if (closeGuard_ && !closeGuard_()) {
            e->ignore();
            return true;
        }
        break;
    default:
        break;
    }
    return QWindow::event(e);
}
