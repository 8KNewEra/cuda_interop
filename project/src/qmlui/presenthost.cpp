#include "src/qmlui/presenthost.h"
#include "src/qmlui/quickinputforwarder.h"
#include "src/qmlui/videoengine.h"
#include "src/main/__global__.h"
#include "src/main/renderdebug.h"

#include <QOpenGLContext>
#include <QOpenGLFunctions>
#include <QOffscreenSurface>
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

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

namespace {
constexpr unsigned kGL_RGB10_A2 = 0x8059;
constexpr unsigned kGL_RGBA8    = 0x8058;
constexpr int      kWatchdogMs  = 250;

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
} // namespace

// ==============================================================
// 作る・壊す
// ==============================================================

PresentHost::PresentHost(QWindow* parent)
    : QWindow(parent)
{
    // GL の画素形式を付けない素の窓（DXGI のフリップ型スワップチェーンを載せる）
    setSurfaceType(QSurface::Direct3DSurface);
}

PresentHost::~PresentHost()
{
    shutdown();
    delete slotNotifier_;   // 待機ハンドル（swapChain_ が持つ）を閉じる前に
    slotNotifier_ = nullptr;
    if (ctx_ && surface_) ctx_->makeCurrent(surface_);
    delete rc_;  rc_ = nullptr;
    delete qw_;  qw_ = nullptr;
    if (VideoEngine* eng = VideoEngine::instance()) eng->detachDrawOrder();   // engine が読み込んだフェンスを先に外す
    drawOrder_.destroy(ctx_);   // GL の文脈がカレントのうちに
    interop_.close();       // GL の文脈がカレントのうちに
    if (ctx_) ctx_->doneCurrent();
    delete surface_; surface_ = nullptr;
    delete ctx_;     ctx_ = nullptr;
}

bool PresentHost::initialize(QString* error)
{
    if (!createGl(error)) return false;

    create();   // HWND
    const bool tenBit = qgetenv("CUDA_VIEWER_DISPLAY_BITS") != "8";   // 8 で従来どおり 8bit（問題が出たとき用）
    if (!swapChain_.create(reinterpret_cast<void*>(winId()), GlDxInterop::glAdapterLuid(ctx_), tenBit,
                           g_vsync_swap_interval > 0, pixelSize(), error))
        return false;
    if (!interop_.open(ctx_, swapChain_.device(), error)) return false;
    // 描画と次のコマの処理の順番を GPU で決める（DrawOrderFence）。検証用: CUDA_VIEWER_DRAW_ORDER=cpu で CPU が描画の終わりを待つ
    if (qgetenv("CUDA_VIEWER_DRAW_ORDER") == "cpu") {
        RENDER_LOG << "[present] 描画の順番: CPU が描画の終わりを待つ（CUDA_VIEWER_DRAW_ORDER=cpu）";
    } else {
        QString why;
        if (drawOrder_.create(ctx_, GlDxInterop::glAdapterLuid(ctx_), &why)) {
            if (VideoEngine* eng = VideoEngine::instance()) eng->attachDrawOrder(&drawOrder_);   // 結果は engine がログに出す
        } else {
            qWarning().noquote() << "[present] 描画の順番を GPU で決められない（CPU が描画の終わりを待つ）:" << why;
        }
    }
    if (!createQuick(error)) return false;
    if (!syncTargetSize()) { if (error) *error = "描く先のテクスチャを作れない"; return false; }
    startSlotNotifier();

    ready_ = true;
    RENDER_LOG << QString("[present] 自前の表示: DXGI フリップ（%1bit、待ち行列 1 枚、vsync %2%3）。D3D11: %4（%5）/ GL: %6")
                          .arg(swapChain_.bits())
                          .arg(g_vsync_swap_interval > 0 ? "オン" : "オフ")
                          .arg(swapChain_.tearing() ? "・ティアリング可" : "")
                          .arg(swapChain_.adapterName(), swapChain_.adapterChoice(),
                               QString::fromLatin1(reinterpret_cast<const char*>(ctx_->functions()->glGetString(GL_RENDERER))));
    return true;
}

// GL の文脈: engine と同じ既定フォーマットで、共有の文脈とつなぐ（engine のテクスチャをそのまま貼る）
bool PresentHost::createGl(QString* error)
{
    ctx_ = new QOpenGLContext;
    ctx_->setFormat(QSurfaceFormat::defaultFormat());
    ctx_->setShareContext(QOpenGLContext::globalShareContext());
    surface_ = new QOffscreenSurface;
    if (ctx_->create()) {
        surface_->setFormat(ctx_->format());
        surface_->create();
        if (ctx_->makeCurrent(surface_)) return true;
    }
    if (error) *error = "GL の文脈を作れない";
    return false;
}

// 見えない QQuickWindow（QQuickRenderControl で GL に描く）
bool PresentHost::createQuick(QString* error)
{
    rc_ = new HostRenderControl(this);
    qw_ = new HostQuickWindow(rc_, this);
    qw_->setGraphicsDevice(QQuickGraphicsDevice::fromOpenGLContext(ctx_));
    if (!rc_->initialize()) {
        if (error) *error = "QQuickRenderControl::initialize に失敗";
        return false;
    }
    connect(rc_, &QQuickRenderControl::renderRequested, this, &PresentHost::requestFrame);
    connect(rc_, &QQuickRenderControl::sceneChanged,    this, &PresentHost::requestFrame);
    connect(this, &QWindow::screenChanged, this, [this](QScreen* s) {
        qw_->setScreen(s);
        sizeDirty_ = true;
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
    if (ctx_ && surface_) ctx_->makeCurrent(surface_);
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

// UI の変更（Qt Quick の renderRequested / sceneChanged、窓の大きさ・露出）: 次に描ける時に 1 枚。
//   engine の拍の最中（表示のペース）は自分では描かず、engine に印を付けてもらう（holdUiRender）。拍が次にコマを出す vblank で
//   一緒に描く。以前はここで次の合図（= 次の vblank）に描いていたので、コマ番号・HUD などがコマごとに変わるたびに
//   コマとは別の vblank でもう 1 枚描き、2 vblank ごとに出すときも Present が約 220 枚/秒（CSV の swaps がほぼ 2）になって、
//   その描画が次のコマの処理と表示用 GPU を取り合っていた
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
    if (VideoEngine* eng = VideoEngine::instance()) {
        ctx_->makeCurrent(surface_);   // 描画の GPU の時刻のクエリはこの文脈で作っている
        eng->onPresentShown(outstandingPresentId_, &timeline_);
    }
}

// 表示の統計は「最後に画面に出た present」しか教えないので、取りこぼさないよう合図のたびと Present の直前に見る
void PresentHost::sampleDisplayStats()
{
    const DxgiSwapChain::Stats s = swapChain_.stats();
    timeline_.noteStats(s);
    if (trace_.enabled() && ctx_ && ctx_->makeCurrent(surface_)) trace_.noteStats(ctx_, s);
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
    if (trace_.enabled() && ctx_->makeCurrent(surface_))   // 拍が頼んだ描画だけ、その拍から測る
        trace_.beginDraw(ctx_, t0, kickPending_ ? kickTickVbNs_ : 0, kickPending_ ? kickTickRecvNs_ : 0,
                         kickPending_ ? kickTickPostNs_ : 0, kickPending_ ? kickGui_ : GuiActivity::Blame{}, kickPending_ && kickWaitedSlot_);
    if (drawScene() && swapChain_.present()) {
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
        if (trace_.enabled() && ctx_->makeCurrent(surface_)) trace_.abandon(ctx_);
    }
    inRender_ = false;
}

// Qt Quick を canvas へ描く。engine への知らせ（描画の前後）は QQuickWindow のシグナルで出る（qmlapp.cpp）
bool PresentHost::drawScene()
{
    if (!ctx_->makeCurrent(surface_)) return false;
    rc_->polishItems();
    dirty_ = false;   // ここより後の変更は次の 1 枚
    ctx_->makeCurrent(surface_);
    if (!interop_.lock()) return false;
    rc_->beginFrame();
    rc_->sync();
    trace_.noteSynced();   // 診断: QML の変更をシーングラフへ写し終えた
    rc_->render();
    rc_->endFrame();
    ctx_->makeCurrent(surface_);
    trace_.endDraw(ctx_);   // 診断: 描画のコマンドの終わり（endFrame で GL に出た後）
    drawOrder_.signalAfterDraw();   // この描画の後に合図（次のコマの CUDA の仕事が GPU で待つ。VideoEngine::upload）
    ctx_->functions()->glFlush();
    interop_.unlock();   // ここで D3D11 側に戻る
    return true;
}

// 窓の大きさ・DPI が変わったら canvas を作り直し、Qt Quick の描く先を差し替える
bool PresentHost::syncTargetSize()
{
    const QSize px = pixelSize();
    if (px.width() <= 0 || px.height() <= 0) return false;
    if (!sizeDirty_ && px == targetSize_) return true;
    if (!ctx_->makeCurrent(surface_)) return false;

    interop_.detach();
    if (!swapChain_.resize(px) || !interop_.attach(swapChain_.canvas())) return false;

    // GL は 0 行目を下として書き、D3D11 は 0 行目を上として出すので、上下を反転して描かせる
    QQuickRenderTarget rt = QQuickRenderTarget::fromOpenGLTexture(
        interop_.glTexture(), swapChain_.bits() == 8 ? kGL_RGBA8 : kGL_RGB10_A2, px);
    rt.setMirrorVertically(true);
    rt.setDevicePixelRatio(devicePixelRatio());
    qw_->setRenderTarget(rt);
    resizeScene();
    targetSize_ = px;
    sizeDirty_ = false;
    return true;
}

// 見えない QQuickWindow は OS の窓を持たないので、大きさを変えても resizeEvent が来ず、中身（contentItem）の大きさが
//   追従しない。contentItem はポップアップを重ねる層（Overlay）の基準で、これが 0 のままだと Overlay が窓の中央に置かれ、
//   メニューがボタンの下ではなく窓の中央に出ていた。窓・contentItem・ルートを明示して合わせる
void PresentHost::resizeScene()
{
    if (!qw_) return;
    qw_->setGeometry(QRect(QPoint(0, 0), size()));
    qw_->contentItem()->setSize(size());
    if (root_) root_->setSize(size());
}

QSize PresentHost::pixelSize() const
{
    RECT r{};
    if (handle() && GetClientRect(reinterpret_cast<HWND>(winId()), &r))
        return QSize(int(r.right - r.left), int(r.bottom - r.top));
    return size() * devicePixelRatio();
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
    if (!RenderDebug::enabled()) return;
    const qint64 now = mono_now_ns();
    if (statsAtNs_ == 0) { statsAtNs_ = now; return; }
    if (now - statsAtNs_ < 5000000000LL) return;
    const double secs = (now - statsAtNs_) / 1e9;
    statsAtNs_ = now;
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
    default:
        break;
    }
    return QWindow::event(e);
}
