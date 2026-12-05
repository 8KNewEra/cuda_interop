#include "protowindow.h"
#include "videotex.h"

#include <QCoreApplication>
#include <QKeyEvent>
#include <QScreen>
#include <QTimer>
#include <QWinEventNotifier>
#include <QDebug>
#include <algorithm>
#include <cmath>
#include <cstdio>

ProtoWindow::ProtoWindow(const ProtoOptions& o) : opt_(o)
{
    setSurfaceType(QSurface::Direct3DSurface);
    setTitle(QStringLiteral("d3d11_proto  (Esc: quit, F11: fullscreen)"));
    resize(opt_.win);
    log_.reserve(opt_.secs > 0 ? opt_.secs * 260 : 100000);
}

ProtoWindow::~ProtoWindow()
{
    if (started_ && !finished_) {
        swap_.waitIdle();
        cuda_.synchronize();
    }
    delete notifier_;
    notifier_ = nullptr;
    scene_.reset();   // QML（テクスチャの包み）を、CUDA の登録とテクスチャより先に消す
}

bool ProtoWindow::start(QString* error)
{
    const HWND hwnd = reinterpret_cast<HWND>(winId());
    const QSize px = size() * devicePixelRatio();
    if (!swap_.create(hwnd, opt_.tenBit, px, error)) return false;
    if (!cuda_.init(swap_.device(), swap_.adapter(), swap_.device5(), opt_, error)) return false;
    if (!gpuTimer_.init(swap_.device())) {
        if (error) *error = "D3D11 timestamp queries not available";
        return false;
    }
    scene_ = std::make_unique<QuickScene>();
    if (!scene_->init(this, swap_.device(), swap_.context(), error)) return false;
    if (!applySize(error)) return false;

    qInfo().noquote() << "[proto]" << opt_.describe();
    qInfo().noquote() << "[proto] D3D11:" << swap_.adapterName() << " CUDA:" << cuda_.deviceName()
                      << " screen" << (screen() ? screen()->refreshRate() : 0) << "Hz";

    notifier_ = new QWinEventNotifier(swap_.waitable());
    connect(notifier_, &QWinEventNotifier::activated, this, &ProtoWindow::onReady);
    started_ = true;
    startNs_ = monoNowNs();
    if (opt_.secs > 0) QTimer::singleShot(opt_.secs * 1000, this, &ProtoWindow::finish);
    return true;
}

QSize ProtoWindow::displaySizeFor(const QSize& px) const
{
    const double s = std::min(double(px.width()) / opt_.src.width(), double(px.height()) / opt_.src.height());
    return QSize(std::max(1, int(std::floor(opt_.src.width() * s))), std::max(1, int(std::floor(opt_.src.height() * s))));
}

bool ProtoWindow::applySize(QString* error)
{
    const QSize px = size() * devicePixelRatio();
    if (px.isEmpty()) return true;   // 最小化
    // GPU がこれまでの canvas と画面用テクスチャを使い終えてから（D3D11 → CUDA の順。どちらも合図は GPU へ出してある）
    swap_.waitIdle();
    cuda_.synchronize();
    if (!swap_.resize(px)) {
        if (error) *error = "swapchain resize failed";
        return false;
    }
    scene_->setTarget(swap_.canvas(), swap_.format(), px, size(), devicePixelRatio());

    const QSize disp = displaySizeFor(px);
    if (disp != cuda_.size()) {
        if (!cuda_.resize(disp, error)) return false;
        QVector<void*> texs;
        for (int i = 0; i < CudaDisplay::kSlots; ++i) texs.push_back(cuda_.texture(i));
        scene_->video()->setTextures(texs, disp, cuda_.half(), cuda_.generation());
        qInfo().noquote() << QString("[proto] window %1x%2 px, display texture %3x%4 (%5)")
                                 .arg(px.width()).arg(px.height()).arg(disp.width()).arg(disp.height())
                                 .arg(cuda_.half() ? "rgba16f" : "rgba8");
    }
    return true;
}

void ProtoWindow::onReady()
{
    if (!started_ || finished_) return;
    const qint64 t0 = monoNowNs();
    if (sizeDirty_) {
        sizeDirty_ = false;
        QString err;
        if (!applySize(&err)) {
            qWarning().noquote() << "[proto] resize failed:" << err;
            finish();
            return;
        }
    }

    FrameRow row;
    row.t_ms = double(t0) / 1e6;
    row.frame = frame_;
    row.slot = int(frame_ % CudaDisplay::kSlots);
    row.interval_ms = prevBeginNs_ ? double(t0 - prevBeginNs_) / 1e6 : -1;
    prevBeginNs_ = t0;

    // ---- 1. CUDA: 元画像 → 縮小 → slot ----
    cuda_.write(frame_, row.slot, &row.cuda_cpu_ms);

    // ---- 2. Qt Quick（D3D11）----
    const qint64 t1 = monoNowNs();
    ID3D11DeviceContext* ctx = swap_.context();
    cuda_.d3dWaitWritten(swap_.context4(), row.slot);   // fence: CUDA が書き終えるまで GPU で待つ
    gpuTimer_.begin(ctx, frame_);
    scene_->video()->setSlot(row.slot);
    if (frame_ % 15 == 0) scene_->setStatsText(statsText());
    scene_->render((t0 - startNs_) / 1000000);
    const qint64 t2 = monoNowNs();
    row.render_cpu_ms = double(t2 - t1) / 1e6;

    // ---- 3. 出す ----
    swap_.copyCanvas();
    gpuTimer_.end(ctx);
    cuda_.d3dSignalRead(swap_.context4(), row.slot);   // fence: この slot を読み終えた
    swap_.present();
    const qint64 t3 = monoNowNs();
    row.present_cpu_ms = double(t3 - t2) / 1e6;
    row.frame_cpu_ms = double(t3 - t0) / 1e6;

    // 表示の統計: 前に見たときから vblank が present より多く進んでいれば、その分だけ同じ絵が続いた（コマ落ち）
    //   統計を読む時刻が vblank の境目に重なると、vblank が 1 つ少なく読め（0 進んで present は 1）、
    //   次に 1 つ多く読める（2 進んで present は 1）。本当は毎回 1 ずつなので、少なく読めた分を覚えておき、
    //   8 コマ以内に多く読めた分と相殺する（相殺しきれない分だけをコマ落ちとして数える）
    const D3dSwapChain::Stats st = swap_.stats();
    if (st.valid) {
        if (prevStats_.valid && st.shownPresent != prevStats_.shownPresent) {
            row.shown_dp = int(st.shownPresent - prevStats_.shownPresent);
            row.shown_dv = int(st.shownVblank - prevStats_.shownVblank);
            const int d = row.shown_dv - row.shown_dp;
            if (frame_ - statDebtFrame_ > 8) statDebt_ = 0;
            if (d < 0) {
                statDebt_ += -d;
                statDebtFrame_ = frame_;
            } else if (d > 0) {
                const int cancel = std::min(statDebt_, d);
                statDebt_ -= cancel;
                row.missed = d - cancel;
                missedTotal_ += row.missed;
            }
        }
        prevStats_ = st;
    }

    log_.add(row);
    lastCudaCpu_ = row.cuda_cpu_ms;
    lastRenderCpu_ = row.render_cpu_ms;
    lastFrameCpu_ = row.frame_cpu_ms;
    if (row.interval_ms > 0) avgInterval_ = avgInterval_ > 0 ? avgInterval_ + (row.interval_ms - avgInterval_) * 0.05 : row.interval_ms;
    collectTimings();
    ++frame_;
}

void ProtoWindow::collectTimings()
{
    CudaDisplay::Timing t;
    while (cuda_.takeTiming(t)) {
        if (FrameRow* r = log_.find(t.frame)) {
            r->gen_gpu_ms = t.genMs;
            r->down_gpu_ms = t.downMs;
        }
        lastGen_ = t.genMs;
        lastDown_ = t.downMs;
    }
    qint64 f = 0;
    double ms = 0;
    while (gpuTimer_.take(swap_.context(), f, ms)) {
        if (FrameRow* r = log_.find(f)) r->render_gpu_ms = ms;
        lastRenderGpu_ = ms;
    }
}

QString ProtoWindow::statsText() const
{
    const QSize d = cuda_.size();
    return QString("mode %1   src %2x%3 %4  ->  %5x%6 %7\n"
                   "%8\n"
                   "interval   %9 ms  (%10 Hz)\n"
                   "frame cpu  %11 ms\n"
                   "cuda cpu   %12 ms   gen gpu %13   down gpu %14\n"
                   "render cpu %15 ms   render gpu %16\n"
                   "missed vblanks %17")
        .arg(opt_.fence ? "fence" : "map")
        .arg(opt_.src.width()).arg(opt_.src.height()).arg(opt_.src16 ? "rgba16" : "rgba8")
        .arg(d.width()).arg(d.height()).arg(cuda_.half() ? "rgba16f" : "rgba8")
        .arg(cuda_.deviceName())
        .arg(avgInterval_, 0, 'f', 2).arg(avgInterval_ > 0 ? 1000.0 / avgInterval_ : 0, 0, 'f', 1)
        .arg(lastFrameCpu_, 0, 'f', 2)
        .arg(lastCudaCpu_, 0, 'f', 2).arg(lastGen_, 0, 'f', 2).arg(lastDown_, 0, 'f', 2)
        .arg(lastRenderCpu_, 0, 'f', 2).arg(lastRenderGpu_, 0, 'f', 2)
        .arg(missedTotal_);
}

void ProtoWindow::finish()
{
    if (finished_) return;
    finished_ = true;
    if (notifier_) notifier_->setEnabled(false);
    if (started_) {
        swap_.waitIdle();
        cuda_.synchronize();
        collectTimings();
        const QString header = QString("d3d11_proto  %1\nD3D11 %2 / CUDA %3, window %4x%5 px, display %6x%7")
                                   .arg(opt_.describe(), swap_.adapterName(), cuda_.deviceName())
                                   .arg(swap_.size().width()).arg(swap_.size().height())
                                   .arg(cuda_.size().width()).arg(cuda_.size().height());
        const QString summary = log_.finish(opt_.csv, header, opt_.warmupMs);
        std::fputs(summary.toUtf8().constData(), stdout);
        std::fflush(stdout);
    }
    QCoreApplication::quit();
}

void ProtoWindow::resizeEvent(QResizeEvent* e)
{
    QWindow::resizeEvent(e);
    sizeDirty_ = true;   // 次のコマの頭で作り直す（コマの途中では変えない）
}

void ProtoWindow::keyPressEvent(QKeyEvent* e)
{
    if (e->key() == Qt::Key_Escape) {
        finish();
    } else if (e->key() == Qt::Key_F11) {
        if (visibility() == QWindow::FullScreen) showNormal();
        else showFullScreen();
    } else {
        QWindow::keyPressEvent(e);
    }
}

bool ProtoWindow::event(QEvent* e)
{
    if (e->type() == QEvent::Close) finish();
    return QWindow::event(e);
}
