// VideoEngine のうち、拍と描画の順番・画面に出たコマの計測（docs/RENDER_CORE.md 1・8）
#include "src/qmlui/engine/videoengine.h"
#include "src/qmlui/diag/gpumemlog.h"

#include <QStringList>
#include <QDebug>
#include <QDir>
#include <QFileInfo>
#include <QFile>
#include <QTextStream>
#include <QQuickWindow>
#include <QCoreApplication>
#include <QEvent>
#include "src/qmlui/present/vblankclock.h"
#include "src/qmlui/present/presenttimeline.h"
#include "src/qmlui/present/d3d11framesync.h"
#include "src/qmlui/diag/guiactivity.h"
#include "src/main/gpuworklog.h"
#include "src/main/renderdebug.h"
#include "src/main/apicheck.h"
#ifdef Q_OS_WIN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dwmapi.h>      // DwmGetCompositionTimingInfo（表示の計測。実際の vblank）
#include <dxgi1_2.h>     // 表示用の GPU（メインのモニターのアダプタ）
#endif
#include <cstring>
#include <QThread>
#include <QThreadPool>
#include <QRunnable>
#include <QVariantList>
#include <stdexcept>
#include <cmath>
#include <algorithm>
#include <utility>
#include <thread>
#include <QKeyEvent>
#include <QGuiApplication>
#include <QScreen>

// ==============================================================
// 拍と描画（vblank の拍で描く・描画の順番。docs/RENDER_CORE.md 1）
// 表へ入れる（syncFront）と組の輪は videoengine_ring.cpp
// ==============================================================

void VideoEngine::setPresentWindow(QQuickWindow* w)
{
    if (presentWindow_) presentWindow_->removeEventFilter(this);
    presentWindow_ = w;
    if (w) w->installEventFilter(this);
    // vblank の拍（自前の表示のときだけ使う。onVblankTick が見る）
    if (w) VblankClock::instance().setTick(this, [this](qint64 ns, int n, qint64 post) { onVblankTick(ns, n, post); });
    else   VblankClock::instance().setTick(nullptr, {});
}

bool VideoEngine::eventFilter(QObject* obj, QEvent* ev)
{
    // 診断: Ctrl+Shift+M でログに印（RENDER_DEBUG=1 のとき。記録と突き合わせる）
    if (RenderDebug::enabled() && obj == presentWindow_ && ev->type() == QEvent::KeyPress) {
        const auto* ke = static_cast<QKeyEvent*>(ev);
        if (ke->key() == Qt::Key_M && (ke->modifiers() & Qt::ControlModifier) && (ke->modifiers() & Qt::ShiftModifier)) {
            RENDER_LOG << "[mark] 印";
            return true;
        }
    }
    if (obj == presentWindow_ && ev->type() == QEvent::UpdateRequest && heartbeat_ && !inKick_) {
        deferredUpdate_ = true;            // 次の拍で描く
        return true;
    }
    return QObject::eventFilter(obj, ev);
}

// 拍で描くか（表示のペースの最中だけ）。拍の間の UI の変更は印だけ付け、次の拍でまとめて描く（RENDER_CORE.md 1.2）
void VideoEngine::setHeartbeat(bool on)
{
    if (heartbeat_ == on) return;
    heartbeat_ = on;
    lookMoved_ = false;
    if (timeline_) timeline_->resetChain();   // 表示のペースの外と中で、予定の数え方が続かない
    if (!on && deferredUpdate_ && presentWindow_) {
        deferredUpdate_ = false;
        presentWindow_->requestUpdate();   // 止めていた UI の更新を描く
    }
    // 表示のペースの外（一時停止など）では、出す時刻・sync の回数の予定は使わない。予定を待つ処理済みのコマを残すと、
    //   拍の止まった後は誰も拾わず、画面は 1 つ前のコマのまま（ラベルは新しいコマ）になり、次に何か描き直したときに
    //   初めて出て絵が動いて見える（2026-12-12: 一時停止してから表示ツール・画像処理を切り替えると映像が一瞬動いた）
    if (!on && !ready_.empty()) {
        for (ReadyFrame& r : ready_) { r.releaseAtNs = 0; r.releaseAtGen = 0; }
        QTimer::singleShot(0, this, [this] { if (!ready_.empty()) kickPresent(); });
    }
}

// 見回しのための描画（onVblankTick）は、次のコマを描く vblank がこれ以上先のときだけ。Present は画面合成を通ると
//   2 vblank 待ち行列をふさぐ
static constexpr int kLookDrawVblanks = 3;

// vblank の拍（VblankClock のスレッドから届く）。sync の回数を vblank の回数で数え、描くのは要る vblank だけ
void VideoEngine::onVblankTick(qint64 vblankNs, int vblanks, qint64 postNs)
{
    lastSyncNs_.store(vblankNs);
    lastTickRecvNs_ = mono_now_ns();
    lastTickPostNs_ = postNs;
    syncGen_.fetch_add(quint64(std::max(1, vblanks)));
    if (!heartbeat_) return;   // 表示のペースの外: 描くのは今までどおり（frameReady・UI の requestUpdate）
    // 前の拍の描画が Present まで行かなかった（待機ハンドルの合図を待っていた等）: 待たせたままにしない
    if (std::exchange(awaitingPresent_, false)) emit vblankDrawIssued();
    ticksSinceDraw_  += std::max(1, vblanks);
    ticksSinceFrame_ += std::max(1, vblanks);
    // UI だけの更新は、次にコマを出す vblank の描画にまとめる（RENDER_CORE.md 1.2）。
    // plannedEvery_ より長く描いていなければ UI だけでも描く。コマが控えているときは UI だけでは描かない
    const bool uiDue = deferredUpdate_ && ticksSinceDraw_ >= plannedEvery_.load() && ready_.empty();
    // VR を見回しているとき: 動画の fps より細かく動かす。この Present が画面に入ってから次のコマを描けるときだけ
    const bool lookDue = lookMoved_ && !presentInFlight_ && vblanksToNextFrame() >= kLookDrawVblanks;
    const bool draw = frameDue() || uiDue || lookDue;
    if (hmdWatching()) {
        // HMD で見ている間は、画面より HMD に出るコマを優先する: 画面の描画（CPU で約 3 ms）も、処理済みのコマが出るのも待たずに、
        //   拍ごとに次のコマを積む（RENDER_CORE.md 10）。積めなければ、いつもどおり描画の後で積む
        drawReleaseOffNs_ = 0;
        uploadFirst_ = true;
        emit uploadBeforeDraw();
        uploadFirst_ = false;
    }
    if (draw) {
        awaitingPresent_ = true;
        drawKickNs_ = mono_now_ns();
        kickPresent();   // 書く組が空いていればその場で描いて Present する（notePresentIssued）
    } else {
        // この vblank は描かない: すぐ次のコマを積んでよい（1 コマに要る時間には最後に描いた拍の値を使う）
        emit vblankDrawIssued();
    }
}

// 処理済みのコマがあればその出す sync まで。まだ無ければ、予定の間隔の残り
int VideoEngine::vblanksToNextFrame() const
{
    if (ready_.empty()) return std::max(0, plannedEvery_.load() - ticksSinceFrame_);
    const quint64 at = ready_.front().releaseAtGen, gen = syncGen_.load();
    return at > gen ? int(at - gen) : 0;
}

// 次の描画で表に入るコマがあるか（syncFront が選ぶ条件と同じ）。偽なら描かない
//   （表の変わらない Present は待ち行列をふさぎ、次のコマが 1 vblank 遅れる。RENDER_CORE.md 1.2）
bool VideoEngine::frameDue()
{
    const quint64 gen = syncGen_.load();
    const qint64 now = mono_now_ns();
    int eligible = -1;
    for (int i = 0; i < int(ready_.size()); ++i) {
        const ReadyFrame& r = ready_[size_t(i)];
        if (r.releaseAtGen > 0 && gen < r.releaseAtGen) break;
        if (r.releaseAtNs > 0 && now < r.releaseAtNs) break;
        eligible = i;
    }
    if (eligible < 0) return false;
    if (!display_paced() || !sync_) return true;   // vsync オフは処理の終わりを待たずに入れる（syncFront と同じ）
    for (int i = eligible; i >= 0; --i)
        if (sync_->wroteDone(ready_[size_t(i)].wrote)) return true;
    return false;
}

// その場で sync まで進める。UpdateRequest を直接送る（update だけだと Windows は約 5ms 後になる）
void VideoEngine::kickPresent()
{
    if (ready_.empty() && !heartbeat_) return;
    emit presentRequested();   // 映像とヒストグラムの item が update()（同期の接続）
    if (presentWindow_) {
        inKick_ = true;
        deferredUpdate_ = false;   // この sync で UI の変更もまとめて描く
        lookMoved_ = false;
        const qint64 t0 = mono_now_ns();
        ++kicks_;
        ticksSinceDraw_ = 0;
        QEvent ev(QEvent::UpdateRequest);
        QCoreApplication::sendEvent(presentWindow_, &ev);
        // 計測（CSV の kick_max_ms / kick_sum_ms）: sync を頼んで GUI スレッドが止まった時間
        const double ms = (mono_now_ns() - t0) / 1e6;
        kickSumMs_ += ms;
        if (ms > kickMaxMs_) kickMaxMs_ = ms;
        inKick_ = false;
    }
}

// この vblank の描画を Present した。次のコマの処理は、この描画の後に積む（RENDER_CORE.md 1.3）。
//   順番は GPU が守る（次のコマの CUDA の仕事はこの描画の合図を待つ: upload）ので、積んだらすぐ次のコマを積んでよい
void VideoEngine::notePresentIssued()
{
    presentInFlight_ = true;
    if (!awaitingPresent_) return;
    releaseAfterDraw();
}

// 表示の D3D11 をつなぐ（PresentHost::initialize。GUI スレッド・表示用 GPU の CUDA がカレント）
void VideoEngine::attachDisplay(D3D11FrameSync* sync)
{
    detachDisplay();
    sync_ = sync;
    drawnWaited_ = 0;
    if (sync_) RENDER_LOG << "[VideoEngine] 表示: 組は D3D11 のテクスチャ（RGBA16F）。描画との順番は共有フェンス（GPU の上）";
}

// 表示の D3D11 を外す（PresentHost が消える前）: CUDA の仕事を終えて組を全部消す
void VideoEngine::detachDisplay()
{
    if (!sync_) return;
    destroyAllSlots();
    sync_ = nullptr;
    backFreeAfter_ = drawnWaited_ = frontWrote_ = lastDraw_ = 0;
    frontWaited_ = false;
}

// この拍の描画の後: 次のコマを積んでよい。描画を頼んでからここまでを記録する（frameCycleMs の前半。RENDER_CORE.md 3.1）
void VideoEngine::releaseAfterDraw()
{
    drawReleaseOffNs_ = drawKickNs_ > 0 ? std::max<qint64>(0, mono_now_ns() - drawKickNs_) : -1;
    awaitingPresent_ = false;
    emit vblankDrawIssued();   // 先に次のコマの upload（PlayerController::tryPresent）
    emit drawIssued();         // その後に UI の定期更新
}

// ==============================================================
// 描画の知らせ（PresentHost から）と GPU の時間の計測
// ==============================================================

// 描画のコマンドを出した（PresentHost::drawScene。endFrame の後、Present の前）。GPU の時間は画面に入ったときに読む
void VideoEngine::noteDrawSubmitted(quint64 drawn, qint64 cpuBeginNs)
{
    afterRenderNs_.store(mono_now_ns());
    if (!drawn) return;
    lastDraw_ = drawn;
    drawCpuBeginNs_ = cpuBeginNs;
}

// engine の処理の GPU の時刻（計測）を読む（変換のストリームの CPU コールバックの時刻。upload したコマだけ）
//   処理の始め = 変換の終わり、終わり = 処理パス・ヒストグラム・表示の終わり。ヒストグラムは CUDA のイベントの間
VideoEngine::ProcGpu VideoEngine::takeProcGpu(quint64 upSeq)
{
    ProcGpu r;
    if (upSeq == 0) return r;
    HostStamp& h = hostStamps_[upSeq % kHostStamps];
    if (h.seq.load() != upSeq) return r;   // 古すぎて上書きされた
    r.cpuStartNs = h.procCpuNs;
    r.gpuStartNs = h.convNs.load();
    if (r.gpuStartNs > 0 && h.procTimed && cudaEventQuery(h.procEv[1]) == cudaSuccess) {
        float ms = 0;
        if (cudaEventElapsedTime(&ms, h.procEv[0], h.procEv[1]) == cudaSuccess) r.gpuEndNs = r.gpuStartNs + qint64(double(ms) * 1e6);
    }
    if (h.histTimed && h.histEv[0] && h.histEv[1] && cudaEventQuery(h.histEv[1]) == cudaSuccess) {
        float ms = 0;
        if (cudaEventElapsedTime(&ms, h.histEv[0], h.histEv[1]) == cudaSuccess) r.histGpuMs = ms;
    }
    return r;
}

// ==============================================================
// 画面に出たコマ（合図 → recordShownFrame → onFrameShown）
// ==============================================================

// Present が画面に入った（待機ハンドルの合図。PresentHost）: 表にあったコマを控える
void VideoEngine::onPresentShown(unsigned presentId, PresentTimeline* timeline)
{
    presentInFlight_ = false;
    timeline_ = timeline;
    shownPresentId_ = presentId;
    recordShownFrame();
}

bool VideoEngine::hasDisplayFeedback() const
{
    return timeline_ && timeline_->hasStats();
}

// Present した絵が画面に入った（onPresentShown から。GUI スレッド）
void VideoEngine::recordShownFrame()
{
    if (releasing_) {   // ファイルの後始末: 描画が進んだので続ける（engine の文脈で）
        ++releaseRenders_;
        QMetaObject::invokeMethod(this, [this] { continueRelease(); }, Qt::QueuedConnection);
    }

    // 計測は GUI スレッドで（front_ を書くのは sync だけなので、ここで読んでよい）
    const qint64 now   = mono_now_ns();
    const qint64 after = afterRenderNs_.exchange(0);
    const ShownFrame shown = front_.valid ? front_.shown : ShownFrame{};
    const quint64 gen  = syncGen_.load();   // 画面に入った時点の sync の回数
    const unsigned presentId = std::exchange(shownPresentId_, 0u);   // 自前の表示のときだけ（onPresentShown）
    // 計測: この描画が GPU で始まった・終わった時刻（D3D11 の timestamp の間隔と、終わりを待つスレッドが記録した時刻。
    //   始まり = 終わり − 間隔。画面に入った後なのでたいてい読める。読めなければ -1）
    RenderGpu rg;
    rg.cpuBeginNs = drawCpuBeginNs_;
    double drawMs = -1;
    qint64 doneNs = 0;
    if (sync_ && sync_->drawTimes(lastDraw_, drawMs, doneNs) && doneNs > 0) {
        rg.gpuEndNs = doneNs;
        if (drawMs >= 0) rg.gpuStartNs = doneNs - qint64(drawMs * 1e6);
    }
    QMetaObject::invokeMethod(this, [this, now, after, shown, gen, rg, presentId] {
        onFrameShown(now, after, shown, gen, rg, presentId);
    }, Qt::QueuedConnection);
}

// 取りこぼし（予定の vblank に出なかった）を原因で分ける（RENDER_CORE.md 8.2）:
//   3 = 処理（予定の sync に間に合わない）、1 = 表示側（表に入った後に vblank を逃した）、
//   2 = GUI（画面に入った知らせを受けるのが半周期以上遅れた）、0 = なし
int VideoEngine::classifyMiss(double intervalMs, const ShownFrame& painted)
{
    qint64 vb = 0; double per = 0;
    if (!vblankGrid(vb, per)) return 0;
    const bool procLate = painted.releaseGen > 0 && painted.entryGen > painted.releaseGen && painted.heldNotReady;
    bool dispLate = false;
    if (hasDisplayFeedback()) {
        if (lateFrames_ > 0) { --lateFrames_; dispLate = true; }
    } else {
        dispLate = intervalMs > 0 && intervalMs * 1e6 > per * (plannedEvery_.load() + 0.5);
    }
    if (procLate) return 3;
    if (!dispLate) return 0;
    return swapToGuiMaxMs_ * 1e6 > per * 0.5 ? 2 : 1;
}

// 前に画面に出たコマから今のコマまで、再生の順で何コマ進んだか（1 = 飛ばしなし）。
//   再生は範囲の終わりの次に範囲の始めへ戻る（ループ）。番号が戻ったらその折り返しとみなし、
//   範囲の終わりまでと始めからの分を足す（そのまま引くと負になり、飛ばしたコマとして範囲の長さぶん数えていた）
int VideoEngine::frameStepSince(int prevFrameNo, int frameNo) const
{
    const int step = frameNo - prevFrameNo;
    if (step >= 0) return step;
    const int start = VideoInfo.start_range_framesNo, end = VideoInfo.end_range_framesNo;
    if (end < start || prevFrameNo > end || frameNo < start) return step;   // 範囲の外: 折り返しではない（シークなど）
    return (end - prevFrameNo) + (frameNo - start) + 1;
}

void VideoEngine::setSteadyPlayback(bool on)
{
    if (on && !steady_) ++steadySession_;   // 安定した再生の始まり（ここから描くコマを 1 つの区切りとして数える）
    steady_ = on;
    if (!on) {
        // 一時停止・シーク・逆再生の間は起点を捨てる（再開直後の長い間隔を数えない）
        lastPresentNs_    = -1;
        lastPresentFrame_ = -1;
        overwrittenSince_ = 0;
        prevTickNs_       = 0;
        prevVblankIdx_    = -1;
        prevVblankNs_     = 0;
        lateFrames_       = 0;
        if (timeline_) timeline_->resetChain();   // 再開後のコマと、止める前のコマの vblank を比べない
        perf_.resetTiming();
    }
}

void VideoEngine::onFrameShown(qint64 now, qint64 afterRender, const ShownFrame& painted, quint64 syncGenAtSwap,
                                 const RenderGpu& rg, unsigned presentId)
{
    GuiActivity::Scope gui("frameShown");
    {   // 計測（CSV の swap_to_gui_max_ms）: Present が画面に入った合図から、この通知を処理し始めるまで（GUI の混み具合）
        const double lag = (mono_now_ns() - now) / 1e6;
        if (lag > swapToGuiMaxMs_) swapToGuiMaxMs_ = lag;
    }
    Q_UNUSED(syncGenAtSwap);

    // swap の回数と時間は同じフレームの描き直しも数える（二重に描いていないか、swap が止まっていないか）
    const double swapMs = afterRender > 0 ? (now - afterRender) / 1e6 : -1.0;
    ++swapsSincePresent_;
    if (swapMs > swapMaxMsSince_) swapMaxMsSince_ = swapMs;

    // 新しいコマを初めて運んだ present を登録し、画面に出たと分かったコマが予定の vblank に出たかを見る
    const bool newFrame = painted.serial != 0 && painted.serial != presented_.serial;
    if (timeline_) {
        if (newFrame) timeline_->addFrame(steady_ && painted.releaseGen > 0 ? presentId : 0, painted.entryGen);
        lateFrames_ += timeline_->resolve();
    }
    // 1 回の描画の GPU の時間（vblank ごとに掛かる。表示の間隔を決める: renderGpuMs）
    if (rg.gpuStartNs > 0 && rg.gpuEndNs > rg.gpuStartNs) renderGpu_.add(std::min((rg.gpuEndNs - rg.gpuStartNs) / 1e6, 100.0));
    // 同じフレームの描き直し（UI だけの更新・ズーム・出す時刻待ち）は表示として数えない
    if (!newFrame) return;
    // このコマの GPU の処理が終わった時刻（計測。ログを取っていなくても毎回読む: readyLatencyMs）
    const ProcGpu procH = takeProcGpu(painted.upSeq);
    if (GpuWorkLog::enabled()) {   // 診断: このコマの変換と処理（どちらも CUDA のコールバックの時刻）が走った時間
        if (painted.upSeq > 0) {
            const HostStamp& h = hostStamps_[painted.upSeq % kHostStamps];
            if (h.seq.load() == painted.upSeq) {
                const qint64 rd = h.readyNs.load(), ex = h.expandNs.load(), cv = h.convNs.load();
                if (ex > 0) GpuWorkLog::add("decompress", qint64(painted.upSeq), rd, ex);
                GpuWorkLog::add("convert", qint64(painted.upSeq), ex > 0 ? ex : rd, cv);
            }
        }
        GpuWorkLog::add("process", qint64(painted.serial), procH.gpuStartNs, procH.gpuEndNs);
    }
    // 処理に要る時間（upload の始めから GPU の処理の終わり。順番待ちを含む）: readyLatencyMs（最大）と readySpanMs（p99）
    if (procH.gpuEndNs > 0 && painted.uploadNs > 0) {
        const double ms = std::clamp((procH.gpuEndNs - painted.uploadNs) / 1e6, 0.0, 200.0);
        readyLat_.add(ms);
        // 表示のペースで出したコマ（releaseGen あり）だけ数える（ペースを使わないコマはデータ待ちを含むため）
        const bool counted = steady_ && lastPresentNs_ >= 0 && painted.workEpoch == workEpoch_ && painted.releaseGen > 0;
        if (counted) {
            readySpan_.add(ms);
            if (painted.releaseOffNs >= 0 && painted.cycleEpoch == cycleEpoch_) frameCycle_.add(std::min(painted.releaseOffNs / 1e6 + ms, 200.0));
        }
    }
    // 1 コマの GPU の仕事 = 変換 ＋ 処理（処理パス・ヒストグラム・表示）。待ち時間は含まない（gpuWorkMs）
    if (procH.gpuEndNs > 0 && procH.gpuStartNs > 0 && painted.upSeq > 0) {
        const HostStamp& h = hostStamps_[painted.upSeq % kHostStamps];
        double convMs = 0;
        if (h.seq.load() == painted.upSeq) {
            const qint64 rd = h.readyNs.load(), cv = h.convNs.load();
            if (rd > 0 && cv > rd) convMs = (cv - rd) / 1e6;
        }
        const double ms = convMs + (procH.gpuEndNs - procH.gpuStartNs) / 1e6;
        if (ms > 0 && painted.workEpoch == workEpoch_) gpuWork_.add(std::min(ms, 200.0));
    }
    const double intervalMs = lastPresentNs_ >= 0 ? (now - lastPresentNs_) / 1e6 : -1.0;
    const double uploadIvMs = (lastPresentNs_ >= 0 && presented_.uploadNs >= 0 && painted.uploadNs >= 0)
                              ? (painted.uploadNs - presented_.uploadNs) / 1e6 : -1.0;
    const double latencyMs  = painted.uploadNs >= 0 ? (now - painted.uploadNs) / 1e6 : -1.0;
    // 飛ばしたコマは、前に出たコマと同じ安定した再生の中で描いたコマどうしでだけ数える（逆再生から戻った直後に
    //   逆再生中に描いたコマが出ても、その番号の差を飛ばしとして数えない）
    const bool   sameRun    = lastPresentFrame_ >= 0 && painted.steadySession != 0 && painted.steadySession == lastPresentSession_;
    const int    step       = sameRun ? frameStepSince(lastPresentFrame_, painted.frameNo) : 1;
    // 番号の飛びのうち、デコードしたのに出さなかった枚数（skipped）と、素材に元から無い枚数（srcGap。番号は pts から作る）
    const int    skipped    = sameRun ? std::max(0, int(painted.decodeSeq - lastPresentSeq_) - 1) : 0;
    const int    srcGap     = std::max(0, step - 1 - skipped);
    const int    overwritten = overwrittenSince_;

    if (steady_) perf_.addPresent(intervalMs, latencyMs, skipped, srcGap, overwritten);

    // 取りこぼしの分類（表示の間隔とデコードの上限が使う。CSV の miss）。予定の間隔は presentEveryVblanks
    const int missCls = classifyMiss(intervalMs, painted);
    const double presSwapMax = swapMaxMsSince_, presGuiLag = swapToGuiMaxMs_;

    // 診断の CSV（RENDER_DEBUG=1。最初の表示で開く）
    if (!presentLogTried_) {
        presentLogTried_ = true;
        if (RenderDebug::enabled()) {
            const QString path = RenderDebug::csvPath("render_frames.csv");
            presentLogFile_ = std::make_unique<QFile>(path);
            if (presentLogFile_->open(QIODevice::WriteOnly | QIODevice::Truncate | QIODevice::Text)) {
                presentLog_ = std::make_unique<QTextStream>(presentLogFile_.get());
                *presentLog_ << "t_ms,frame_no,step,present_interval_ms,upload_interval_ms,upload_to_present_ms,overwritten,steady,"
                                "tick_interval_ms,tick_to_begin_ms,decode_ms,emit_to_recv_ms,recv_to_upload_ms,"
                                "vblank_idx,vblank_step,swap_phase,refresh_ms,paced,"
                                "swaps,swap_ms,swap_max_ms,sync_late_ms,pend_waits,dropped,vb_src,"
                                "up_wait_ms,up_map_ms,up_fbo_ms,up_total_ms,kick_max_ms,kick_sum_ms,swap_to_gui_max_ms,"
                                "miss,target_fps,cap_fps,over,"
                                "proc_q_ms,proc_gpu_ms,proc_end_to_sync_ms,proc_end_to_v_ms,rnd_q_ms,rnd_gpu_ms,rnd_end_to_v_ms,"
                                "data_ready_ms,conv_done_ms,ready_to_v_ms,interop_nb,"
                                "hist_gpu_ms,disp_prio,not_ready,ready_lat_ms,gpu_work_ms,ready_span_ms,feedback,free_to_up_ms,skipped,src_gap\n";
                qDebug().noquote() << "[RenderDebug] コマごとの記録:" << path;
            } else {
                qWarning() << "[RenderDebug] コマごとの記録を開けません:" << path;
                presentLogFile_.reset();
            }
        }
    }
    if (presentLog_) {
        // 受け渡しの内訳（ms。どれかの時刻が無ければ -1）
        auto span = [](qint64 a, qint64 b) { return (a > 0 && b > 0) ? (b - a) / 1e6 : -1.0; };
        const ShownFrame& f = painted;
        const double tickIv   = span(prevTickNs_, f.tickNs);
        const double tickBeg  = span(f.tickNs, f.decodeBeginNs);
        const double decodeMs = span(f.decodeBeginNs, f.emitNs);
        const double emitRecv = span(f.emitNs, f.recvNs);
        const double recvUp   = span(f.recvNs, f.uploadNs);

        // 実際の vblank（DWM）: swap の後の最初の vblank の番号と、swap が周期のどこで起きたか（0..1）
        qint64 vbIdx = -1; long long vbStep = -1; double phase = -1, refreshMs = -1;
        {
            qint64 vbNs = 0; double perNs = 0;
            if (vblankGrid(vbNs, perNs)) {
                const double k  = double(now - vbNs) / perNs;          // 最後の vblank から何周期後に swap したか
                const double kf = std::floor(k);
                phase     = k - kf;
                const qint64 nextVb = vbNs + qint64((kf + 1) * perNs);  // swap の後の最初の vblank
                // 番号は時刻の差から数える（DWM の cRefresh は qpcVBlank と食い違うことがあり使わない）
                if (prevVblankIdx_ >= 0 && prevVblankNs_ > 0) {
                    vbStep = std::llround(double(nextVb - prevVblankNs_) / perNs);
                    vbIdx  = prevVblankIdx_ + vbStep;
                } else {
                    vbIdx = 0;
                }
                prevVblankNs_ = nextVb;
                refreshMs     = perNs / 1e6;
            }
        }
        auto num = [](double v) { return QString::number(v, 'f', 3); };
        // GPU の時刻（計測）: 狙った vblank V = 出してよい時刻 ＋ 1 周期 ＋ 0.5ms。差が正なら余裕、負なら遅れ
        auto gpuSpan = [](qint64 a, qint64 b) { return (a > 0 && b > 0) ? (b - a) / 1e6 : -9999.0; };
        const ProcGpu& proc = procH;
        // コマのデータが揃った時刻・変換が終わった時刻（CPU のコールバック。upload したコマだけ）
        qint64 hsReady = -1, hsConv = -1;
        if (f.upSeq > 0) {
            const HostStamp& h = hostStamps_[f.upSeq % kHostStamps];
            if (h.seq.load() == f.upSeq) { hsReady = h.readyNs.load(); hsConv = h.convNs.load(); }
        }
        qint64 targetV = -1;
        {
            qint64 vb2 = 0; double per2 = 0;
            if (f.releaseNs > 0 && vblankGrid(vb2, per2)) targetV = f.releaseNs + qint64(per2 * 1.5);   // 出してよい時刻は V − 1.5 周期
        }
        *presentLog_ << num(now / 1e6) << ',' << f.frameNo << ',' << step << ','
                     << num(intervalMs) << ',' << num(uploadIvMs) << ','
                     << num(latencyMs) << ',' << overwritten << ',' << (steady_ ? 1 : 0) << ','
                     << num(tickIv) << ',' << num(tickBeg) << ',' << num(decodeMs) << ','
                     << num(emitRecv) << ',' << num(recvUp) << ','
                     << vbIdx << ',' << vbStep << ',' << QString::number(phase, 'f', 4) << ',' << num(refreshMs) << ','
                     << f.paced << ','
                     << swapsSincePresent_ << ',' << num(swapMs) << ',' << num(swapMaxMsSince_) << ','
                     << num(f.releaseNs > 0 && f.syncNs > 0 ? (f.syncNs - f.releaseNs) / 1e6 : -1.0) << ','
                     << f.pendWaits << ',' << f.dropped << ',' << lastGridSrc_ << ','
                     << num(f.upWaitMs) << ',' << num(f.upMapMs) << ',' << num(f.upFboMs) << ',' << num(f.upTotalMs) << ','
                     << num(kickMaxMs_) << ',' << num(kickSumMs_) << ',' << num(swapToGuiMaxMs_) << ','
                     << missCls << ',' << num(diagTargetFps_) << ',' << num(diagCapFps_) << ',' << (diagOver_ ? 1 : 0) << ','
                     << num(gpuSpan(proc.cpuStartNs, proc.gpuStartNs)) << ',' << num(gpuSpan(proc.gpuStartNs, proc.gpuEndNs)) << ','
                     << num(gpuSpan(proc.gpuEndNs, f.syncNs)) << ',' << num(gpuSpan(proc.gpuEndNs, targetV)) << ','
                     << num(gpuSpan(rg.cpuBeginNs, rg.gpuStartNs)) << ',' << num(gpuSpan(rg.gpuStartNs, rg.gpuEndNs)) << ','
                     << num(gpuSpan(rg.gpuEndNs, targetV)) << ','
                     << num(gpuSpan(f.emitNs, hsReady)) << ',' << num(gpuSpan(hsReady, hsConv)) << ','
                     << num(gpuSpan(hsReady, targetV)) << ',' << (interopNonBlocking_ ? 1 : 0) << ','
                     << num(proc.histGpuMs) << ','
                     << displayPrio_ << ',' << notReadyHolds_.exchange(0) << ',' << num(readyLatencyMs()) << ',' << num(gpuWorkMs()) << ','
                     << num(readySpanMs()) << ',' << (hasDisplayFeedback() ? 1 : 0) << ','
                     << num(span(presented_.syncNs, f.uploadNs)) << ','
                     << skipped << ',' << srcGap << '\n';   // 裏が空いてから upload を始めるまで（GUI スレッドの待ち）
        if (++presentLogLines_ % 120 == 0) presentLog_->flush();
        prevTickNs_    = f.tickNs;
        prevVblankIdx_ = vbIdx;
    }

    swapsSincePresent_ = 0;
    kickMaxMs_ = kickSumMs_ = 0;
    swapToGuiMaxMs_ = 0;
    swapMaxMsSince_    = -1;
    emit framePresented(now, missCls, presSwapMax, presGuiLag);   // 受け手は Queued で受けること（描画の途中で QML を動かさない）
    presented_        = painted;
    lastPresentNs_    = now;
    lastPresentFrame_ = painted.frameNo;
    lastPresentSeq_   = painted.decodeSeq;
    lastPresentSession_ = painted.steadySession;
    overwrittenSince_ = 0;
}

// 実際の vblank の格子（DwmGetCompositionTimingInfo の qpcVBlank と周期。周期が 3〜50ms から外れる値は捨てる）
bool VideoEngine::vblankGrid(qint64& vbNs, double& perNs) const
{
    // ウィンドウがあるモニターの vblank（VblankClock）。メインと違うリフレッシュのモニターでも正しい
    //   VRR で動いている間は VblankClock が自分で刻む拍（リフレッシュの上限の周期）。出どころは 2
    if (VblankClock::instance().grid(vbNs, perNs)) {
        const int src = VblankClock::instance().vrrClock() ? 2 : 1;
        lastGridSrc_ = src; logGridChange(src, perNs);
        return true;
    }
    lastGridSrc_ = -1;
#ifdef Q_OS_WIN
    static const LARGE_INTEGER freq = [] { LARGE_INTEGER f; QueryPerformanceFrequency(&f); return f; }();
    if (freq.QuadPart <= 0) return false;
    DWM_TIMING_INFO ti{};
    ti.cbSize = sizeof(ti);
    if (FAILED(DwmGetCompositionTimingInfo(nullptr, &ti)) || ti.qpcRefreshPeriod == 0 || ti.qpcVBlank == 0) return false;
    const long long fq = freq.QuadPart;
    const ULONGLONG q  = ti.qpcVBlank;   // MSVC の steady_clock（mono_now_ns）と同じ換算
    vbNs  = qint64((long long)(q / fq) * 1000000000LL + (long long)(q % fq) * 1000000000LL / fq);
    perNs = double(ti.qpcRefreshPeriod) * 1e9 / double(fq);
    const bool ok = perNs >= 3e6 && perNs <= 50e6;
    if (ok) lastGridSrc_ = 0;
    logGridChange(ok ? 0 : -1, ok ? perNs : 0);
    return ok;
#else
    Q_UNUSED(vbNs); Q_UNUSED(perNs);
    return false;
#endif
}

// vblank の格子の出どころか周期が変わったらログに出す（モニターの移動・リフレッシュの変更・VblankClock が測れなくなった）
void VideoEngine::logGridChange(int src, double perNs) const
{
    if (src == loggedGridSrc_ && (perNs <= 0 || std::abs(perNs - loggedGridPer_) < loggedGridPer_ * 0.02)) return;
    loggedGridSrc_ = src;
    loggedGridPer_ = perNs;
    RENDER_LOG << QString("[VideoEngine] vblank の時刻: %1、周期 %2ms（%3Hz）")
                          .arg(src == 2 ? "自分で刻む拍（VblankClock。VRR の間か、HMD に合わせている間）" : src == 1 ? "ウィンドウのモニター（VblankClock）" : src == 0 ? "DWM（メインのモニター）" : "取れない")
                          .arg(perNs / 1e6, 0, 'f', 3).arg(perNs > 0 ? 1e9 / perNs : 0.0, 0, 'f', 2);
}
