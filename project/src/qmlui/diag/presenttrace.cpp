#include "src/qmlui/diag/presenttrace.h"
#include "src/main/__global__.h"
#include "src/main/renderdebug.h"

#include "src/qmlui/present/d3d11framesync.h"

#include <QFile>
#include <QTextStream>
#include <QDebug>
#include <algorithm>
#include <cmath>

namespace {
constexpr size_t kMaxWaiting   = 64;   // 統計が来ないまま溜まったら古い方を「分からない」で書く
}

PresentTrace::PresentTrace()
{
    if (!RenderDebug::enabled()) return;
    const QString path = RenderDebug::csvPath("render_present.csv");
    file_ = std::make_unique<QFile>(path);
    if (!file_->open(QIODevice::WriteOnly | QIODevice::Truncate | QIODevice::Text)) {
        qWarning() << "[RenderDebug] Present ごとの記録を開けません:" << path;
        file_.reset();
        return;
    }
    out_ = std::make_unique<QTextStream>(file_.get());
    *out_ << "present_id,t_ms,new_frame,waited_slot,period_ms,tick_wake_ms,tick_recv_ms,draw_begin_ms,draw_submit_ms,"
             "present_ret_ms,gpu_start_ms,gpu_end_ms,shown_ms,late_vb,base_vb,cause,"
             "tick_post_ms,gui_busy,gui_busy_ms,gui_child,gui_child_ms,gui_other_ms,draw_sync_ms,ui_flushed,copy_gpu_ms\n";
    enabled_ = true;
    qDebug().noquote() << "[RenderDebug] Present ごとの記録:" << path;
}

PresentTrace::~PresentTrace()
{
    if (out_) out_->flush();
}

void PresentTrace::setSwapChain(DxgiSwapChain* sc)
{
    swapChain_ = sc;
    if (enabled_ && swapChain_) swapChain_->setCopyTiming(true);
}

// ---- 1 回の描画 ----

void PresentTrace::beginDraw(qint64 drawBeginNs, qint64 tickVbNs, qint64 tickRecvNs, qint64 tickPostNs,
                             const GuiActivity::Blame& gui, bool waitedSlot)
{
    if (!enabled_) return;
    if (drawing_) abandon();
    cur_ = Rec{};
    cur_.beginNs = drawBeginNs;
    cur_.tickVbNs = tickVbNs;
    cur_.tickRecvNs = tickRecvNs;
    cur_.tickPostNs = tickPostNs;
    cur_.gui = gui;
    cur_.uiFlushed = GuiActivity::takeUi();
    cur_.waitedSlot = waitedSlot;
    drawing_ = true;
}

void PresentTrace::noteSynced()
{
    if (enabled_ && drawing_) cur_.syncedNs = mono_now_ns();
}

void PresentTrace::endDraw(quint64 drawValue)
{
    if (!enabled_ || !drawing_) return;
    cur_.drawValue = drawValue;
    cur_.submitNs = mono_now_ns();
}

void PresentTrace::presented(unsigned presentId, qint64 retNs, bool newFrame)
{
    if (!enabled_ || !drawing_) return;
    drawing_ = false;
    cur_.presentId = presentId;
    cur_.retNs = retNs;
    cur_.newFrame = newFrame;
    cur_.presentedOk = true;
    waiting_.push_back(cur_);
    cur_ = Rec{};
}

void PresentTrace::abandon()
{
    if (!enabled_ || !drawing_) return;
    drawing_ = false;
    cur_ = Rec{};
}

// ---- 画面に出た present を突き合わせる ----

// 実際の vblank の周期: 統計の（番号, 時刻）の組を 1 秒以上離して比べる
void PresentTrace::notePeriod(const DxgiSwapChain::Stats& s)
{
    if (s.shownQpcNs <= 0) return;
    if (vbRefNs_ == 0) { vbRefNs_ = s.shownQpcNs; vbRefIdx_ = s.shownVblank; return; }
    const qint64 dt = s.shownQpcNs - vbRefNs_;
    const int    dn = int(s.shownVblank - vbRefIdx_);
    if (dn <= 0 || dt <= 0) { vbRefNs_ = s.shownQpcNs; vbRefIdx_ = s.shownVblank; return; }
    if (dt < 1000000000LL) return;
    periodNs_ = double(dt) / dn;
    vbRefNs_ = s.shownQpcNs;
    vbRefIdx_ = s.shownVblank;
}

void PresentTrace::noteStats(const DxgiSwapChain::Stats& s)
{
    if (!enabled_) return;
    if (s.valid && s.shownPresent != 0) {
        notePeriod(s);
        for (Rec& r : waiting_) {
            if (r.shownQpcNs != 0) continue;
            if (r.presentId == s.shownPresent) { r.shownQpcNs = s.shownQpcNs; r.shownVblank = s.shownVblank; }
            else if (int(r.presentId - s.shownPresent) < 0) r.shownQpcNs = -1;   // 統計に出ないまま次の present が出た
        }
    }
    flushResolved();
}

// GPU の時刻: 描画が終わった時刻（D3D11FrameSync の終わりを待つスレッドが見た時刻）と、そこから描画の GPU の時間を引いた始まり
void PresentTrace::flushResolved()
{
    while (!waiting_.empty()) {
        Rec& r = waiting_.front();
        const bool giveUp = waiting_.size() > kMaxWaiting;
        if (r.shownQpcNs == 0 && !giveUp) break;
        double gpuMs = -1;
        qint64 doneNs = 0;
        const bool timed = sync_ && r.drawValue && sync_->drawTimes(r.drawValue, gpuMs, doneNs);
        if (!timed && r.drawValue && !giveUp) break;   // まだ描画が終わっていない
        if (timed) {
            r.gpuEndNs = doneNs;
            r.gpuStartNs = gpuMs >= 0 ? doneNs - qint64(gpuMs * 1e6) : -1;
        }
        // コピーは描画の後・Present の前に積んである。画面に出たならたいてい読める（読めなければ -1）
        if (swapChain_ && swapChain_->copyGpuMs(r.presentId, r.copyMs)) {
            copySumMs_ += r.copyMs;
            copyMaxMs_ = std::max(copyMaxMs_, r.copyMs);
            ++copyN_;
        }
        write(r);
        waiting_.pop_front();
    }
}

void PresentTrace::write(const Rec& r)
{
    // その描画を起こした vblank（実際の時刻）と締め切り（次の vblank）。周期か拍が分からなければ比べない
    const double per = periodNs_;
    const bool   byTick = r.tickVbNs > 0 && per > 0 && vbRefNs_ > 0;
    qint64 vb0 = 0;
    // 拍の時刻は WaitForVBlank から戻った直後（vblank の少し後）なので、一番近い実際の vblank をその拍の vblank とする
    //   （切り捨てにすると、戻るのが統計の時刻よりわずかに早く見えたときに 1 つ前の vblank を取り、全部 1 vblank 遅れに見える）
    if (byTick) vb0 = vbRefNs_ + qint64(std::llround(double(r.tickVbNs - vbRefNs_) / per) * per);
    const qint64 deadline = vb0 + qint64(per);
    auto rel = [&](qint64 t) { return (byTick && t > 0) ? (t - vb0) / 1e6 : -1.0; };
    long long lateVb = -1;
    int base = -1, cause = -1;
    if (byTick && r.shownQpcNs > 0) {
        lateVb = std::llround(double(r.shownQpcNs - deadline) / per);
        if (r.newFrame) {
            recentLate_.push_back(int(lateVb));
            if (int(recentLate_.size()) > kBaseWindow) recentLate_.pop_front();
        }
        base = baseLate();
        if (base < 0 || lateVb <= base) cause = 0;
        else if (r.retNs > deadline) cause = 1;                         // A 描き始めが遅い（CPU が締め切りまでに Present を返せなかった）
        else if (r.gpuEndNs > 0 && r.gpuEndNs > deadline) cause = 2;    // B GPU の描画が締め切りの後に終わった
        else if (r.gpuEndNs > 0) cause = 3;                             // C 描画は間に合ったのに、その vblank に出なかった
    }
    if (r.newFrame && byTick && r.shownQpcNs > 0) {
        if (cause == 0) ++framesOk_;
        else if (cause == 1) { ++lateA_; if (r.waitedSlot) ++lateAslot_; }
        else if (cause == 2) ++lateB_;
        else if (cause == 3) ++lateC_;
    }
    if (!out_) return;
    auto num = [](double v) { return QString::number(v, 'f', 3); };
    *out_ << r.presentId << ',' << num((byTick ? vb0 : r.beginNs) / 1e6) << ','
          << (r.newFrame ? 1 : 0) << ',' << (r.waitedSlot ? 1 : 0) << ',' << num(per > 0 ? per / 1e6 : -1.0) << ','
          << num(rel(r.tickVbNs)) << ',' << num(rel(r.tickRecvNs)) << ',' << num(rel(r.beginNs)) << ','
          << num(rel(r.submitNs)) << ',' << num(rel(r.retNs)) << ','
          << num(rel(r.gpuStartNs)) << ',' << num(rel(r.gpuEndNs)) << ',' << num(rel(r.shownQpcNs)) << ','
          << lateVb << ',' << base << ',' << cause << ','
          << num(rel(r.tickPostNs)) << ',' << (r.gui.top ? r.gui.top : "-") << ',' << num(r.gui.topMs) << ','
          << (r.gui.child ? r.gui.child : "-") << ',' << num(r.gui.childMs) << ',' << num(r.gui.otherMs) << ','
          << num(rel(r.syncedNs)) << ',' << r.uiFlushed << ',' << num(r.copyMs) << '\n';
    if (++lines_ % 240 == 0) out_->flush();
}

int PresentTrace::baseLate() const
{
    int count[8] = {};
    for (int v : recentLate_) if (v >= 0 && v < 8) ++count[v];
    int best = -1;
    for (int v = 0; v < 8; ++v) if (count[v] > 0 && (best < 0 || count[v] > count[best])) best = v;
    return best;
}

QString PresentTrace::takeSummary()
{
    if (!enabled_) return {};
    const int late = lateA_ + lateB_ + lateC_;
    const int base = baseLate();
    QString s = QString("基準どおりに出た映像のコマ %1（基準: 締め切りの %7 vblank 後に画面に出る）・遅れた %2（A 描き始めが遅い %3"
                              "（うち前の Present の空き待ち %4）・B GPU の描画が締め切りを越えた %5・C 描画は締め切り前に終わったが遅れた %6）")
                      .arg(framesOk_).arg(late).arg(lateA_).arg(lateAslot_).arg(lateB_).arg(lateC_).arg(base);
    framesOk_ = lateA_ = lateAslot_ = lateB_ = lateC_ = 0;
    if (copyN_ > 0) {
        s += QString("。canvas のコピー（GPU）平均 %1 ms・最大 %2 ms（%3 回）")
                 .arg(copySumMs_ / copyN_, 0, 'f', 3).arg(copyMaxMs_, 0, 'f', 3).arg(copyN_);
    }
    copySumMs_ = copyMaxMs_ = 0;
    copyN_ = 0;
    return s;
}
