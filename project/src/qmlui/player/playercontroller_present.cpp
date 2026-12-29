// PlayerController のうち、コマを受け取って画面に出す所（表示のペース・表示の間隔・デコードの上限・UI の通知。docs/RENDER_CORE.md）
#include "src/qmlui/player/playercontroller.h"
#include "src/main/renderdebug.h"
#include "src/main/fps_thread.h"
#include "src/videoprocess/decode_thread.h"
#include "src/qmlui/engine/videoengine.h"
#include "src/qmlui/diag/guiactivity.h"

#include <QDebug>
#include <algorithm>
#include <cmath>

namespace {
// 表示の間隔（presentEveryVblanks / notePresentMiss）
constexpr qint64 kLowerWaitMinNs   = 1000000000LL;    // 下げるまで待つ長さ（下げてすぐ上げた後。初めは待たない）
constexpr qint64 kLowerWaitMaxNs   = 16000000000LL;   // 同（最大）
// 通常のペース（tryPresent）: 出す vblank を 1 つずらすのを、理想の時刻から半周期ではなく「半周期 ＋ この割合」離れるまで待つ
constexpr double kPhaseHold        = 0.15;            // vblank の周期に対する割合
}

// ==============================================================
// コマの受け取りと表示（decode_view → tryPresent → upload → replyDecode）
// ==============================================================

void PlayerController::decode_view(VideoFrame Frame, bool pause, bool reverse)
{
    GuiActivity::Scope gui("decode_view");
    Frame.t_recv_ns = mono_now_ns();   // 表示の計測: GUI が受け取った時刻
    const bool playingBefore = playing();
    const bool reverseBefore = reverse_flag;
    pause_flag   = pause;
    reverse_flag = reverse;

    // 範囲つまみで押し出した後は、実際に出たコマを確定位置にする（軽いシークは狙いとずれることがある）
    if (range_pushed_play_ && Frame.FrameNo >= range_start_ && Frame.FrameNo <= range_end_)
        pushed_frame_ = Frame.FrameNo;

    // 高精度シークの目標に着いたら表示の保持を外す
    if (seek_hold_ && Frame.FrameNo == seek_target_)
        clearSeekHold();

    if (!run_decode_thread) { FrameNo = Frame.FrameNo; return; }

    // 開いた直後の準備: 最初のコマが届いた（表示はこの後のいつもの経路で。再生は tryFinishPreparing が始める）
    if (preparing_ && !prepFirstFrame_) {
        prepFirstFrame_ = true;
        prepFirstFrameNs_ = mono_now_ns();
    }

    // コマ送りでも 1 枚だけ pause=false のコマが来るので、数枚続いたら再生中とみなす（止まる側はすぐ）
    const bool activeBefore = render_active_;
    if (pause_flag || !play_intent_ || seek_hold_) {
        steady_play_frames_ = 0;
        render_active_ = false;
    } else if (steady_play_frames_ < kSteadyPlayFrames) {
        if (++steady_play_frames_ >= kSteadyPlayFrames) render_active_ = true;
    }

    if (playingBefore != playing() || reverseBefore != reverse_flag || activeBefore != render_active_)
        emit stateChanged();

    // 表示の計測: 安定して順方向に再生している間だけ表示間隔を数える（性能 HUD の frozen と同じ条件）
    if (engine_) {
        engine_->setPlaying(render_active_);
        engine_->setSteadyPlayback(render_active_ && !reverse_flag);
    }

    // ---- 表示のペース: 安定した順方向の通常再生は待ち行列へ（裏が空いたら tryPresent が次のコマを裏に描く）----
    if (updatePacing()) {
        // リフレッシュより速い再生: vblank ごとにデータが揃った一番新しいコマを出し、古いコマは捨てて返事をする（RENDER_CORE.md 2.3）。
        // デコーダが送らずに捨てたコマもデコードの速さと捨てた数に入れる
        capArrivals_ += 1 + Frame.decode_skipped;             // デコードの速さ（notePresentedForCap）
        ++sumArrived_;                                        // 10 秒のまとめ（notePacingSummary）
        sumDecSkipped_ += Frame.decode_skipped;
        if (decodeCapFps_ > 0 && !capApplied_) applyDecodeCap();   // 一時停止・シークの明け: 覚えた上限を戻す
        Frame.paced_dropped = uint8_t(std::min<int>(Frame.decode_skipped, 255));
        if (overRefresh_) {
            // 待ち行列は揃った一番新しいコマとそれより新しい未着のコマ（最大 3 枚）。古いコマは pruneOverRefreshQueue が捨てる
            presentQueue_.push_back(Frame);
            pruneOverRefreshQueue();
            tryPresent();   // 終わりに syncDecodeSkip
            return;
        }
        if (presentQueue_.size() >= 2) {
            // デコードの先行は 2 枚までなので来ないはず。来たら古い方を捨てる（返事は次のデコードを促さない）
            qWarning() << "[PlayerController] 表示の待ち行列があふれた。古いコマを捨てる FrameNo =" << presentQueue_.front().FrameNo;
            presentQueue_.pop_front();
            replyDecode(false);
        }
        presentQueue_.push_back(Frame);
        tryPresent();   // 終わりに syncDecodeSkip
        return;
    }
    syncDecodeSkip();
    // 待ち行列を使わない経路へ移るときは空ける。一時停止なら待っていた最後のコマを出しておく
    flushPresentQueue(pause_flag && encode_state == STATE_NOT_ENCODE);

    // 1 表示フレームにつき 1 本だけ接続する（リング追い越し防止）
    connect(this, &PlayerController::decode_please, decodestream,
            &decode_thread::receve_decode_flag, Qt::SingleShotConnection);

    showFrame(Frame);

    // engine へ渡して処理・描画。一時停止中は再描画だけ（フィルタ変更・画像保存用）。すぐ出す（出してよい時刻なし）
    engine_->setNextRelease(0);
    if (!pause_flag && encode_state != STATE_ENCODE_READY) {
        engine_->upload(Frame);
    } else if (encode_state == STATE_NOT_ENCODE) {
        engine_->rerender(Frame);
    }

    if (encode_state != STATE_ENCODE_READY)
        emit decode_please();
}

bool PlayerController::frameDataReady(const VideoFrame& f)
{
    if (!f.decode_ready) return true;
    const cudaError_t e = cudaEventQuery(f.decode_ready);
    if (e == cudaSuccess) return true;
    if (e != cudaErrorNotReady) { cudaGetLastError(); return true; }   // 調べられない: 待たずに出す（upload が GPU で待つ）
    return false;
}

// データが揃った一番新しいコマより古いコマを捨てて返事をする。揃ったコマが無ければ何も捨てない
void PlayerController::pruneOverRefreshQueue()
{
    int r = -1;
    for (int i = int(presentQueue_.size()) - 1; i >= 0; --i)
        if (frameDataReady(presentQueue_[size_t(i)])) { r = i; break; }
    auto dropFront = [this] {
        const VideoFrame old = presentQueue_.front();
        presentQueue_.pop_front();
        replyDecode(false);   // 次のデコードは促さない（刻みに任せる）
        if (!presentQueue_.empty()) {
            const int d = presentQueue_.front().paced_dropped + 1 + old.paced_dropped;
            presentQueue_.front().paced_dropped = uint8_t(std::min(d, 255));
        }
    };
    for (int i = 0; i < r; ++i) dropFront();
    while (presentQueue_.size() > 3) dropFront();   // 来ないはず（デコーダの先行は 3 枚まで）
}

// 裏が空いていれば、待ち行列から次に出すコマを選んで裏に描く（RENDER_CORE.md 2）。
//   force: 裏が空かないまま 100ms（最小化など）。まだ出ていないコマを上書きして進める
void PlayerController::tryPresent(bool force)
{
    GuiActivity::Scope gui("tryPresent");
    struct SkipSync { PlayerController* p; ~SkipSync() { p->syncDecodeSkip(); } } skipSync{this};   // 待ち行列が変わる
    if (presentQueue_.empty() || !engine_ || !run_decode_thread) {
        presentTimer_.stop(); readyPollTimer_.stop();
        return;
    }
    // HMD の拍で作っている間は、拍の瞬間（uploadBeforeDraw）にだけ積む。コマが届いたときにも積むと、できあがる時刻が HMD の描画と重なり、
    //   同じコマを 2 回描いたり、1 コマ飛ばしたりする（RENDER_CORE.md 10.3）
    if (engine_->hmdPaced() && !engine_->uploadingFirst() && !force) return;
    // HMD で見ている間は、画面に出ていない処理済みのコマを上書きして進める（窓を最小化していても HMD は止まらない）
    if (!engine_->backFree() && !force && !engine_->uploadingFirst()) {
        if (!presentTimer_.isActive()) presentTimer_.start();
        return;
    }
    presentTimer_.stop();

    // データが揃ったコマだけを裏に描く。揃っていなければ待つ（1ms おきに見直す。RENDER_CORE.md 7.2）
    if (overRefresh_) pruneOverRefreshQueue();
    if (presentQueue_.empty()) return;
    if (!force && !frameDataReady(presentQueue_.front())) {
        if (!readyPollTimer_.isActive()) readyPollTimer_.start();
        return;
    }
    readyPollTimer_.stop();

    const qint64 now = mono_now_ns();
    qint64 vb = 0; double per = 0;
    if (!engine_->vblankGrid(vb, per)) {
        // vblank の時刻が取れない: すぐ出す
        engine_->setHeartbeat(false);
        const VideoFrame f = presentQueue_.front();
        presentQueue_.pop_front();
        showFrame(f);
        engine_->setNextRelease(0);
        engine_->upload(f);
        replyDecode();
        lastTargetGen_ = 0; pickAnchorNs_ = 0; plannedGen_ = 0;
        return;
    }
    (void)vb;   // 位置は使わない（周期だけ）
    const qint64 iper = qint64(per);
    engine_->setHeartbeat(true);   // 拍: 描くのを vblank の拍で必要なときだけにする（VideoEngine::setHeartbeat）
    // 何回目の sync で表に入れるか（G）で決める。sync g で入ったコマは次の vblank に出る（RENDER_CORE.md 2.1）
    const quint64 g0 = engine_->syncGen();
    const qint64  s0 = engine_->lastSyncNs() > 0 ? engine_->lastSyncNs() : now;
    auto syncAt = [&](quint64 g) { return s0 + qint64(double(qint64(g) - qint64(g0)) * per); };   // sync g の時刻（見込み）
    auto shownAt = [&](quint64 g) { return syncAt(g) + iper; };                                    // sync g で入ったコマが出る時刻
    // 今から処理して間に合う一番早い sync（処理に要る時間 = readySpanMs の後）
    const double spanMs = engine_->readySpanMs();
    const qint64 latencyNs = spanMs > 0 ? qint64(spanMs * 1e6) : qint64(engine_->uploadCpuMs() * 1e6) + 500000;
    quint64 gMin = g0 + quint64(std::max<qint64>(1, qint64(std::ceil(double(now + latencyNs - s0) / per))));
    // 待っていた sync（plannedGen_）がまだ来ていなければそのまま使う（知らせが少し遅れて 1 vblank ずれるのを防ぐ）
    if (plannedGen_ > 0 && plannedGen_ < gMin && syncAt(plannedGen_) > now) gMin = plannedGen_;
    plannedGen_ = 0;

    // 何 vblank ごとに出すか（1 コマの GPU の仕事から。重い処理で 1 周期に収まらないとき、毎回同じ間隔で出す）
    const int everyN = presentEveryVblanks(per, now);
    quint64 G = 0;
    qint64 due = 0;   // このコマの理想の時刻（HMD 用。0 = すぐ）
    int dropped = 0;
    auto slipNs = [this](const VideoFrame& fr) { return qint64(double(fr.pts_slip) * double(pacedFrameDurNs_)); };   // 素材の間隔のずれ
    if (overRefresh_) {
        // リフレッシュより速い再生: 前の sync の N 回後（間に合わなければ一番早い sync）に一番新しいコマを入れる
        G = gMin;
        if (lastTargetGen_ > 0) G = std::max(G, lastTargetGen_ + quint64(everyN));
        dropped = presentQueue_.front().paced_dropped;   // 先頭 = 揃った一番新しいコマ（pruneOverRefreshQueue）
    } else {
        if (nextIdealNs_ == 0) {
            // 起点 = 届いた時刻 ＋ 遅延（1 コマ、25ms か 2 コマの短い方以上）。揃うのを待ったならその分後ろへ
            const qint64 recv = presentQueue_.front().t_recv_ns > 0 ? presentQueue_.front().t_recv_ns : now;
            nextIdealNs_ = std::max(now, recv + std::max<qint64>(pacedFrameDurNs_, std::min<qint64>(25000000, 2 * pacedFrameDurNs_)));
            presentQueue_.front().pts_slip = 0;   // 前のコマが無いので、間隔のずれも無い
        }
        // 素材のコマの抜け: 空いている分だけ出す時刻を遅らせる（前のコマが画面に残る）
        qint64 ideal = nextIdealNs_ + slipNs(presentQueue_.front());
        // 理想の時刻に一番近い sync。ただし前の sync の N 回後以降、かつ間に合う一番早い sync 以降（遅れたら追いつく）
        const qint64 k = std::llround(double(ideal - s0) / per) - 1;   // shownAt(g0 + k) が理想の時刻に一番近い
        G = quint64(std::max<qint64>(qint64(g0) + k, 1));
        // 1 コマがほぼ vblank の整数倍（60fps を 59.94Hz、30fps を 60Hz など）なら、いつもの間隔を kPhaseHold の分だけ粘る。
        // ちょうど半周期の所では、vblank の時刻のわずかな揺れで「1 コマ捨てる」と「1 回待つ」を繰り返すため（RENDER_CORE.md 2）
        // 間隔が一定でない素材では、直前のコマからの実際の間隔で見る（pts の 1ms の丸めの分だけ広く許す）
        auto beatOf = [&](qint64 ns) {   // vblank の何倍か（整数倍から離れていれば 0）
            const double ratio = double(ns) / per;
            const int    b     = int(std::lround(ratio));
            return b >= 1 && std::abs(ratio - b) < (ns == pacedFrameDurNs_ ? 0.02 : 0.07) ? b : 0;
        };
        const int beat = beatOf(pacedFrameDurNs_ + slipNs(presentQueue_.front()));
        if (beat > 0 && lastTargetGen_ > 0) {
            const quint64 usual = lastTargetGen_ + quint64(beat);
            if (std::abs(double(ideal - shownAt(usual))) <= per * (0.5 + kPhaseHold)) G = usual;
        }
        if (lastTargetGen_ > 0 && G < lastTargetGen_ + quint64(everyN)) G = lastTargetGen_ + quint64(everyN);
        if (G < gMin) G = gMin;
        // 次のコマも揃っているときだけ捨てる。捨てたコマの返事は次のデコードを促さない
        auto nextIsDue = [&] {
            const qint64 step = pacedFrameDurNs_ + slipNs(presentQueue_[1]);
            return ideal + step <= shownAt(G) + qint64(per * (beatOf(step) == 1 ? 0.5 - kPhaseHold : 0.5));
        };
        while (presentQueue_.size() >= 2 && nextIsDue() && frameDataReady(presentQueue_[1])) {
            presentQueue_.pop_front();
            replyDecode(false);
            nextIdealNs_ = ideal + pacedFrameDurNs_;
            ideal = nextIdealNs_ + slipNs(presentQueue_.front());
            ++dropped;
        }
        due = ideal;
    }
    // G が一番早い sync より後なら、この vblank の描画を積むまで待つ（vblankDrawIssued で戻る）。
    // 描画の後ろに処理を積むことで、描画が処理を待って vblank に遅れない。描画が終わるまで（drawPending）も待つ（RENDER_CORE.md 2.2）
    // HMD で見ている間は 1 vblank 先の分まで積む（処理が 1 周期を少し超えるコマが混ざっても、毎 vblank 1 コマを流し続ける）
    const quint64 ahead = engine_->uploadingFirst() ? 1 : 0;
    if (!force && (G > gMin + ahead || engine_->drawPending())) {
        plannedGen_ = G;
        return;
    }

    VideoFrame f = presentQueue_.front();
    presentQueue_.pop_front();
    // 入れてよい sync = G（それより前の sync では入れ替えない）。時刻（sync G の半周期前）は CSV と保険のタイマーにだけ使う
    const qint64 release = syncAt(G) - iper / 2;
    f.paced          = 1;
    f.t_wake_plan_ns = release;
    f.t_wake_ns      = now;
    f.pend_waits     = uint8_t(force ? 1 : 0);
    f.paced_dropped  = uint8_t(std::min(dropped, 255));
    showFrame(f);
    engine_->setNextRelease(release);
    engine_->setNextReleaseGen(G);
    engine_->setNextDue(due);
    engine_->upload(f);
    // リフレッシュより速い再生は次のデコードを促さない（刻みに任せる。促すと再生速度より速くデコードしてしまう）
    replyDecode(!overRefresh_);
    lastTargetGen_    = G;
    pickAnchorNs_     = engine_->uploadingFirst() ? now : syncAt(G) - latencyNs;   // コマを選ぶ時刻の格子（デコーダが出ないコマを捨てる見込み。syncDecodeSkip）

    // 次のコマの理想の時刻。遅れても起点は取り直さず、理想を過ぎたコマを捨てて追いつく（0.25 秒以上遅れたら取り直す）
    if (!overRefresh_) {
        nextIdealNs_ += slipNs(f) + pacedFrameDurNs_;
        if (nextIdealNs_ < now - std::max<qint64>(250000000, 4 * pacedFrameDurNs_)) nextIdealNs_ = 0;
    }
}

void PlayerController::showFrame(const VideoFrame& f)
{
    FrameNo = f.FrameNo;
    slider_No = f.FrameNo;
    // エンコード中は後ろの画面を更新しない（シーングラフの描き直しが NVENC と GPU を取り合う）。終わったらまとめて通知
    if (encode_state != STATE_ENCODING)
        emit frameChanged();
}

void PlayerController::replyDecode(bool kick)
{
    // decode_please（SingleShotConnection）は張った接続が全部動くので使わず、1 枚ごとに直接返す
    if (!decodestream) return;
    QMetaObject::invokeMethod(decodestream, "receve_decode_flag", Qt::QueuedConnection);
    // 表示のペースの最中は返事のたびに次のデコードも促す（刻みが 2 回重なると 1 回分消えて再生が遅れるため。RENDER_CORE.md 2.4）
    if (kick)
        QMetaObject::invokeMethod(decodestream, "processFrame", Qt::QueuedConnection);
}

void PlayerController::flushPresentQueue(bool showNewest)
{
    presentTimer_.stop();
    readyPollTimer_.stop();
    // 表示のペースを抜ける（一時停止・シーク・逆再生・エンコードなど）: 刻みの上限を外す（覚えた値は残し、再生に戻ったら使う）
    if (capApplied_ && fpsstream) {
        fpsstream->change_speed(VideoInfo.fps * g_AppSettings.video_speed_ratio);
        capApplied_ = false;
    }
    capWinStartNs_ = 0;
    if (engine_) engine_->setHeartbeat(false);   // 拍をやめる（止めていた UI の更新を描く）
    nextIdealNs_ = 0;
    lastTargetGen_ = 0; pickAnchorNs_ = 0; plannedGen_ = 0;
    if (presentQueue_.empty()) { syncDecodeSkip(); flushDeferredUi(); return; }
    if (showNewest && engine_ && run_decode_thread) {
        const VideoFrame f = presentQueue_.back();
        showFrame(f);
        engine_->setNextRelease(0);   // すぐ出す（まだ出ていない裏のコマは上書きする）
        engine_->upload(f);
    }
    for (size_t i = 0; i < presentQueue_.size(); ++i) replyDecode(false);   // 待ち行列を使わない経路へ移るので刻みに戻す
    presentQueue_.clear();
    syncDecodeSkip();
    flushDeferredUi();
}

// ==============================================================
// 表示のペース（vblank に合わせて出す。docs/RENDER_CORE.md 2）
// ==============================================================

// 表示のペースを使うか（使い方が変わったらログに出す）
bool PlayerController::updatePacing()
{
    const char* why = "";
    if (engine_) {
        const bool steady = render_active_ && play_intent_ && !pause_flag && !reverse_flag && !seek_hold_ && encode_state == STATE_NOT_ENCODE;
        engine_->chooseHmdClock(steady ? VideoInfo.fps * (speed() > 0 ? speed() : 1.0) : 0);
    }
    const bool on = updatePacingInner(why);
    const int mode = on ? (overRefresh_ ? 2 : 1) : 0;
    if (mode != pacingLogMode_ || (on && pacedFrameDurNs_ != pacingLogDurNs_)) {
        const double target = VideoInfo.fps * (speed() > 0 ? speed() : 1.0);
        qint64 vb = 0; double per = 0;
        const double hz = engine_ && engine_->vblankGrid(vb, per) && per > 0 ? 1e9 / per : 0;
        if (on)
            RENDER_LOG << QString("[pacing] %1: 目標 %2fps（上限 %3）、1 コマ %4ms、リフレッシュ %5Hz")
                                  .arg(mode == 2 ? QString("出せる速さより速い再生（%1 vblank ごとに一番新しいコマを出す。出ないコマはデコーダが捨てる）").arg(presentEveryN_)
                                                : QString("通常のペース（理想の時刻）"))
                                  .arg(target, 0, 'f', 2).arg(decodeCapFps_ > 0 ? QString::number(decodeCapFps_, 'f', 1) : QString("なし"))
                                  .arg(pacedFrameDurNs_ / 1e6, 0, 'f', 3).arg(hz, 0, 'f', 2);
        else if (pacingLogMode_ > 0)
            RENDER_LOG << QString("[pacing] 表示のペースを使わない: %1").arg(QString::fromUtf8(why));
        pacingLogMode_  = mode;
        pacingLogDurNs_ = on ? pacedFrameDurNs_ : 0;
    }
    if (on && engine_) engine_->setPacingDiag(VideoInfo.fps * (speed() > 0 ? speed() : 1.0), decodeCapFps_, overRefresh_);
    if (!on && engine_) engine_->setPacingDiag(0, 0, false);
    pacingOn_ = on;
    syncDecodeSkip();
    return on;
}

bool PlayerController::updatePacingInner(const char*& why)
{
    if (pacingEnv_ < 0) {
        bool ok = false;
        const int v = qEnvironmentVariableIntValue("CUDA_VIEWER_PACING", &ok);
        pacingEnv_ = ok ? (v != 0 ? 1 : 0) : 1;
        if (!pacingEnv_) RENDER_LOG << "[PlayerController] 表示のペースを使わない（CUDA_VIEWER_PACING=0）";
    }
    if (!pacingEnv_ || !engine_) { why = "CUDA_VIEWER_PACING=0"; return false; }
    if (!g_vsync_paced) { why = "vsync オフ・高速（ドライバ）"; return false; }   // 届いたらすぐ描く
    if (pause_flag)                          { why = "一時停止";   return false; }
    if (reverse_flag)                        { why = "逆再生";     return false; }
    if (encode_state != STATE_NOT_ENCODE)    { why = "エンコード"; return false; }
    if (!play_intent_ || seek_hold_)         { why = "シーク・コマ送り"; return false; }
    if (!render_active_)                     { why = "再生の立ち上がり"; return false; }
    const double target = VideoInfo.fps * (speed() > 0 ? speed() : 1.0);
    if (target <= 0) { why = "fps 不明"; return false; }
    qint64 vb = 0; double per = 0;
    if (!engine_->vblankGrid(vb, per)) { why = "vblank の時刻が取れない"; return false; }
    // 選んだ再生速度が変わったら（または別のファイル）、デコードの上限を取り直す（setSpeed が刻みを新しい速さにしている）
    const qint64 targetDur = qint64(1e9 / target);
    if (targetDur != capTargetDurNs_) {
        capTargetDurNs_ = targetDur;
        resetDecodeCap();
    }
    // 1 コマの長さ: デコードの上限が掛かっていればその速さで
    const double fps = decodeCapFps_ > 0 ? std::min(target, decodeCapFps_) : target;
    const qint64 dur = qint64(1e9 / fps);
    // リフレッシュより速い再生か: 1 コマが出せる間隔（vblank × presentEveryN_）の 0.95 倍より短い
    const bool over = dur < qint64(per * presentEveryN_ * 0.95);
    overRefresh_ = over;
    if (dur != pacedFrameDurNs_) {               // 再生速度（またはデコードの上限）が変わったら起点を取り直す
        pacedFrameDurNs_ = dur;
        nextIdealNs_ = 0;
    }
    return true;
}

void PlayerController::syncDecodeSkip()
{
    const bool active = pacingOn_ && overRefresh_ && g_vsync_paced && run_decode_thread;
    if (active && engine_) {
        qint64 vb = 0; double per = 0;
        if (engine_->vblankGrid(vb, per) && per > 0) {
            // 出すコマを選ぶ時刻の格子（最後に選んだ時刻。まだなら vblank）
            g_vblank_anchor_ns.store(pickAnchorNs_ > 0 ? pickAnchorNs_ : vb, std::memory_order_release);
            g_vblank_period_ns.store(int64_t(per * presentEveryN_), std::memory_order_release);   // 出す間隔（表示の間隔の分）
        }
    }
    // 出せる速さより速い再生では、出ないコマをデコーダが送らずに捨てる（can_skip_for_display。RENDER_CORE.md 2.3）
    g_display_back_busy.store(active, std::memory_order_release);
    g_decode_skip_active.store(active, std::memory_order_release);
    g_pts_paced.store(pacingOn_ && !overRefresh_, std::memory_order_release);
}

// ==============================================================
// 表示の間隔（何 vblank ごとに出すか。docs/RENDER_CORE.md 3）
// ==============================================================

int PlayerController::presentEveryVblanks(double perNs, qint64 now)
{
    const double conv = engine_ ? engine_->gpuWorkMs() : -1.0;
    const double expand = std::max(0.0, expandMs_.percentile(0.9, 8));   // 圧縮転送でなければ 0（ログだけ）
    const double draw = engine_ ? std::max(0.0, engine_->renderGpuMs()) : 0.0;
    const double cycUp  = engine_ ? engine_->frameCycleMs(0.9) : -1.0;    // 上げる: 9 割の値（ほかの測り値と同じ）
    const double cycMax = engine_ ? engine_->frameCycleRecentMaxMs() : -1.0;   // 下げる: 直近 16 枚の最大
    const double perMs = perNs / 1e6;
    // 上限は置かない（1 コマに要る時間は 200ms で頭打ち）
    auto vblanksFor = [&](double ms) { return (ms > 0 && perMs > 0) ? (std::max)(1, int(std::ceil(ms / perMs))) : 1; };
    int needUp, needDown;
    QString measured;
    if (cycUp > 0 && cycMax > 0) {
        needUp   = vblanksFor(cycUp);
        needDown = vblanksFor(cycMax);
        measured = QString("1 コマに要る時間 %1ms（最大 %2ms）・変換と処理 %3ms・描画 %4ms")
                   .arg(cycUp, 0, 'f', 2).arg(cycMax, 0, 'f', 2).arg(conv, 0, 'f', 2).arg(draw, 0, 'f', 2);
    } else {
        // 測れるまで（下では上げるだけに使う）: 1 コマの GPU の仕事 ＋ 描画（展開は数えない: デコーダが測る値は別 GPU の圧縮の終わりを待つ時間を含む）
        needUp = needDown = conv > 0 ? vblanksFor(conv + draw) : 1;
        measured = QString("まだ 1 コマに要る時間が測れていない。変換と処理 %1ms・描画 %2ms（展開 %3ms は数えない）")
                   .arg(conv, 0, 'f', 2).arg(draw, 0, 'f', 2).arg(expand, 0, 'f', 2);
    }
    // 下げた後、待った長さだけ上げずに済んだ: 境目ではなかったので待つ長さを初めに戻す
    if (presentLoweredAtNs_ > 0 && now - presentLoweredAtNs_ >= std::max(presentLowerWaitNs_, kLowerWaitMinNs)) {
        presentLowerWaitNs_ = 0;
        presentLoweredAtNs_ = 0;
    }
    const int n = presentEveryN_;
    if (engine_ && engine_->hmdWatching()) {
        // HMD で見ている間: 処理を続けて流すので、1 コマの GPU の仕事（中央値。順番待ちを含まない）だけで決める。1 周期を少し超えるだけなら
        //   間隔を広げない（17.5 ms でも毎秒 47 コマ流れる。広げると 30 に落ちる。RENDER_CORE.md 10）
        const double work = engine_->gpuWorkMedianMs();
        if (work <= 0 || perMs <= 0) return n;
        const int up = (std::max)(1, int(std::ceil(work / perMs - 0.4))), down = (std::max)(1, int(std::ceil(work / perMs - 0.3)));
        if (up > n) {
            noteIntervalRaise(now);
            setPresentInterval(up, QString("HMD: 変換と処理 中央値 %1ms").arg(work, 0, 'f', 2), false);
        } else if (down < n) {
            if (presentLowerSinceNs_ == 0) presentLowerSinceNs_ = now;
            else if (now - presentLowerSinceNs_ >= (std::max)(presentLowerWaitNs_ / 8, kLowerWaitMinNs / 2)) {
                setPresentInterval(down, QString("HMD: 変換と処理 中央値 %1ms").arg(work, 0, 'f', 2), false);
                presentLoweredAtNs_ = now;
            }
        } else presentLowerSinceNs_ = 0;
        return presentEveryN_;
    }
    // 1 コマの GPU の仕事 ＋ 描画: 順番待ちを含まない（GPU で動いていた時間だけ）ので、要る間隔の下限
    const double convMed = engine_ ? engine_->gpuWorkMedianMs() : -1.0;
    const int floorN = convMed > 0 ? vblanksFor(convMed + draw) : 1;
    if (needUp > n) {
        // 上げる先: 1 つ上か下限の大きい方。上げた先で測り直し、まだ足りなければもう 1 つ上げる
        noteIntervalRaise(now);
        setPresentInterval(std::max(n + 1, floorN), measured, true);
        workChanged_ = false;
    } else if (cycUp <= 0 || cycMax <= 0) {
        // まだ測れていない（ファイルを開いた直後・間隔を変えた直後）: 下限より小さければ上げるだけ（下げるのは測ってから）
        if (floorN > n) {
            noteIntervalRaise(now);
            setPresentInterval(floorN, measured, true);
        }
        presentLowerSinceNs_ = 0;
    } else if (needDown < n) {
        // 下げるのは 1 つずつ。最大が 2 つ以上下に収まる（重さが変わった）なら初めの 1 秒でそこまで下げる
        const bool bigDrop = needDown <= n - 2;
        const bool trial = presentMissRaised_ && !bigDrop && !workChanged_;
        // 仕事が変わった直後は待たない（待つのは境目の揺れを避けるため）
        const qint64 wait = workChanged_ ? 0 : bigDrop ? std::min(presentLowerWaitNs_, kLowerWaitMinNs) : presentLowerWaitNs_;
        const int target = trial ? n - 1 : needDown;
        if (presentLowerSinceNs_ == 0 && wait > 0) {
            presentLowerSinceNs_ = now;
        } else if (wait == 0 || now - presentLowerSinceNs_ >= wait) {
            workChanged_ = false;
            setPresentInterval(target, QString("%1 が %2 周期に収まる%3").arg(measured).arg(needDown)
                                           .arg(trial ? "。遅れて上げた分を 1 つ戻して試す" : ""),
                               bigDrop);
            if (trial && target > needDown) presentMissRaised_ = true;   // まだ遅れて上げた分が残っている
            presentLoweredAtNs_ = now;
        }
    } else {
        presentLowerSinceNs_ = 0;
        workChanged_ = false;   // 測り直した値でも今の間隔のまま
    }
    return presentEveryN_;
}

// 下げてすぐ上げた（境目にいる）: 次に下げるまでの間を倍にする（最大 16 秒）
void PlayerController::noteIntervalRaise(qint64 now)
{
    presentLowerSinceNs_ = 0;
    if (presentLoweredAtNs_ > 0 && now - presentLoweredAtNs_ < std::max(presentLowerWaitNs_, kLowerWaitMinNs))
        presentLowerWaitNs_ = std::clamp(presentLowerWaitNs_ * 2, kLowerWaitMinNs, kLowerWaitMaxNs);
    presentLoweredAtNs_ = 0;
}

// 1 コマの仕事が変わった（画像処理・カーネルの大きさ・ヒストグラム）: 測り直し、測れたら待たずに間隔を決める
void PlayerController::noteWorkChanged()
{
    if (engine_) engine_->restartWorkMeasure();
    workChanged_ = true;
    presentLowerSinceNs_ = 0;
}

// 処理が予定の sync に間に合わなかった（missCls 3）: すぐ 1 つ上げる。
//   表示側の遅れ（1）と GUI の止まり（2）は間隔を広げても直らないので上げない
void PlayerController::notePresentMiss(int missCls, qint64 now)
{
    if (!pacingOn_ || !engine_ || engine_->hmdWatching()) return;   // HMD で見ている間は、画面に 1 vblank 遅れて出てもよい
    // 上げたとき、もう予定を決めて処理してあるコマ（処理済みと裏 = 組の数まで）の遅れは、上げる前の間隔の分なので重ねて上げない
    if (presentFramesSinceRaise_ < engine_->ringSize()) { ++presentFramesSinceRaise_; return; }
    if (missCls != 3) return;
    noteIntervalRaise(now);
    setPresentInterval(presentEveryN_ + 1, QString("処理が予定の sync に間に合わなかった。変換と処理 %1ms・処理に要る時間 %2ms。"
                                                   "次に下げるまで %3 秒")
                           .arg(engine_->gpuWorkMs(), 0, 'f', 2).arg(engine_->readySpanMs(), 0, 'f', 2)
                           .arg(presentLowerWaitNs_ / 1e9, 0, 'f', 0), false);
    presentMissRaised_ = true;
}

void PlayerController::setPresentInterval(int n, const QString& why, bool workChanged)
{
    if (n == presentEveryN_) return;
    RENDER_LOG << QString("[pacing] 表示の間隔: %1 → %2 vblank ごと（%3）").arg(presentEveryN_).arg(n).arg(why);
    presentEveryN_ = n;
    presentLowerSinceNs_ = 0;
    presentMissRaised_ = false;
    presentFramesSinceRaise_ = 0;
    if (engine_) engine_->setPlannedPresentInterval(n);
    if (engine_) engine_->restartFrameCycle();   // 新しい間隔で測り直す
    // 出せる速さ（リフレッシュ ÷ 間隔）が変わったので、リフレッシュより速い再生かを決め直す
    updatePacing();
    // 今の区間は前の予定で数えていたので数え直す（予定が変わる途中を取りこぼしと数えない）
    capWinStartNs_ = 0;
    capBadWins_ = 0;
    // 1 コマの重さが変わった: 覚えたデコードの上限は前の重さのものなので取り直す
    if (workChanged && decodeCapFps_ > 0) {
        RENDER_LOG << "[pacing] 1 コマの重さが変わったので、デコードの上限を取り直す";
        resetDecodeCap();
        applyDecodeCap();
    }
}

// ==============================================================
// リフレッシュより速い再生のデコードの上限（docs/RENDER_CORE.md 4）
// ==============================================================

void PlayerController::notePresentedForCap(qint64 presentNs, int missCls, double swapMaxMs, double guiLagMs)
{
    notePacingSummary(presentNs, missCls, swapMaxMs, guiLagMs);
    // 検証用: CUDA_VIEWER_DECODE_CAP=0 でデコードの上限を使わない（上限なしで表示の締め切りを測るため）
    static const bool capEnabled = [] {
        bool ok = false;
        const int v = qEnvironmentVariableIntValue("CUDA_VIEWER_DECODE_CAP", &ok);
        if (ok && v == 0) RENDER_LOG << "[PlayerController] デコードの上限を使わない（CUDA_VIEWER_DECODE_CAP=0）";
        return !(ok && v == 0);
    }();
    if (!capEnabled) return;
    // リフレッシュより速い再生（選んだ速さで）か、上限を掛けている間だけ
    const double target0 = VideoInfo.fps * g_AppSettings.video_speed_ratio;
    if (!engine_ || pause_flag || !play_intent_ || !render_active_ || reverse_flag || encode_state != STATE_NOT_ENCODE
        || !(decodeCapFps_ > 0 || overRefresh_) || target0 <= 0) { capLastPresentNs_ = 0; return; }
    // 時刻は画面に入った合図の時刻で数える（GUI スレッドがこの通知を処理した時刻だと、GUI の混み具合が入る）
    const qint64 now = presentNs > 0 ? presentNs : mono_now_ns();
    qint64 vb = 0; double per = 0;
    if (!engine_->vblankGrid(vb, per) || per <= 0) return;
    if (capWinStartNs_ == 0) {
        capWinStartNs_ = now; capPresents_ = capMisses_ = capArrivals_ = 0; capLastPresentNs_ = now;
        return;
    }
    if (capLastPresentNs_ > 0) {
        const qint64 gap = now - capLastPresentNs_;
        // 長い止まり（100ms または 6 周期以上）は、原因によらずこの区間を捨てて数え直す（画面のロック・スリープの明けなど）
        if (gap > std::max<qint64>(100000000LL, qint64(per * 6))) {
            capWinStartNs_ = now; capPresents_ = capMisses_ = capArrivals_ = 0; capLastPresentNs_ = now;
            capBadWins_ = 0;
            return;
        }
        ++capPresents_;
        // 数えるのは表示側（1）と処理（3）の取りこぼしだけ。GUI（2）はデコードを抑えても直らない
        if ((missCls == 1 || missCls == 3) && !engine_->hmdWatching()) ++capMisses_;
    }
    capLastPresentNs_ = now;
    const qint64 el = now - capWinStartNs_;
    if (el < 1000000000LL || capPresents_ < 10) return;

    const double refreshHz = 1e9 / per;
    const double target    = VideoInfo.fps * g_AppSettings.video_speed_ratio;
    const double arrive    = capArrivals_ * 1e9 / double(el);
    const double missRatio = double(capMisses_) / double(capPresents_);
    double cap = decodeCapFps_;
    // 下げるのは取りこぼしが 2 区間続いたとき。試しに戻した分と、半分以上取りこぼす区間は 1 区間で下げる
    const bool bad    = missRatio > 0.10;
    const bool severe = missRatio > 0.50;
    capBadWins_ = bad ? capBadWins_ + 1 : 0;
    if (bad && (capProbing_ || severe || capBadWins_ >= 2)) {
        capBadWins_ = 0;
        if (capProbing_ && capGoodFps_ > 0) {
            cap = capGoodFps_;                       // 戻して試した分がだめだった: 前の取りこぼさなかった上限へ
            capBackoffNs_ = std::min<qint64>(capBackoffNs_ * 2, 160000000000LL);
        } else {
            const double c = std::max(refreshHz, arrive * 0.9);
            if (cap <= 0 || c < cap) cap = c;
        }
        capProbing_ = false;
        capProbeAfterNs_ = now + capBackoffNs_;
    } else if (missRatio < 0.02 && cap > 0 && now >= capProbeAfterNs_) {
        if (capProbing_) capBackoffNs_ = 10000000000LL;   // 前に戻した分は大丈夫だった: 次に試すまでの間を初めに戻す
        capGoodFps_ = cap;
        cap *= 1.10;
        capProbing_ = true;
        capProbeAfterNs_ = now + 2000000000LL;   // 戻した後は 2 秒様子を見る
        if (cap >= target) { cap = 0; capProbing_ = false; }
    }
    // 上限がリフレッシュ ÷ 0.95 に届かないならリフレッシュちょうどにする（通常のペースは進みがリフレッシュ以下の前提）
    if (cap > 0 && refreshHz > 0 && cap < refreshHz / 0.95) cap = refreshHz;
    // 変わったときだけ掛け直す（リフレッシュの測り値の揺れ 1% 未満は同じとみなす）
    const bool capChanged = (cap > 0) != (decodeCapFps_ > 0)
                            || (cap > 0 && std::abs(cap - decodeCapFps_) > decodeCapFps_ * 0.01);
    if (capChanged) {
        decodeCapFps_ = cap;
        RENDER_LOG << "[PlayerController] リフレッシュより速い再生: デコードの上限" << (cap > 0 ? qRound(cap) : 0)
                 << "fps（届いた" << qRound(arrive) << "fps、表示の取りこぼし" << qRound(missRatio * 100) << "%）";
        applyDecodeCap();
    }
    capWinStartNs_ = now;
    capPresents_ = capMisses_ = capArrivals_ = 0;
}

// デコードの上限を忘れる（次の区間から測り直す）。刻みへの反映は呼ぶ側（applyDecodeCap）
void PlayerController::resetDecodeCap()
{
    decodeCapFps_ = 0;
    capGoodFps_ = 0;
    capApplied_ = false;
    capProbing_ = false;
    capBadWins_ = 0;
    capBackoffNs_ = 10000000000LL;
    capWinStartNs_ = 0;
}

// 刻みの速さに上限を反映する（0 = 選んだ再生速度のまま）
void PlayerController::applyDecodeCap()
{
    if (!fpsstream) return;
    const double target = VideoInfo.fps * g_AppSettings.video_speed_ratio;
    fpsstream->change_speed(decodeCapFps_ > 0 ? std::min(decodeCapFps_, target) : target);
    capApplied_ = decodeCapFps_ > 0;
}

// 表示用 GPU の情報（info_thread が書く。使用率は 1 秒ごと）
static const GPUInfo* displayGpuInfo()
{
    for (const GPUInfo& g : g_GPUInfo)
        if (g.deviceID == g_openglDeviceID) return &g;
    return nullptr;
}

// 表示のペースのまとめ（RENDER_DEBUG=1 のとき 10 秒ごとにログ。項目は RENDER_CORE.md 9）
void PlayerController::notePacingSummary(qint64 presentNs, int missCls, double swapMaxMs, double guiLagMs)
{
    if (!RenderDebug::enabled()) { if (engine_) engine_->takeKicks(); return; }   // 数えた描画の回数は溜め続けない
    if (!engine_ || pause_flag || !play_intent_ || !render_active_ || encode_state != STATE_NOT_ENCODE) { sumStartNs_ = 0; return; }
    const qint64 now = presentNs > 0 ? presentNs : mono_now_ns();
    if (sumStartNs_ == 0) {
        sumStartNs_ = now; sumPresents_ = 0; sumMiss_[0] = sumMiss_[1] = sumMiss_[2] = sumMiss_[3] = 0;
        sumFrame0_ = frameNo(); sumSwap_.clear(); sumGuiLagMax_ = 0;
        sumArrived_ = sumDecSkipped_ = 0; sumClockMin_ = -1;
        engine_->takeKicks();
        return;
    }
    ++sumPresents_;
    if (const GPUInfo* g = displayGpuInfo(); g && g->Clock_Graphics_MHz > 0)
        sumClockMin_ = sumClockMin_ < 0 ? g->Clock_Graphics_MHz : std::min(sumClockMin_, g->Clock_Graphics_MHz);
    if (missCls >= 0 && missCls <= 3) ++sumMiss_[missCls];
    if (swapMaxMs >= 0) sumSwap_.push_back(swapMaxMs);
    sumGuiLagMax_ = std::max(sumGuiLagMax_, guiLagMs);
    const qint64 el = now - sumStartNs_;
    if (el < 10000000000LL) return;
    const double sec = el / 1e9;
    double swapMed = -1;
    if (!sumSwap_.empty()) {
        std::nth_element(sumSwap_.begin(), sumSwap_.begin() + sumSwap_.size() / 2, sumSwap_.end());
        swapMed = sumSwap_[sumSwap_.size() / 2];
    }
    qint64 vb = 0; double per = 0;
    const double hz = engine_->vblankGrid(vb, per) && per > 0 ? 1e9 / per : 0;
    RENDER_LOG << QString("[pacing] 10 秒: 表示 %1fps / 進み %2 コマ/秒（目標 %3、上限 %4、%5）、取りこぼし 表示側 %6・処理 %7・GUI %8、"
                                  "Present の時間 中央値 %9ms、GUI 遅れ最長 %10ms、描画を頼んだ vblank %11/秒、%12Hz")
                          .arg(sumPresents_ / sec, 0, 'f', 1)
                          .arg((frameNo() - sumFrame0_) / sec, 0, 'f', 1)
                          .arg(VideoInfo.fps * g_AppSettings.video_speed_ratio, 0, 'f', 1)
                          .arg(decodeCapFps_ > 0 ? QString::number(decodeCapFps_, 'f', 1) : QString("なし"))
                          .arg(pacingLogMode_ == 2 ? "一番新しいコマ" : pacingLogMode_ == 1 ? "理想の時刻" : "ペースなし")
                          .arg(sumMiss_[1]).arg(sumMiss_[3]).arg(sumMiss_[2])
                          .arg(swapMed, 0, 'f', 1).arg(sumGuiLagMax_, 0, 'f', 1)
                          .arg(engine_->takeKicks() / sec, 0, 'f', 1)
                          .arg(hz, 0, 'f', 2);
    // 同じ 10 秒: 表示の間隔とその測り値、処理済みのコマの組の数（減っていればファイルを開いたときのログに理由）
    RENDER_LOG << QString("[pacing] 10 秒: 表示の間隔 %1 vblank ごと%2（1 コマに要る時間 %10ms・最大 %11ms、展開 %3ms・変換と処理 %4ms・"
                                  "描画 %5ms・処理に要る時間 %6ms）、処理済みのコマの組 %7（処理済み %8 枚）、次に下げるまで %9 秒")
                          .arg(presentEveryN_).arg(presentMissRaised_ ? "（処理の遅れで上げた）" : "")
                          .arg(expandMs_.percentile(0.9, 8), 0, 'f', 2)
                          .arg(engine_->gpuWorkMs(), 0, 'f', 2).arg(engine_->renderGpuMs(), 0, 'f', 2)
                          .arg(engine_->readySpanMs(), 0, 'f', 2)
                          .arg(engine_->ringSize()).arg(engine_->readyCount()).arg(presentLowerWaitNs_ / 1e9, 0, 'f', 0)
                          .arg(engine_->frameCycleMs(0.99), 0, 'f', 2).arg(engine_->frameCycleMs(1.0), 0, 'f', 2);
    // 同じ 10 秒の、デコーダから届いた・捨てたコマと、表示用 GPU のクロックと使用率
    if (const GPUInfo* g = displayGpuInfo()) {
        RENDER_LOG << QString("[pacing] 10 秒: 届いた %1 コマ/秒・デコーダが捨てた %2 コマ/秒、表示用 GPU %3: クロック 最低 %4 MHz・今 %5 MHz"
                                      "（ビデオ %6 MHz、理由 0x%7）、3D %8%・CUDA %9%・デコーダ %10%")
                              .arg(sumArrived_ / sec, 0, 'f', 1).arg(sumDecSkipped_ / sec, 0, 'f', 1)
                              .arg(g->deviceID).arg(sumClockMin_).arg(g->Clock_Graphics_MHz).arg(g->Clock_Video_MHz)
                              .arg(QString::number(g->Clock_Reasons, 16))
                              .arg(g->Graphics3D_Usage).arg(g->Cuda_Usage).arg(g->Decoder_Usage);
    }
    sumStartNs_ = now; sumPresents_ = 0; sumMiss_[0] = sumMiss_[1] = sumMiss_[2] = sumMiss_[3] = 0;
    sumFrame0_ = frameNo(); sumSwap_.clear(); sumGuiLagMax_ = 0;
    sumArrived_ = sumDecSkipped_ = 0; sumClockMin_ = -1;
}

// ==============================================================
// UI の通知（表示のペースの最中は描画を積んだ直後に出す。docs/RENDER_CORE.md 5）
// ==============================================================

bool PlayerController::pacingActive() const
{
    return !presentQueue_.empty() || (engine_ && !engine_->backFree());
}

// UI の通知を描画を積んだ直後まで待たせるか: 表示のペースの最中か、拍で描いている間（RENDER_CORE.md 5）
bool PlayerController::uiPaced() const
{
    return pacingActive() || (engine_ && engine_->heartbeatOn());
}

void PlayerController::deferUi(int what)
{
    if (!uiPaced() || (pendingUi_ & what)) {
        pendingUi_ &= ~what;
        emitUi(what);
        return;
    }
    pendingUi_ |= what;
}

void PlayerController::emitUi(int what)
{
    // 印（GuiActivity）: QML の評価にかかる時間を通知ごとに測る。次の描画がどの通知を写したかも記録する（ui_flushed）
    if (what & UiPerf) { GuiActivity::Scope g("emitPerf"); GuiActivity::noteUi(1); emit perfChanged(); }
    if (what & UiScene) emit hdrSceneChanged();
    if (what & UiInfo) {
        { GuiActivity::Scope g("emitInfo"); GuiActivity::noteUi(2); emit infoChanged(); }
        if ((++infoTicks_ & 1) == 0) { GuiActivity::Scope g("emitSample"); GuiActivity::noteUi(4); emit infoSampleTick(); }   // 1 秒ごと
    }
}

void PlayerController::flushDeferredUi()
{
    const int w = pendingUi_;
    pendingUi_ = 0;
    if (w) emitUi(w);
}

// この拍の描画を積んだ直後（drawIssued）: 次の拍まで GUI スレッドが空いているので、止めておいた UI の通知を出す
void PlayerController::onDrawIssuedUi()
{
    GuiActivity::Scope gui("uiFlush");
    if (perfDue_) { perfDue_ = false; collectPerf(); }
    flushDeferredUi();
}
