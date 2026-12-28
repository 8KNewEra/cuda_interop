// PlayerController のうち、再生の操作（再生・停止・シーク・範囲・ジャンプ・速度・音量）
#include "src/qmlui/player/playercontroller.h"
#include "src/main/fps_thread.h"
#include "src/videoprocess/decode_thread.h"

#include <algorithm>
#include <cmath>

// ==============================================================
// 再生操作
// ==============================================================

void PlayerController::togglePlay()
{
    if (!run_decode_thread || openSeq_.still()) return;   // 1 枚の画像は再生しない
    if ((pause_flag || reverse_flag) && refuseOnGpuFault()) return;   // 再生を始めるほうだけ断る（止めるほうは通す）
    if (pause_flag || reverse_flag) { setPlayIntent(true);  emit send_manual_resumeplayback(); }
    else {
        setPlayIntent(false);
        emit send_manual_pause();
        flushPresentQueue(true);   // 待っていたコマを出して止める（出し切るまで待つと止まるのが遅れる）
    }
}

void PlayerController::stop()
{
    if (!run_decode_thread) return;
    setRangeStartFrame(0);
    setRangeEndFrame(VideoInfo.max_framesNo);
    range_pushed_play_ = false;
    setPlayIntent(false);
    clearSeekHold();
    emit send_manual_slider(0);
}

void PlayerController::reverse()
{
    if (!run_decode_thread || openSeq_.still()) return;
    flushPresentQueue(true);
    setPlayIntent(true);
    emit send_manual_reverse();
}

void PlayerController::stepBack()    { jumpBy(false); }
void PlayerController::stepForward() { jumpBy(true); }

void PlayerController::jumpBy(bool forward)
{
    if (!run_decode_thread) return;
    setPlayIntent(false);
    emit send_manual_pause();

    // 起点は表示中の番号（シーク中なら目標）。連打しても前の目標から進む
    const int base = frameNo();

    switch (g_AppSettings.frame_jump_mode) {
    case JUMP_MODE_SECOND: {
        const int d = int(std::lround(VideoInfo.fps * g_AppSettings.jumpValueSecond));   // 切り捨てると 29.97fps の 1 秒が 29 コマになる
        highResSeek(forward ? base + d : base - d);
        break;
    }
    case JUMP_MODE_FRAME:
        if (g_AppSettings.jumpValueFrame == 1) {
            if (forward) emit send_manual_go1frame();
            else         emit send_manual_back1frame();
        } else {
            const int d = g_AppSettings.jumpValueFrame;
            highResSeek(forward ? base + d : base - d);
        }
        break;
    case JUMP_MODE_TARGETFRAME:
        highResSeek(jumpFrameNo());
        break;
    }
}

void PlayerController::seekBy(double seconds)
{
    if (run_decode_thread) seekTo(frameNo() + int(std::lround(VideoInfo.fps * seconds)));
}

void PlayerController::seekTo(int frame)
{
    if (!run_decode_thread || openSeq_.still() || encoding() || !controls_enabled_) return;
    const bool resume = play_intent_ && !reverse_flag;
    flushPresentQueue(true);
    highResSeek(std::clamp(frame, range_start_, range_end_));
    if (resume) emit send_manual_resumeplayback();
}

void PlayerController::toRangeStart()
{
    if (!run_decode_thread) return;
    setPlayIntent(false);
    emit send_manual_pause();
    highResSeek(VideoInfo.start_range_framesNo);
}

void PlayerController::toRangeEnd()
{
    if (!run_decode_thread) return;
    setPlayIntent(false);
    emit send_manual_pause();
    highResSeek(VideoInfo.end_range_framesNo);
}

void PlayerController::cutStart()
{
    if (!run_decode_thread) return;
    emit send_manual_pause();
    setPlayIntent(false);
    const int f = frameNo();
    setRangeStartFrame(f);
    range_pushed_play_ = false;
    highResSeek(f);
}

void PlayerController::cutEnd()
{
    if (!run_decode_thread) return;
    emit send_manual_pause();
    setPlayIntent(false);
    const int f = frameNo();
    setRangeEndFrame(f);
    range_pushed_play_ = false;
    highResSeek(f);
}

// 再生位置は再生範囲の中に収める
void PlayerController::scrub(int frame)
{
    if (!run_decode_thread) return;
    setPlayIntent(false);
    clearSeekHold();
    emit send_manual_slider(std::clamp(frame, range_start_, range_end_));
}

void PlayerController::scrubRelease(int frame)
{
    if (!run_decode_thread) return;
    setPlayIntent(false);
    highResSeek(std::clamp(frame, range_start_, range_end_));
}

// 範囲を狭めて再生位置が外に出たら、つまみ側へ押し出す（ドラッグ中は軽いシーク、離したら rangeDragFinished で確定）
void PlayerController::pushPlayIntoRange()
{
    int target = FrameNo;
    if (range_pushed_play_) target = pushed_frame_;   // まだデコードが追いついていない
    const int clamped = std::clamp(target, range_start_, range_end_);
    if (clamped == target) return;

    range_pushed_play_ = true;
    pushed_frame_ = clamped;
    FrameNo = clamped;            // 表示は先に動かす（デコード結果で上書きされる）
    setPlayIntent(false);
    clearSeekHold();
    emit frameChanged();
    emit send_manual_slider(clamped);
}

void PlayerController::rangeDragFinished()
{
    if (!run_decode_thread || !range_pushed_play_) return;
    range_pushed_play_ = false;
    highResSeek(pushed_frame_);
}

void PlayerController::highResSeek(int frame)
{
    // 送る番号はそのまま（丸めはデコーダ）。表示はデコーダが丸める先に合わせる
    seek_target_ = std::clamp(frame, range_start_, range_end_);
    seek_hold_ = (seek_target_ != FrameNo);
    if (seek_hold_) seekHoldTimer_.start();
    emit frameChanged();
    emit send_manual_high_res_slider(frame);
}

void PlayerController::clearSeekHold()
{
    seekHoldTimer_.stop();
    if (!seek_hold_) return;
    seek_hold_ = false;
    emit frameChanged();
}

void PlayerController::setPlayIntent(bool on)
{
    if (play_intent_ == on) return;
    play_intent_ = on;
    if (!on && render_active_) {
        render_active_ = false;
        steady_play_frames_ = 0;
        emit stateChanged();
    }
}

void PlayerController::setRangeStartFrame(int frame)
{
    if (!run_decode_thread) return;
    frame = std::clamp(frame, 0, range_end_);
    range_start_ = frame;
    emit rangeChanged();
    emit send_manual_range_start_slider(frame);
    pushPlayIntoRange();
}

void PlayerController::setRangeEndFrame(int frame)
{
    if (!run_decode_thread) return;
    frame = std::clamp(frame, range_start_, VideoInfo.max_framesNo);
    range_end_ = frame;
    emit rangeChanged();
    emit send_manual_range_end_slider(frame);
    pushPlayIntoRange();
}

// 指定フレームの番号。開いている動画の最後のコマまでに収める（保存してある値はそのまま。長い動画に戻れば元の番号になる）
int PlayerController::jumpFrameNo() const
{
    return run_decode_thread ? std::min(g_AppSettings.jumpValueFrameNo, VideoInfo.max_framesNo) : g_AppSettings.jumpValueFrameNo;
}

int PlayerController::jumpValue() const
{
    switch (g_AppSettings.frame_jump_mode) {
    case JUMP_MODE_FRAME:       return g_AppSettings.jumpValueFrame;
    case JUMP_MODE_TARGETFRAME: return jumpFrameNo();
    default:                    return g_AppSettings.jumpValueSecond;
    }
}

void PlayerController::setJumpMode(int mode)
{
    if (mode < JUMP_MODE_SECOND || mode > JUMP_MODE_TARGETFRAME) return;
    if (g_AppSettings.frame_jump_mode == mode) return;
    g_AppSettings.frame_jump_mode = mode;
    emit jumpChanged();
}

// ジャンプの値を範囲に丸める
void PlayerController::setJumpValue(int value)
{
    const bool open = run_decode_thread && VideoInfo.fps > 0;
    const int  maxF = VideoInfo.max_framesNo;

    switch (g_AppSettings.frame_jump_mode) {
    case JUMP_MODE_SECOND:
        if (value < 1) value = 1;
        if (open && value > maxF / VideoInfo.fps) value = int(maxF / VideoInfo.fps);
        g_AppSettings.jumpValueSecond = value;
        break;
    case JUMP_MODE_FRAME:
        if (value < 1) value = 1;
        if (open && value > maxF) value = maxF;
        g_AppSettings.jumpValueFrame = value;
        break;
    case JUMP_MODE_TARGETFRAME:
        if (value < 0) value = 0;
        if (open && value > maxF) value = maxF;
        if (value != jumpFrameNo()) g_AppSettings.jumpValueFrameNo = value;   // 見えている番号のままなら、収める前の値を残す
        break;
    }
    emit jumpChanged();
}

QString PlayerController::jumpLabel(bool forward) const
{
    switch (g_AppSettings.frame_jump_mode) {
    case JUMP_MODE_FRAME:
        return QString("%1%2f").arg(forward ? "+" : "-").arg(g_AppSettings.jumpValueFrame);
    case JUMP_MODE_TARGETFRAME:
        return QString("#%1").arg(jumpFrameNo());
    default:
        return QString("%1%2s").arg(forward ? "+" : "-").arg(g_AppSettings.jumpValueSecond);
    }
}

void PlayerController::setSpeed(double ratio)
{
    if (ratio <= 0.0) return;
    g_AppSettings.video_speed_ratio = ratio;
    if (fpsstream) fpsstream->change_speed(g_AppSettings.video_speed_ratio * VideoInfo.fps);
    emit speedChanged();
}

void PlayerController::setVolume(int value)
{
    value = std::clamp(value, 0, 100);
    if (g_AppSettings.audio_volume == value) return;
    g_AppSettings.audio_volume = value;   // audio_decode が読む
    emit volumeChanged();
}
