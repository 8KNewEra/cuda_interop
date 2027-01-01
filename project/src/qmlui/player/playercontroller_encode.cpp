// PlayerController のうち、動画の書き出し
#include "src/qmlui/player/playercontroller.h"
#include "src/main/fps_thread.h"
#include "src/videoprocess/decode_thread.h"
#include "src/qmlui/engine/videoengine.h"
#include "src/qmlui/settings/encodecontroller.h"
#include "src/qmlui/diag/guistallwatch.h"

#include <QCoreApplication>
#include <QDebug>

// ==============================================================
// エンコード
// ==============================================================

void PlayerController::openEncodeSettings()
{
    if (!run_decode_thread || !encoder_) return;
    if (refuseOnGpuFault()) return;

    // 閉じたときに戻る位置を覚えておく（エンコードで再生位置が範囲の終端まで進むため）
    flushPresentQueue(true);   // 表示のペースの待ち行列を空けてから止める
    resume_frame_   = frameNo();
    resume_playing_ = play_intent_ && !pause_flag && !reverse_flag;

    setEncodeState(STATE_ENCODE_READY);

    // ここから先はタイマー駆動を切り離す（二重駆動の防止）
    set_fps_driving(false);
    setPlayIntent(false);
    emit send_manual_pause();

    encoder_->setSourceHighBit(engine_->highBitDepth());   // 10bit 経路なら 10bit 出力を選べる
    encoder_->setSourceHdr(engine_->hdrSource() ? VideoInfo.color.trc : 0);   // HDR 素材なら HDR のまま書き出せる
    encoder_->setSourceLog(engine_->logSource() && VideoInfo.color.logRestorable() ? QString::fromLatin1(logFormatAt(g_AppSettings.log_format).name) : QString());
    encoder_->setSourceVr(exportVr(), vrSize());
    // 書き出すコマ数は範囲の両端を含む（開始〜終了）。以前は 1 少なく、完了時に「599 / 599」と出ていた（実際は 600）
    encoder_->prepare(VideoInfo.end_range_framesNo - VideoInfo.start_range_framesNo + 1);
    emit encodeSettingsOpened();
}

void PlayerController::start_encode()
{
    if (!run_decode_thread) return;
    qDebug() << "エンコード開始";
    const GuiStallWatch::Pause stallPause;   // 書き出しが終わるまで（この関数の中でイベントを回す）

    QElapsedTimer timer;
    timer.start();

    wasCanceled = false;
    connect(encoder_, &EncodeController::encodeStopRequested, this, [this]() {
        wasCanceled = true;
    }, Qt::SingleShotConnection);
    connect(decodestream, &decode_thread::decode_end, this, [this]() {
        wasCanceled = true;
    }, Qt::SingleShotConnection);
    connect(this, &PlayerController::decode_please, decodestream,
            &decode_thread::receve_decode_flag, Qt::SingleShotConnection);

    set_fps_driving(false);
    setEncodeState(STATE_ENCODING);   // ここで VideoEngine がエンコーダを作る（失敗は encode_error）
    if (engine_->encodeUncompressed()) encoder_->noteUncompressed();
    engine_->MinFrame = VideoInfo.start_range_framesNo;
    engine_->MaxFrame = VideoInfo.end_range_framesNo;

    emit send_manual_high_res_slider(VideoInfo.start_range_framesNo);
    emit send_manual_resumeplayback();

    // 起動キックは再生状態にしてから 1 回だけ
    emit decode_please();

    // 前回のエラーで残った完了の接続は外す（エラーで終わると encode_finished は来ない）
    disconnect(encodeFinishedConn_);
    encodeFinishedConn_ = connect(engine_, &VideoEngine::encode_finished, this, [this, timer]() {
        wasCanceled = true;
        emit send_manual_pause();

        setEncodeState(STATE_ENCODE_READY);
        emit frameChanged();

        const double seconds = timer.nsecsElapsed() / 1e9;
        encoder_->encodeEnded(QString::number(seconds, 'f', 3) + " 秒", engine_->lastEncodeFrames(), engine_->lastEncodePosition());
    }, Qt::SingleShotConnection);

    // 進捗の更新（イベントを回しながら待つ。GUI スレッドを止めている: docs/PLAN_32K.md 3-5）
    while (true) {
        if (!wasCanceled) encoder_->setProgress(engine_->encodePosition(), engine_->encode_FrameCount);   // 終わった後は 0 に戻っている
        if (wasCanceled) {
            engine_->MaxFrame = slider_No;
            break;
        }
        if (engine_->encodeReachedEnd()) break;   // 枚数ではなく番号で見る（番号の重なるコマがあると、枚数では最後の数コマが切れる）
        QCoreApplication::processEvents();
    }
    // エンコードはここで終わり。エンコーダをすぐ閉じる（次のコマが来るのを待たない。
    //   キャンセル後に再生が止まるとエンコーダが残り、次の開始で使い回されて不正アクセスになった）。
    //   完了の通知（encode_finished）は閉じたときに 1 回。もう閉じていれば何もしない
    engine_->stopEncode();

    // 閉じる確認で「はい」だった: ファイルを閉じ終えたので窓を閉じる（このループを抜けてから。Queued）
    if (quitAfterEncode_)
        QMetaObject::invokeMethod(this, [this] { emit quitRequested(); }, Qt::QueuedConnection);
}

// 書き出し中に閉じる操作が来たら閉じずに確認を出す。書き出しのループは GUI スレッドでイベントを回しながら待つので、
//   そのまま閉じると窓だけ消えて、見えないまま最後まで書き出してから終わっていた（docs/ENCODE_CORE.md 3）
bool PlayerController::allowWindowClose()
{
    if (encode_state != STATE_ENCODING) return true;
    if (!quitAfterEncode_) emit closeConfirmRequested();   // 「はい」の後（中断を待っている間）はもう聞かない
    return false;
}

void PlayerController::cancelEncodeAndQuit()
{
    if (encode_state != STATE_ENCODING) {   // 確認を出している間に書き出しが終わっていた
        emit quitRequested();
        return;
    }
    quitAfterEncode_ = true;
    if (encoder_) encoder_->cancel();   // いつものキャンセルと同じ（start_encode のループを抜け、ファイルを閉じる）
    wasCanceled = true;
}

void PlayerController::encode_error_handler(const QString& error)
{
    wasCanceled = true;
    emit send_manual_pause();

    setEncodeState(STATE_ENCODE_READY);
    if (engine_) engine_->encode_FrameCount = 0;

    disconnect(encodeFinishedConn_);   // この回の完了は来ない

    qWarning() << "[PlayerController] encode error:" << error;
    // 設定画面の中に出す（文言は save_encode / VideoEngine が作る。VRAM 不足・空き不足などは理由を含む）
    if (encoder_)
        encoder_->encodeFailed(error);
}

void PlayerController::setEncodeState(int state)
{
    encode_state = state;
    if (decodestream) decodestream->encode_state = state;
    if (engine_) engine_->encode_mode(state);
    emit stateChanged();
}

void PlayerController::finished_encode()
{
    // エンコード中に設定画面を閉じたら、状態を戻す前にエンコーダを閉じる
    //   （完了の通知で状態が ENCODE_READY に書かれるので、その後で NOT_ENCODE にする）
    if (engine_) engine_->stopEncode();
    if (fpsstream) fpsstream->change_speed(g_AppSettings.video_speed_ratio * VideoInfo.fps);
    setEncodeState(STATE_NOT_ENCODE);
    emit frameChanged();          // エンコード中に止めていた表示をまとめて更新
    emit infoChanged();

    if (!run_decode_thread) return;

    // 通常再生に戻すのでタイマー駆動を復帰させる
    set_fps_driving(true);

    // 設定を開いた時点のフレームへ戻し、再生状態も開く前に合わせる
    if (resume_frame_ >= 0)
        highResSeek(resume_frame_);
    resume_frame_ = -1;
    if (resume_playing_) { setPlayIntent(true);  emit send_manual_resumeplayback(); }
    else                 { setPlayIntent(false); emit send_manual_pause(); }
    emit decode_please();
}
