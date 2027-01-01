#include <utility>
#include "src/videoprocess/decode_thread.h"
#include <algorithm>
#include "src/videoprocess/audio_decode.h"
#include "qfileinfo.h"
#include <QDebug>
#include <QThread>
#include <QElapsedTimer>
#include <cstring>
#include <climits>
#include <limits>
#include <cmath>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/hwcontext.h>
#include <libavutil/frame.h>
#include <libavutil/error.h>
#include <libavutil/mathematics.h>
#include <libavutil/pixdesc.h>
#include <libavutil/mastering_display_metadata.h>
#include <libavutil/dovi_meta.h>
}
#include "cuda_kernels/hdr_color.h"
#include "src/videoprocess/common/source_color.h"
#include "src/videoprocess/common/dovi_rpu.h"
#include "src/videoprocess/common/nal_units.h"

#include <cmath>

decode_thread::decode_thread(QString FilePath,QObject *parent)
    : QObject(parent), video_play_flag(true){
    QFileInfo fileInfo(FilePath);
    QString ext = QFileInfo(fileInfo).suffix().toLower();
    VideoInfo.Name = fileInfo.completeBaseName().toStdString() + "." + ext.toStdString();

    VideoInfo.Path = FilePath.toStdString();
    VideoInfo.tile_gpu.clear();   // 前のファイルの割り振りを残さない（入れるのは nvgpudecode だけ）
    VideoInfo.tile_chroma = CHROMA_420;
    File_byteArray = FilePath.toUtf8();
    input_filename = File_byteArray.constData();

}

decode_thread::~decode_thread() {
    av_frame_free(&recv_scratch_);
    if (ffmpeg_warns_skipped_ > 0)
        qDebug().noquote() << QString("[decode] 同じ失敗のため省略: %1 回").arg(ffmpeg_warns_skipped_);
    // ★ 音声スレッドを先に畳む（自前の AVFormatContext しか触らないので
    //   こちらの解放順とは独立）。
    stop_audio_decode();

    // ★ デコードスレッドが最後の 1 周を抜けるのを待つ。
    //   stopProcessing() で thread_stop_flag は立っている前提。
    QThread::msleep(10);

    // CUDA同期（非同期処理完了待ち）
    cudaError_t cerr = cudaDeviceSynchronize();
    if (cerr != cudaSuccess) {
        qWarning() << "cudaDeviceSynchronize failed:"
                   << cudaGetErrorString(cerr);
    }

    // FFmpeg関係の安全な解放
    auto safe_free_codec = [&]() {
        for (int i = 0; i < vd.size(); i++) {
            if (vd[i].codec_ctx) {
                if (vd[i].codec_ctx->codec && vd[i].codec_ctx->internal)
                    avcodec_flush_buffers(vd[i].codec_ctx);
                avcodec_free_context(&vd[i].codec_ctx);
                vd[i].codec_ctx = nullptr;
            }
        }
    };

    auto safe_free_format = [&]() {
        if (fmt_ctx) {
            avformat_close_input(&fmt_ctx);
            fmt_ctx = nullptr;
        }
    };

    auto safe_free_frames = [&]() {
        for (int i = 0; i < vd.size(); i++) {
            for (int j = 0; j < ringSize; j++) {
                if (vd[i].hw_frames[j]) {
                    av_frame_free(&vd[i].hw_frames[j]);
                    vd[i].hw_frames[j] = nullptr;
                }
            }
            // ★ 受信用スクラッチも解放する
            if (vd[i].tmp_frame) {
                av_frame_free(&vd[i].tmp_frame);
                vd[i].tmp_frame = nullptr;
            }
        }
        if (audio_frame) {
            av_frame_free(&audio_frame);
            audio_frame = nullptr;
        }
    };

    auto safe_free_hwctx = [&]() {
        if (hw_device_ctx) {
            av_buffer_unref(&hw_device_ctx);
            hw_device_ctx = nullptr;
        }
    };

    auto safe_free_packet = [&]() {
        if (packet) {
            av_packet_free(&packet);
            packet = nullptr;
        }
    };

    // 音声側（エンコード入力用）。再生の QAudioSink は audio_decode が持つ。
    auto safe_free_audio = [&]() {
        if (swr)       swr_free(&swr);
        if (audio_ctx) avcodec_free_context(&audio_ctx);
        av_channel_layout_uninit(&in_ch_layout);
        av_channel_layout_uninit(&out_ch_layout);
        audio_stream_index = -1;
    };

    try {
        safe_free_codec();
        safe_free_format();
        safe_free_frames();
        safe_free_hwctx();
        safe_free_packet();
        safe_free_audio();
    } catch (...) {
        qWarning() << "Exception during FFmpeg cleanup (ignored)";
    }

    // ★ NVDEC 転送完了イベントの破棄
    for (auto& e : decode_ready_ev) {
        if (e) { cudaEventDestroy(e); e = nullptr; }
    }
    decode_ready_ev.clear();
    for (auto& e : consumed_ev) {
        if (e) { cudaEventDestroy(e); e = nullptr; }
    }
    consumed_ev.clear();
    dec_stream = nullptr;

    VideoInfo.video_open_flag = false;
    // ★ デコード面のメモリはここでは持たない。
    //   NVDEC経路 : vd[].hw_frames（FFmpegが解放）
    //   CPUデコード系 : 各派生クラスの UploadRing（RAIIで解放）

    qDebug() << "decode_thread: resources released cleanly";
}

QString decode_thread::ffmpegErrStr(int errnum) {
    char buf[AV_ERROR_MAX_STRING_SIZE] = {0};
    av_strerror(errnum, buf, sizeof(buf));
    return QString::fromUtf8(buf);
}

// ==============================================================
// 失敗の扱い（docs/DECODE_CORE.md 3.5）
// ==============================================================
// 再生を続けられない失敗。decode_error を 1 回だけ出す（PlayerController がファイルを閉じてダイアログ）。
//   以降の processFrame は何もしない（同じ失敗を繰り返さない）
void decode_thread::fail_decode(const QString& msg)
{
    if (decode_failed_) return;
    decode_failed_ = true;
    Error_String = msg;
    qWarning().noquote() << "[decode] エラーで停止:" << msg;
    emit decode_error(msg);
}

// 続けられる失敗のログ。壊れた素材では壊れたパケットごと・ループ再生では終端に着くたびに出てログが流れるので、
//   同じもの（どこで・どのエラー）はファイルごとに 1 回。省いた回数はデコーダを閉じるときに出す（FFmpeg のログと同じ考え。src/main/ffmpeglog.h）
void decode_thread::warn_ffmpeg(const char* what, int ret)
{
    if (ffmpeg_warns_[QByteArray(what) + '|' + QByteArray::number(ret)]++ > 0) { ffmpeg_warns_skipped_++; return; }
    qWarning().noquote() << QString("[decode] %1 に失敗（%2）").arg(QString::fromUtf8(what), ffmpegErrStr(ret));
}

int decode_thread::clamp_seek_target(int targetFrameNo) const
{
    if (targetFrameNo < VideoInfo.start_range_framesNo) {
        // 再生中（逆再生で先頭を越えた）は終わりへ回り込む。止まっているとき（3・10・30 秒戻し）は先頭で待つ
        return video_play_flag ? VideoInfo.end_range_framesNo : VideoInfo.start_range_framesNo;
    }
    if (targetFrameNo > VideoInfo.end_range_framesNo) {
        // 再生中（順再生で終わりを越えた）は先頭へ回り込む。止まっているとき（3・10・30 秒送り）は終わりで待つ
        return video_play_flag ? VideoInfo.start_range_framesNo : VideoInfo.end_range_framesNo;
    }
    if (Frame.FrameNo < 0) return VideoInfo.end_range_framesNo;
    return targetFrameNo;
}

bool decode_thread::prepare_next_frame()
{
    if (slider_No != Frame.FrameNo || video_reverse_flag) {
        if (video_reverse_flag) {
            slider_No--;
            if (Frame.FrameNo - 1 < VideoInfo.start_range_framesNo) {
                high_res_seek_frame(Frame.FrameNo - 1, false);
                return false;
            }
        }
        flush_decoders();
        seek_file(vd[0].stream_index, frame_to_pts(slider_No), AVSEEK_FLAG_BACKWARD);
        Frame.FrameNo = slider_No;
        seek_flag = true;
    } else if (Frame.FrameNo + 1 > VideoInfo.end_range_framesNo) {   // 順再生で範囲の終わり: 先頭へ
        high_res_seek_frame(Frame.FrameNo + 1, false);
        return false;
    }
    return true;
}

void decode_thread::flush_decoders()
{
    slip_last_ts_ = INT64_MIN;   // シーク: 前のコマとの間隔は続かない
    slip_acc_ = 0;
    play_pos_.clearHold();
    seek_audio_.clear();
    audio_seeking_ = false;
    audio_head_ = false;
    if (audio_ctx) avcodec_flush_buffers(audio_ctx);
    for (auto& dec : vd) avcodec_flush_buffers(dec.codec_ctx);
}

// ==============================================================
// 1 本の動画の再生・シーク（CPU の 2 つと NVDEC の 1 本で共通）
//   以前は cpudecode・avidecode・nvgpudecode（1 本）がそれぞれ同じ流れを持ち、終端まわりの直しを 3 回ずつ入れていた（2026-12-17 にまとめた）
// ==============================================================
decode_thread::Step decode_thread::decode_one_frame(bool withAudio)
{
    // ★ 読む前に、残っているコマを受け取り切る。1 つのパケットから 2 コマ以上出ることがあり（AV1）、残したまま送ると
    //   EAGAIN で断られる。FFmpeg 9.1 の *_cuvid は残りがある間ずっと断るので、そのパケットを失ってコマが欠けた（2027-01-02）
    if (!thread_stop_flag && receive_next()) return Step::Frame;
    while (!thread_stop_flag) {
        if (read_packet() < 0) {   // 終わり（読めない失敗も。そのときは read_packet が fail_decode 済み）
            av_packet_unref(packet);
            if (decode_failed_) return Step::Stopped;
            return drain_one() ? Step::Frame : Step::FileEnd;
        }
        bool got = false;
        if (packet->stream_index == vd[0].stream_index) got = send_video_packet();
        else if (withAudio && packet->stream_index == audio_stream_index) get_decode_audio();
        // ★ 映像以外のパケットも毎回解放する（シークはキーフレームから目標まで読み続けるので、取りこぼすとその区間ぶん漏れる）
        av_packet_unref(packet);
        if (got) return Step::Frame;
    }
    return Step::Stopped;
}

void decode_thread::get_decode_image()
{
    if (vd.empty()) return;
    play_single();
}

void decode_thread::play_single()
{
    if (!prepare_next_frame()) return;
    switch (decode_one_frame(true)) {
    case Step::Frame:
        publish_frame();
        break;
    case Step::FileEnd:
        // ファイルの終わり。範囲の終わりより前でも読み直さない（読み切った後なので新しいコマは出ず、
        //   キーフレームでない所からのデコードになって NVDEC では壊れた絵が出る。DECODE_CORE.md 3.1）
        finish_at_end();   // ここで 1 コマ送る
        break;
    case Step::Stopped:
        break;
    }
}

void decode_thread::high_res_seek_frame(int targetFrameNo, bool heavy_UI_flag)
{
    if (vd.empty()) return;
    targetFrameNo = clamp_seek_target(targetFrameNo);
    if (heavy_UI_flag) emit heavy_process_signal(false);   // 重い処理の間は UI を止める
    seek_to(targetFrameNo);
    if (heavy_UI_flag) emit heavy_process_signal(true);
}

void decode_thread::seek_to(int targetFrameNo)
{
    seek_single(targetFrameNo);
}

void decode_thread::seek_single(int targetFrameNo)
{
    flush_decoders();
    begin_seek_audio();
    seek_file(vd[0].stream_index, frame_to_pts(targetFrameNo), AVSEEK_FLAG_BACKWARD);

    int FrameNo = std::max(0, targetFrameNo - 1);   // 1 つ手前のコマ（コマ戻し用。最初は目標の 1 つ前）
    for (;;) {
        const Step step = decode_one_frame(audio_from_seek_);
        if (step == Step::Stopped) return;
        if (step == Step::FileEnd) {
            // 目標はファイルの終わりより後ろ（終わりが壊れている等）。キーフレームから終わりまで読み切って取れた最後のコマを出す
            finish_seek_audio();
            publish_seek_fallback(targetFrameNo);
            return;
        }
        back1FrameNo = FrameNo;
        if (VideoInfo.pts_per_frame > 0.0) FrameNo = pts_to_frame(vd[0].hw_frames[ringNo]->best_effort_timestamp);
        if (targetFrameNo <= FrameNo) {
            finish_seek_audio();
            publish_frame();
            return;
        }
    }
}

bool decode_thread::receive_next()
{
    return receive_decoded(vd[0].codec_ctx, vd[0].hw_frames[ringNo]);
}

// 送って 1 コマ受け取る。decode_one_frame が先に受け取り切っているので、EAGAIN（出力がつかえている）にはならない
bool decode_thread::send_video_packet()
{
    give_palette(packet);
    const int r = avcodec_send_packet(vd[0].codec_ctx, packet);
    if (r < 0 && r != AVERROR_EOF) warn_ffmpeg("avcodec_send_packet", r);   // 壊れたパケット等。捨てて続ける
    return r == 0 && receive_next();
}

bool decode_thread::drain_one()
{
    avcodec_send_packet(vd[0].codec_ctx, nullptr);   // 2 回目以降は AVERROR_EOF が返るだけ
    return receive_next();
}

void decode_thread::publish_seek_fallback(int)
{
    // まだ 1 枚も送っておらず、ここでも取れていない = デコードできるコマが無い（開いたまま待ち続けない）
    if (Frame.d_plane[0] == nullptr && !(vd[0].hw_frames[ringNo] && vd[0].hw_frames[ringNo]->data[0])) {
        fail_no_frame();
        return;
    }
    publish_frame();
}

// デコードしたコマを 1 枚受け取る（avcodec_receive_frame の代わり）。
//   フレーム並列（FF_THREAD_FRAME）では、壊れたパケットのデコードのエラーが後の receive で返る。
//   終端の吐き出しで 0 以外を「空」とみなして止めると、その後ろに残っている正常なコマを捨てる
//   （2026-12-15。B フレームのある H.264 で終端の 10 サンプルを壊した素材: 588・592 が出ずに 587 で止まった。
//    FFmpeg の CLI はエラーを出して受け取りを続けるので 592 まで出る）。エラーは飛ばして受け取り直す。
//   エラーは壊れたパケットごとに 1 回なので、回数で打ち切る（念のため）
// ★ 受け取れなかったときは f を触らない。avcodec_receive_frame は出せるコマが無くても最初に出力先を空にするので、
//   リングの枠へ直接受け取ると、終端の「もう無い？」の 1 回で取れていた最後のコマが消える
//   （2026-12-17。CPU デコードで終端ボタンを押すと、終わりまでデコードして取れた 592 が消え、前のコマのまま動かなかった）。
//   別の枠へ受け取り、取れたときだけ移す（NVDEC の receive_into_slot と同じ考え）
bool decode_thread::receive_decoded(AVCodecContext* ctx, AVFrame* f)
{
    if (!recv_scratch_ && !(recv_scratch_ = av_frame_alloc())) return false;
    constexpr int kMaxErrors = 256;
    for (int i = 0; i < kMaxErrors; i++) {
        const int r = avcodec_receive_frame(ctx, recv_scratch_);
        if (r == 0) {
            av_frame_unref(f);
            av_frame_move_ref(f, recv_scratch_);
            return true;
        }
        if (r == AVERROR(EAGAIN) || r == AVERROR_EOF) return false;
        warn_ffmpeg("avcodec_receive_frame", r);
    }
    return false;
}

// パレットを控える（映像のパケットに付いていれば。新しいものが来れば差し替える）
void decode_thread::keep_palette(const AVPacket* p)
{
    if (p->stream_index != vd[0].stream_index) return;
    size_t size = 0;
    const uint8_t* pal = av_packet_get_side_data(p, AV_PKT_DATA_PALETTE, &size);
    if (pal && size > 0) palette_.assign(pal, pal + size);
}

// MV-HEVC（空間ビデオ）: もう一方の目の層を抜き、基本の映像だけをデコーダに渡す（nal_units.h）。普通の HEVC は見るだけ。
//   false = 何も残らない（もう一方の目だけのパケット）。空のまま渡すとデコーダがエラーにするので、呼んだ側が捨てる
bool decode_thread::keep_base_layer(AVPacket* p)
{
    const AVCodecParameters* par = fmt_ctx->streams[p->stream_index]->codecpar;
    if (par->codec_id != AV_CODEC_ID_HEVC || !p->data || p->size <= 0) return true;
    const size_t lenSize = nalunits::lengthSize(true, par->extradata, size_t(std::max(0, par->extradata_size)));
    const size_t n = size_t(p->size);
    const size_t left = nalunits::keepBaseLayer(p->data, n, lenSize, false);
    if (left == n) return true;
    if (left == 0) return false;
    if (av_packet_make_writable(p) < 0) return true;   // メモリ不足: そのまま渡す
    av_shrink_packet(p, int(nalunits::keepBaseLayer(p->data, n, lenSize, true)));
    return true;
}

// デコーダがまだパレットを受け取っていなければ、控えたものを付ける（付いているパケットを送ればそれで受け取ったことになる）。
//   デコーダは受け取ったパレットを flush しても持ち続けるので、開いてから 1 回だけでよい
void decode_thread::give_palette(AVPacket* p)
{
    if (palette_given_) return;
    if (av_packet_get_side_data(p, AV_PKT_DATA_PALETTE, nullptr)) { palette_given_ = true; return; }
    if (palette_.empty()) return;
    uint8_t* dst = av_packet_new_side_data(p, AV_PKT_DATA_PALETTE, palette_.size());
    if (!dst) return;
    std::memcpy(dst, palette_.data(), palette_.size());
    palette_given_ = true;
}

// ファイルから 1 パケット（av_read_frame の代わり）。EOF はそのまま返す。
//   それ以外の失敗は 50ms おきに 3 回までやり直す。それでも駄目なとき:
//     I/O の失敗（pb->error。ドライブが外れた・ネットワークが切れた等）→ fail_decode して EOF を返す
//     それ以外（ファイル末尾の壊れたデータ等）→ 従来どおり EOF として扱う（終端の処理で先頭へ戻る）
//   呼び出し側は戻り値が負なら EOF と同じに扱い、decode_failed_ なら抜ける
int decode_thread::read_packet()
{
    if (decode_failed_ || !fmt_ctx) return AVERROR_EOF;
    int ret = 0;
    for (int attempt = 0; attempt < 4; attempt++) {
        ret = av_read_frame(fmt_ctx, packet);
        if (ret >= 0) {
            keep_palette(packet);
            if (!keep_base_layer(packet)) {   // 捨てて次を読む（失敗の回数には数えない）
                av_packet_unref(packet);
                attempt--;
                continue;
            }
        }
        if (ret >= 0 || ret == AVERROR_EOF) return ret;
        av_packet_unref(packet);
        warn_ffmpeg("av_read_frame", ret);
        if (thread_stop_flag || attempt == 3) break;
        QThread::msleep(50);
    }
    // 閉じる途中（thread_stop_flag）の失敗はダイアログを出さない
    if (!thread_stop_flag && fmt_ctx->pb && fmt_ctx->pb->error < 0 && fmt_ctx->pb->error != AVERROR_EOF)
        fail_decode(QStringLiteral("ファイルを読み込めません（%1）").arg(ffmpegErrStr(fmt_ctx->pb->error)));
    return AVERROR_EOF;
}

// シーク（av_seek_frame）。失敗しても位置が変わらないだけなので、ログを出して続ける
int decode_thread::seek_file(int stream_index, int64_t ts, int flags)
{
    const int r = av_seek_frame(fmt_ctx, stream_index, ts, flags);
    if (r < 0) warn_ffmpeg("av_seek_frame", r);
    return r;
}

// 音声（エンコード入力用）のデコーダ。開けなければ音声なしで続ける
void decode_thread::open_audio_decoder()
{
    if (audio_stream_index < 0) { VideoInfo.audio = false; return; }

    auto give_up = [&](const QString& why) {
        qWarning().noquote() << "[decode] 音声を開けないので音声なしで続けます:" << why;
        if (swr)         swr_free(&swr);
        if (audio_ctx)   avcodec_free_context(&audio_ctx);
        if (audio_frame) av_frame_free(&audio_frame);
        av_channel_layout_uninit(&in_ch_layout);
        audio_stream_index = -1;
        VideoInfo.audio = false;
    };

    const AVCodecParameters* par = fmt_ctx->streams[audio_stream_index]->codecpar;
    audio_frame   = av_frame_alloc();
    audio_decoder = avcodec_find_decoder(par->codec_id);
    if (!audio_frame)   return give_up(QStringLiteral("メモリ不足"));
    if (!audio_decoder) return give_up(QStringLiteral("デコーダがありません（%1）").arg(avcodec_get_name(par->codec_id)));
    audio_ctx = avcodec_alloc_context3(audio_decoder);
    if (!audio_ctx)     return give_up(QStringLiteral("メモリ不足"));
    audio_ctx->pkt_timebase = fmt_ctx->streams[audio_stream_index]->time_base;   // 先頭の捨てるサンプル（AAC・Opus の遅れ）の分、時刻も進めてもらう
    int ret = avcodec_parameters_to_context(audio_ctx, par);
    if (ret >= 0) ret = avcodec_open2(audio_ctx, audio_decoder, nullptr);
    if (ret < 0)        return give_up(ffmpegErrStr(ret));

    VideoInfo.in_sample_rate = audio_ctx->sample_rate;
    VideoInfo.in_format      = audio_ctx->sample_fmt;
    ret = av_channel_layout_copy(&in_ch_layout, &audio_ctx->ch_layout);
    if (ret < 0)        return give_up(ffmpegErrStr(ret));

    VideoInfo.out_sample_rate = audio_ctx->sample_rate;
    // ★ float のまま配る。S16 へ先に落とすと 0dBFS 超えがここで潰れ、
    //   音量を下げても歪みが残る（audio_decode::apply_volume 参照）。
    VideoInfo.out_format      = AV_SAMPLE_FMT_FLT;
    av_channel_layout_uninit(&out_ch_layout);
    av_channel_layout_default(&out_ch_layout, 2);

    // ★ チャンネル数はここで入れること。save_encode の init_audio_encoder() は
    //   エンコーダ構築時に VideoInfo.audio_channels を読む（以前は最初の音声パケットの
    //   変換時にしか入れておらず、初期値の 1 を拾ってモノラルで開いていた）。
    VideoInfo.audio_channels  = out_ch_layout.nb_channels;

    if (swr) swr_free(&swr);
    ret = swr_alloc_set_opts2(&swr,
                              &out_ch_layout, VideoInfo.out_format, VideoInfo.out_sample_rate,
                              &in_ch_layout,  VideoInfo.in_format,  VideoInfo.in_sample_rate,
                              0, nullptr);
    if (ret >= 0) ret = swr_init(swr);
    if (ret < 0)        return give_up(QStringLiteral("音声の変換を準備できません（%1）").arg(ffmpegErrStr(ret)));

    VideoInfo.audio = true;
}

// ==============================================================
// 色の行列とレンジ（docs/DECODE_CORE.md 5.4）
//   行列はストリームの color_space。無い（unspecified など）ときは大きさで決める:
//   幅 1280 以上か高さ 576 超なら BT.709、それ以外は BT.601（mpv などと同じ決め方。タイル分割は全体の大きさで見る）。
//   レンジは color_range が JPEG（full）か、画素形式が yuvj* なら full、それ以外は limited
// ==============================================================
void decode_thread::set_color_info(const AVCodecParameters* par, int fullW, int fullH)
{
    int  m = -1;
    switch (par->color_space) {
    case AVCOL_SPC_BT709:      m = YUVMAT_BT709;      break;
    case AVCOL_SPC_BT470BG:
    case AVCOL_SPC_SMPTE170M:  m = YUVMAT_BT601;      break;
    case AVCOL_SPC_BT2020_NCL:
    case AVCOL_SPC_BT2020_CL:  m = YUVMAT_BT2020;     break;
    case AVCOL_SPC_SMPTE240M:  m = YUVMAT_SMPTE240M;  break;
    case AVCOL_SPC_FCC:        m = YUVMAT_FCC;        break;
    default: break;
    }
    const bool guessed = m < 0;
    if (guessed) {
        if (par->color_space != AVCOL_SPC_UNSPECIFIED && par->color_space != AVCOL_SPC_RGB)
            qWarning() << "[decode] 未対応の色行列。解像度から推定:" << av_color_space_name(par->color_space);
        m = (fullW >= 1280 || fullH > 576) ? YUVMAT_BT709 : YUVMAT_BT601;
    }

    const AVPixelFormat pf = static_cast<AVPixelFormat>(par->format);
    const bool yuvj = pf == AV_PIX_FMT_YUVJ420P || pf == AV_PIX_FMT_YUVJ422P || pf == AV_PIX_FMT_YUVJ444P
                   || pf == AV_PIX_FMT_YUVJ440P || pf == AV_PIX_FMT_YUVJ411P;
    // 静止画（連番・1 枚の画像。image2 と *_pipe で開いたもの）でレンジの書いていないもの（TIFF・DPX・EXR など）はフル。
    //   RGB の素材はレンジを使わないが、グレーの TIFF などは limited と見るとコントラストがずれる
    const char* ifmt = fmt_ctx && fmt_ctx->iformat ? fmt_ctx->iformat->name : "";
    const size_t ifl = std::strlen(ifmt);
    const bool stillImage = std::strcmp(ifmt, "image2") == 0 || (ifl > 5 && std::strcmp(ifmt + ifl - 5, "_pipe") == 0);
    const bool full = par->color_range == AVCOL_RANGE_JPEG || yuvj
                   || (stillImage && par->color_range == AVCOL_RANGE_UNSPECIFIED);

    VideoInfo.tag.matrix         = m;
    VideoInfo.tag.matrixGuessed = guessed;
    VideoInfo.tag.fullRange     = full;

    set_hdr_info(par);
    qDebug().noquote() << "[decode] 色:" << yuvMatrixName(VideoInfo.color.matrix) << (VideoInfo.color.matrixGuessed ? "(推定)" : "")
                       << (full ? "full" : "limited") << QString("%1x%2").arg(fullW).arg(fullH);
}

// 入れ物（mp4 / mkv）に書いてある HDR の明るさの情報（FFmpeg が読んだもの）
static hdrlight::Light container_light(const AVCodecParameters* par)
{
    hdrlight::Light l;
    if (const AVPacketSideData* sd = av_packet_side_data_get(par->coded_side_data, par->nb_coded_side_data, AV_PKT_DATA_CONTENT_LIGHT_LEVEL)) {
        const auto* c = reinterpret_cast<const AVContentLightMetadata*>(sd->data);
        l.maxCll  = c->MaxCLL;
        l.maxFall = c->MaxFALL;
    }
    if (const AVPacketSideData* sd = av_packet_side_data_get(par->coded_side_data, par->nb_coded_side_data, AV_PKT_DATA_MASTERING_DISPLAY_METADATA)) {
        const auto* m = reinterpret_cast<const AVMasteringDisplayMetadata*>(sd->data);
        const auto q = [](AVRational r) { return r.den ? av_q2d(r) : 0.0; };
        if (m->has_luminance) { l.masteringMax = q(m->max_luminance); l.masteringMin = q(m->min_luminance); }
        if (m->has_primaries)
            for (int k = 0; k < 2; k++) {
                for (int i = 0; i < 3; i++) l.prim[i][k] = q(m->display_primaries[i][k]);
                l.white[k] = q(m->white_point[k]);
            }
    }
    return l;
}

// 入れ物に書いてある Dolby Vision の設定（無ければ null）
static const AVDOVIDecoderConfigurationRecord* dolby_config(const AVCodecParameters* par)
{
    const AVPacketSideData* sd = av_packet_side_data_get(par->coded_side_data, par->nb_coded_side_data, AV_PKT_DATA_DOVI_CONF);
    return sd ? reinterpret_cast<const AVDOVIDecoderConfigurationRecord*>(sd->data) : nullptr;
}

// HDR（PQ / HLG）か・原色・最大の明るさ（docs/PLAN_HDR.md 2）。書いてあるとおりに控え、素材の種類（設定）を当てて使う値を作る
//   最大の明るさは MaxCLL → 作ったモニターの最大 → 1000 nit の順。どちらも、入れ物に書いてあるものを先に、無ければ映像の中のもの（read_hdr_light）を使う
void decode_thread::set_hdr_info(const AVCodecParameters* par)
{
    VideoInfo.tag.primaries = par->color_primaries;
    // 映像の中の「優先する伝達特性」（SEI 147）があれば、そちらが本当の値。放送の HLG は、HDR を知らないテレビのために SDR（BT.2020）の印を付け、ここに HLG と書く
    const int trc = stream_light_.preferredTrc > 0 ? stream_light_.preferredTrc : int(par->color_trc);
    VideoInfo.tag.trc = trc == AVCOL_TRC_SMPTE2084 ? HDR_TRC_PQ : trc == AVCOL_TRC_ARIB_STD_B67 ? HDR_TRC_HLG : HDR_TRC_NONE;

    // Dolby Vision。互換の番号が 0 のもの（プロファイル 5 など）は専用の色形式。読めるもの（dvReadable）は補正の情報を使って出し、ほかは知らせるだけ
    VideoInfo.tag.dvProfile = 0;
    VideoInfo.tag.dvOnly = VideoInfo.tag.dvReadable = false;
    if (const auto* c = dolby_config(par)) {
        VideoInfo.tag.dvProfile = c->dv_profile;
        VideoInfo.tag.dvOnly    = c->dv_bl_signal_compatibility_id == 0;
        VideoInfo.tag.dvReadable = VideoInfo.tag.dvOnly && c->dv_profile == 5 && can_read_dovi();
        qInfo().noquote() << QString("[decode] Dolby Vision プロファイル %1（%2）").arg(c->dv_profile)
                                 .arg(VideoInfo.tag.dvReadable ? "専用の色形式。補正の情報を読んで出す" : VideoInfo.tag.dvOnly ? "普通の HDR と互換が無い。色は正しく出ない" : "互換の HDR / SDR として出す");
        // 映像に色の印が無くても、互換の番号から中身が分かる（1・6 = HDR10、4 = HLG）。変換し直したファイルで印が落ちていることがある
        const int compat = c->dv_bl_signal_compatibility_id;
        if (trc == AVCOL_TRC_UNSPECIFIED && (compat == 1 || compat == 6 || compat == 4)) {
            VideoInfo.tag.trc = compat == 4 ? HDR_TRC_HLG : HDR_TRC_PQ;
            if (VideoInfo.tag.primaries == AVCOL_PRI_UNSPECIFIED) VideoInfo.tag.primaries = AVCOL_PRI_BT2020;
            if (VideoInfo.tag.matrixGuessed) { VideoInfo.tag.matrix = YUVMAT_BT2020; VideoInfo.tag.matrixGuessed = false; }
        }
    }

    // 明るさの情報は PQ でなくても控える（後から PQ として読むことがある）
    const hdrlight::Light box = container_light(par), &in = stream_light_;
    hdrlight::Light l = box.masteringMax > 0 ? box : in;   // 作ったモニター
    const bool boxCll = box.maxCll > 0;
    l.maxCll  = boxCll ? box.maxCll  : in.maxCll;
    l.maxFall = boxCll ? box.maxFall : in.maxFall;
    VideoInfo.tag.light = l;
    double nit = 0;
    QString from = "情報なし";
    if (l.maxCll > 0)            { nit = l.maxCll;       from = boxCll ? "入れ物の MaxCLL" : "映像の中の MaxCLL"; }
    else if (VideoInfo.tag.dvReadable && stream_dovi_nit_ > 0) { nit = stream_dovi_nit_; from = "Dolby Vision の RPU"; }
    else if (l.masteringMax > 0) { nit = l.masteringMax; from = box.masteringMax > 0 ? "入れ物の作ったモニターの最大" : "映像の中の作ったモニターの最大"; }
    VideoInfo.tag.peakNit = nit > 0 ? float(std::clamp(nit, double(kHdrWhiteNit), double(kHdrPqMaxNit))) : kHdrDefaultPeakNit;
    if (VideoInfo.tag.trc == HDR_TRC_PQ || VideoInfo.tag.dvReadable)
        qInfo().noquote() << QString("[decode] 素材の最大の明るさ: %1 nit（%2）").arg(VideoInfo.tag.peakNit, 0, 'f', 0).arg(from);
    apply_source_kind();
}

// 素材の種類（SourceKind）と色の範囲（SourcePrim）を当てて、変換・表示・書き出しが使う値を作る（決め方は SourceColor::resolve）。
//   開くときと、再生中に選び直したとき（GUI スレッド）
void decode_thread::apply_source_kind()
{
    DecodeInfo& v = DecodeInfoManager::getInstance().getSettingsNonConst();
    const AppSettings& g = g_AppSettings;
    const int kind = g.source_kind, prim = g.source_prim;
    LogChoice log;
    log.format = g.log_format;
    log.out    = g.log_lut ? g.log_lut_out : int(LOG_OUT_LINEAR);
    log.gain   = std::exp2(g.log_stops10 / 10.0f);
    v.color = SourceColor::resolve(v.tag, kind, prim, log);
    const SourceColor& c = v.color;
    static QString lastLog;   // 露出を動かしている間、同じ行を並べない（GUI スレッドだけ）
    if (!c.log) lastLog.clear();
    if (c.log) {
        static const char* const kOut[] = { "BT.2020 のリニア", "LUT（SDR）", "LUT（PQ）", "LUT（HLG）" };   // LogOut の順
        const LogFormat& f = logFormatAt(g.log_format);
        const QString text = QString("[decode] Log 素材: %1 / %2 → %3").arg(QLatin1String(f.name), QLatin1String(f.gamutName), QLatin1String(kOut[c.logOut]));
        if (text != lastLog) qInfo().noquote() << text;
        lastLog = text;
        return;
    }
    if (c.dovi) {
        qInfo().noquote() << QString("[decode] HDR 素材: Dolby Vision（IPT-PQ-c2）、最大 %1 nit").arg(c.peakNit, 0, 'f', 0);
        return;
    }
    static const char* const kPrim[] = { "BT.2020", "BT.709", "P3" };   // HdrPrim の順
    const QString primSet = prim == SOURCE_PRIM_AUTO ? "" : "（手動）";
    if (c.trc == HDR_TRC_NONE) {
        if (c.sdrPrim != HDR_PRIM_BT709)
            qInfo().noquote() << QString("[decode] 色の範囲が広い SDR 素材: %1%2（画面では BT.709 に直す）").arg(QLatin1String(kPrim[c.sdrPrim]), primSet);
        return;
    }
    // 原色の印が無い・使わなかったときは、BT.2020 とみなしたことが分かるように書く
    const bool assumed = c.hdrPrim == HDR_PRIM_BT2020 && c.primaries != AVCOL_PRI_BT2020;
    qInfo().noquote() << QString("[decode] HDR 素材: %1%2、原色 %3%4%5、最大 %6 nit").arg(c.trc == HDR_TRC_PQ ? "PQ" : "HLG", kind == SOURCE_AUTO ? "" : "（手動）",
                                                                                         QLatin1String(kPrim[c.hdrPrim]), assumed ? "（推定）" : "", primSet)
                             .arg(c.peakNit, 0, 'f', 0);
}

// ==============================================================
// ★ 以下の3つは全派生クラス(nvgpudecode / cpudecode)で
//   同一実装だったものを基底へ集約したもの。
//   派生固有のメンバには触れないので、ここに置いて差し支えない。
// ==============================================================

//フレームレートを取得する関数
double decode_thread::getFrameRate(AVFormatContext* fmt_ctx, int video_stream_index) {
    if (video_stream_index < 0 || video_stream_index >= fmt_ctx->nb_streams) {
        qDebug() << "Invalid video stream index";
        return 0.0;
    }

    //映像ストリームの取得
    AVStream* video_stream = fmt_ctx->streams[video_stream_index];

    //avg_frame_rateを取得
    AVRational frame_rate = video_stream->avg_frame_rate;
    if (frame_rate.num == 0 || frame_rate.den == 0) {
        // avg_frame_rate が0の時は r_frame_rate を使用
        frame_rate = video_stream->r_frame_rate;
    }

    //フレームレートを計算
    double frame_rate_value = static_cast<double>(frame_rate.num) / static_cast<double>(frame_rate.den);

    return frame_rate_value;
}

// =============================================================================
// ★ フレーム間隔を実測で補正する
//
//   MP4/MOV に fps の宣言欄は無く、avg_frame_rate は「実フレーム数 ÷ 尺」で
//   出る。コマ落ちの多いファイルでは下振れし、pts_per_frame が何倍にもなって
//   番号もシーク先の pts も全部ずれる（実測: 60 -> 15 / 256 -> 1024）。
//   インデックスのタイムスタンプの最小間隔を本来の 1 コマとみなす。
// =============================================================================
int decode_thread::detect_pts_per_frame(int stream_index)
{
    AVStream* st = fmt_ctx->streams[stream_index];

    // ★ パケットは読まずインデックスだけ見る（I/O ゼロ）。
    //   16K は 1 パケットが MB 単位なので、先頭を数百パケット読む作りだと
    //   ファイルを開くだけで数百 MB 読むことになる。
    //   MKV のインデックスはキーフレームだけなので GOP 間隔が出るが、
    //   それは fix_frame_grid() 側の条件で弾かれる。
    const int n = avformat_index_get_entries_count(st);
    if (n < 8) return 0;

    const int lim = std::min(n, 256);
    int64_t best = 0;
    int64_t prev = AV_NOPTS_VALUE;
    for (int i = 0; i < lim; i++) {
        const AVIndexEntry* e = avformat_index_get_entry(st, i);
        if (!e) break;
        if (prev != AV_NOPTS_VALUE) {
            const int64_t d = e->timestamp - prev;   // インデックスは昇順
            if (d > 0 && (best == 0 || d < best)) best = d;
        }
        prev = e->timestamp;
    }
    return (int)best;
}

int decode_thread::uniform_pts_per_frame(int stream_index)
{
    AVStream* st = fmt_ctx->streams[stream_index];
    const int n = avformat_index_get_entries_count(st);
    if (n < 8) return 0;
    int64_t step = 0, prev = 0;
    for (int i = 0; i < n; i++) {
        const AVIndexEntry* e = avformat_index_get_entry(st, i);
        if (!e) return 0;
        if (i == 1) step = e->timestamp - prev;
        else if (i > 1 && e->timestamp - prev != step) return 0;
        prev = e->timestamp;
    }
    return step > 0 && step <= INT_MAX ? int(step) : 0;
}

void decode_thread::fix_frame_grid(int stream_index, double time_base_d)
{
    // audio_decode へ渡す位置を pts から作るのに使う（play_pos_ 参照）
    video_time_base_ = time_base_d;

    // 間隔が最後まで一定: その値をそのまま使う。avg_frame_rate は「枚数 ÷ 尺」なので、最後のコマの長さが 0 と書かれた
    //   ファイルではわずかに上振れし、番号が途中で 1 つ飛ぶ（2027-01-02。間隔 250・4198 コマが 249.94 になり、2165 の次が 2167）。
    //   MKV のキーフレームだけのインデックスは間隔が大きく違うので、宣言値に近いときだけ
    const int uniform = uniform_pts_per_frame(stream_index);
    if (uniform > 0 && time_base_d > 0.0 && std::fabs(uniform - VideoInfo.pts_per_frame) < VideoInfo.pts_per_frame * 0.02) {
        VideoInfo.pts_per_frame = uniform;
        VideoInfo.fps           = 1.0 / (uniform * time_base_d);
        return;
    }

    const int observed = detect_pts_per_frame(stream_index);

    // ★ 寄せるのは「宣言値のほうが明らかに大きい」ときだけ。
    //   MKV は time_base 1/1000 で 60fps が割り切れず（16.67 -> 16）、
    //   宣言値と実測値が 1 だけ食い違う。そこで差し替えると逆に悪化する。
    if (observed > 0 && time_base_d > 0.0 &&
        VideoInfo.pts_per_frame >= observed * 3 / 2) {

        const double fixed_fps = 1.0 / (observed * time_base_d);
        qWarning().noquote()
            << QString("[decode] フレーム間隔が宣言値と食い違うので実測値を使います"
                       " pts_per_frame %1 -> %2 / fps %3 -> %4")
                   .arg(VideoInfo.pts_per_frame).arg(observed)
                   .arg(VideoInfo.fps).arg(fixed_fps);

        VideoInfo.pts_per_frame = observed;
        VideoInfo.fps           = fixed_fps;
    }
}

// =============================================================================
// ★ デコードできたコマの pts から、表示用の番号と時刻を決める（3 派生共通）
//
//   pts_per_frame が 0、pts が AV_NOPTS_VALUE のどちらもありうる。
//   決められないときは番号を動かさない（前のコマの位置を保つ）。
//
//   back1FrameNo（1 コマ戻しの行き先）だけ経路で違う。
//     シーク直後 : 着地点の 1 つ前
//     戻し/スライダー : 呼び出し側が決めているので触らない
//     通常再生   : 直前に出したコマ（欠番があっても実在する番号になる）
// =============================================================================
double decode_thread::pts_slip(int64_t ts)
{
    const int64_t prev = slip_last_ts_;
    const double  ppf  = VideoInfo.pts_per_frame;
    slip_last_ts_ = (ppf > 0.0 && ts != AV_NOPTS_VALUE) ? ts : INT64_MIN;
    if (prev == INT64_MIN || slip_last_ts_ == INT64_MIN || video_reverse_flag) { slip_acc_ = 0; return 0; }
    const double step = double(ts - prev) / ppf;   // 前のコマから何コマ分進んだか
    // 戻った・10 秒より長く飛んだ: 間隔ではなく時刻のつなぎ目（ループ・録画の継ぎ目）とみなして待たない
    if (step <= 0.0 || step > 10.0 * std::max(1.0, VideoInfo.fps)) { slip_acc_ = 0; return 0; }
    slip_acc_ += step - 1.0;
    if (!slip_uneven_) {
        if (std::fabs(slip_acc_) < 0.75) return 0;
        slip_uneven_ = true;
        qInfo().noquote() << QString("[decode] コマの間隔が一定でない素材: 以後は pts どおりに出す（FrameNo=%1）").arg(pts_to_frame(ts));
    }
    return std::exchange(slip_acc_, 0.0);
}

void decode_thread::advance_frame_no(int64_t ts)
{
    Frame.pts_slip = float(pts_slip(ts));
    const bool ok = (VideoInfo.pts_per_frame > 0.0 && ts != AV_NOPTS_VALUE);
    const int  no = ok ? pts_to_frame(ts) : Frame.FrameNo;

    if (seek_flag) {
        back1FrameNo = no - 1;
    } else if (!back1frame_flag.load() && !high_res_slider_flag) {
        back1FrameNo = Frame.FrameNo;
    }

    Frame.FrameNo = no;
    ++Frame.decode_seq;
    slider_No     = no;
    seek_flag     = false;

    // ★ audio_decode が読む。渡すのは番号ではなく pts を秒へ直したもの
    //   （no / fps で作り直すと丸めが毎コマ積もる。play_pos_ 参照）。
    if (ok && video_time_base_ > 0.0) {
        const double holdSec = VideoInfo.fps > 0.0 && g_pts_paced.load(std::memory_order_acquire) ? Frame.pts_slip / VideoInfo.fps : 0.0;
        play_pos_.set((qint64)llround((double)ts * video_time_base_ * 1e6), holdSec, g_AppSettings.video_speed_ratio);
    }

    const double time = (VideoInfo.fps > 0.0) ? Frame.FrameNo / VideoInfo.fps : 0.0;
    Frame.hour   = time / 3600;
    Frame.minute = (int(time) % 3600) / 60;
    Frame.second = fmod(time, 60.0);
}

// ==============================================================
// 最後のコマ番号（スライダーの終端。docs/DECODE_CORE.md 3.1）
//   1. 最後のキーフレームへシークし、EOF までのパケットを読む（デコードしない）。pts の最大とパケットの数を取る
//   2. 次のどちらかなら、同じ所からデコードして実際に出た最後のコマで決める:
//        ・怪しい素材（tail_suspect）
//        ・デコードの見積もり（パケット数 × 1 コマの画素数 ÷ tail_decode_pixels_per_sec）が kTailDecodeBudgetSec 以内
//      それ以外（16K の CPU デコード・キーフレームの少ない長い素材など）はパケットの pts の最大を使う
// ==============================================================
namespace { constexpr double kTailDecodeBudgetSec = 1.0; }

decode_thread::TailScan decode_thread::scan_tail_packets()
{
    TailScan s;
    while ((s.read_ret = av_read_frame(fmt_ctx, packet)) >= 0) {
        // 編集リストで捨てる指定のパケット（AV_PKT_FLAG_DISCARD）は表示されないので数えない
        keep_palette(packet);
        if (packet->stream_index == vd[0].stream_index && !(packet->flags & AV_PKT_FLAG_DISCARD)) {
            s.packets++;
            if (packet->pts == AV_NOPTS_VALUE) s.no_pts = true;
            if (packet->flags & AV_PKT_FLAG_CORRUPT) s.corrupt = true;
            const int64_t t = packet->pts != AV_NOPTS_VALUE ? packet->pts : packet->dts;
            if (t != AV_NOPTS_VALUE && (s.last_pts == AV_NOPTS_VALUE || t > s.last_pts)) s.last_pts = t;
        }
        // ★ 毎周解放する（最後のキーフレームから EOF まで読むので、取りこぼすと開くたびに漏れる）
        av_packet_unref(packet);
    }
    av_packet_unref(packet);
    return s;
}

// パケットの pts を信じられない素材: pts の無いパケット・終わり以外の読み込みエラー・壊れたパケットの印・
//   入れ物の無い形式（生ストリーム・IVF・OBU）
const char* decode_thread::tail_suspect(const TailScan& s) const
{
    const char* fmtName = fmt_ctx->iformat ? fmt_ctx->iformat->name : "";
    const bool rawStream = (fmt_ctx->iformat && (fmt_ctx->iformat->flags & AVFMT_NOTIMESTAMPS))
                        || std::strcmp(fmtName, "ivf") == 0 || std::strcmp(fmtName, "obu") == 0;
    return s.no_pts                    ? "no_pts"
         : s.read_ret != AVERROR_EOF   ? "read_error"
         : s.corrupt                   ? "corrupt"
         : rawStream                   ? "raw_stream"
                                       : nullptr;
}

int64_t decode_thread::decode_tail_last_pts(int64_t seek_pts)
{
    avcodec_flush_buffers(vd[0].codec_ctx);
    if (av_seek_frame(fmt_ctx, vd[0].stream_index, seek_pts, AVSEEK_FLAG_BACKWARD) < 0) return AV_NOPTS_VALUE;
    avcodec_flush_buffers(vd[0].codec_ctx);

    int64_t last = AV_NOPTS_VALUE;
    AVFrame* f = vd[0].hw_frames[0];
    while (!thread_stop_flag) {
        const int ret = av_read_frame(fmt_ctx, packet);
        if (ret < 0) {
            avcodec_send_packet(vd[0].codec_ctx, nullptr);   // 終端: デコーダに残りを出させる
            while (receive_decoded(vd[0].codec_ctx, f)) last = f->best_effort_timestamp;
            break;
        }
        keep_palette(packet);
        if (!keep_base_layer(packet)) { av_packet_unref(packet); continue; }
        if (packet->stream_index == vd[0].stream_index) give_palette(packet);
        if (packet->stream_index == vd[0].stream_index && avcodec_send_packet(vd[0].codec_ctx, packet) == 0) {
            while (receive_decoded(vd[0].codec_ctx, f)) last = f->best_effort_timestamp;
        }
        av_packet_unref(packet);   // ★ 毎周解放する（scan_tail_packets と同じ）
    }
    av_packet_unref(packet);
    av_frame_unref(f);
    avcodec_flush_buffers(vd[0].codec_ctx);
    return last;
}

void decode_thread::read_hdr_light()
{
    stream_light_ = {};
    stream_dovi_nit_ = 0;
    const AVCodecParameters* par = fmt_ctx->streams[vd[0].stream_index]->codecpar;
    // PQ の明るさの情報と、「優先する伝達特性」（伝達特性の印が BT.2020 の SDR か、無いもの）。BT.709 などの普通の動画では読まない
    const bool pq = par->color_trc == AVCOL_TRC_SMPTE2084;
    const auto* dv = dolby_config(par);
    const bool isP5 = dv && dv->dv_profile == 5 && par->codec_id == AV_CODEC_ID_HEVC;   // 色の印に関係なく、RPU から最大の明るさを読む
    if (!isP5 && !pq && par->color_trc != AVCOL_TRC_BT2020_10 && par->color_trc != AVCOL_TRC_BT2020_12 && par->color_trc != AVCOL_TRC_UNSPECIFIED) return;
    const hdrlight::Light box = container_light(par);
    if (!isP5 && pq && box.maxCll > 0 && box.masteringMax > 0) return;   // 入れ物に全部書いてある
    hdrlight::Codec codec;
    switch (par->codec_id) {
    case AV_CODEC_ID_HEVC: codec = hdrlight::Codec::Hevc; break;
    case AV_CODEC_ID_H264: codec = hdrlight::Codec::H264; break;
    case AV_CODEC_ID_AV1:  codec = hdrlight::Codec::Av1;  break;
    default: return;
    }
    // 最初の映像のパケットを読む（キーフレームを 1 つ見たら終わり。前に音声や別のタイルが並ぶことがある）
    for (int i = 0, seen = 0; i < 512 && seen < 8; i++) {
        if (av_read_frame(fmt_ctx, packet) < 0) break;
        bool done = false;
        if (packet->stream_index == vd[0].stream_index && packet->size > 0) {
            seen++;
            hdrlight::read(codec, par->extradata, size_t(std::max(0, par->extradata_size)), packet->data, size_t(packet->size), stream_light_);
            if (isP5 && stream_dovi_nit_ == 0) {
                dovi::Reader rpu;
                if (const auto r = rpu.read(par->extradata, size_t(std::max(0, par->extradata_size)), packet->data, size_t(packet->size))) stream_dovi_nit_ = r->peakNit;
            }
            done = stream_light_.any() || (packet->flags & AV_PKT_FLAG_KEY);
        }
        av_packet_unref(packet);
        if (done) break;
    }
}

bool decode_thread::get_last_frame_pts()
{
    const AVStream* st = fmt_ctx->streams[vd[0].stream_index];
    VideoInfo.width  = st->codecpar->width;
    VideoInfo.height = st->codecpar->height;
    const int64_t end_pts = st->duration > 0 ? st->duration : INT64_MAX;   // 尺が分からなければファイルの末尾へ

    // 0. パレットの付く素材（8bit 以下の映像）は、終端へシークする前に先頭の映像パケットを読んでパレットを控える。
    //    パレットは開くとき（avformat_find_stream_info）に先読みされた最初のパケットにだけ付いていて、シークすると捨てられる
    //    （AVI の pal8 で全部黒になった。2026-12-17）
    if (st->codecpar->format == AV_PIX_FMT_PAL8 || (st->codecpar->bits_per_coded_sample > 0 && st->codecpar->bits_per_coded_sample <= 8)) {
        for (int i = 0; i < 64 && palette_.empty(); i++) {
            if (av_read_frame(fmt_ctx, packet) < 0) break;
            keep_palette(packet);
            const bool video = packet->stream_index == vd[0].stream_index;
            av_packet_unref(packet);
            if (video) break;
        }
    }

    read_hdr_light();   // これも先頭のパケットから読む（シークの前に）

    // 1. パケットを読む
    avcodec_flush_buffers(vd[0].codec_ctx);
    if (av_seek_frame(fmt_ctx, vd[0].stream_index, end_pts, AVSEEK_FLAG_BACKWARD) < 0)
        return fail_open(QStringLiteral("ファイルの終わりへシークできません"));
    const TailScan scan = scan_tail_packets();

    // 2. デコードして確かめるか
    const char*  suspect = tail_suspect(scan);
    const double estSec  = double(scan.packets) * st->codecpar->width * st->codecpar->height / tail_decode_pixels_per_sec();
    int64_t last_pts = scan.last_pts;
    qint64  decodeMs = -1;
    if (suspect || estSec <= kTailDecodeBudgetSec) {
        QElapsedTimer t;
        t.start();
        last_pts = decode_tail_last_pts(end_pts);
        decodeMs = t.elapsed();
    }
    // デコードしても 1 コマも出ない（パケットの pts で決めたときは必ず値がある）: 開かない
    if (last_pts == AV_NOPTS_VALUE)
        return fail_open(QStringLiteral("デコードできるフレームがありません"));

    qDebug().noquote() << QString("[decode] 終端 last_pts=%1 (%2 s) packets=%3 est=%4 s %5%6")
                              .arg(last_pts).arg(last_pts * av_q2d(st->time_base), 0, 'f', 3).arg(scan.packets).arg(estSec, 0, 'f', 2)
                              .arg(decodeMs >= 0 ? QString("decoded=%1 ms").arg(decodeMs) : QStringLiteral("decoded=no"))
                              .arg(suspect ? QString(" suspect=%1").arg(QString::fromLatin1(suspect)) : QString());
    set_last_frame(last_pts, av_q2d(st->time_base));
    return true;
}

void decode_thread::set_last_frame(int64_t last_pts, double time_base_d)
{
    const double sec = last_pts * time_base_d;
    VideoInfo.max_framesNo         = (VideoInfo.pts_per_frame > 0.0) ? pts_to_frame(last_pts) : 0;
    VideoInfo.start_range_framesNo = 0;
    VideoInfo.end_range_framesNo   = VideoInfo.max_framesNo;
    Frame.FrameNo                  = VideoInfo.max_framesNo;
    VideoInfo.max_hour   = sec / 3600;
    VideoInfo.max_minute = (int(sec) % 3600) / 60;
    VideoInfo.max_second = fmod(sec, 60.0);
}

void decode_thread::finish_at_end()
{
    // ループ再生では終端に着くたびに来るので、警告はファイルごと（デコーダは開くたびに作る）に 1 回
    if (ended_before_range() && !early_end_warned_) {
        early_end_warned_ = true;
        qWarning().noquote() << QString("[decode] 範囲の終わりより前でファイル終了 FrameNo=%1 end_range=%2 max=%3")
                                    .arg(Frame.FrameNo).arg(VideoInfo.end_range_framesNo).arg(VideoInfo.max_framesNo);
    }
    emit decode_end();
    high_res_seek_frame(VideoInfo.start_range_framesNo, false);
}

void decode_thread::fail_no_frame()
{
    // 開いた直後の最初のコマを待つ所（DECODE_CORE.md 3.8）が永久に待たないように
    fail_decode(QStringLiteral("デコードできるフレームがありません"));
}

bool decode_thread::fail_open(const QString& msg)
{
    Error_String = msg;
    qWarning().noquote() << "[decode] 開けません:" << msg;
    return false;
}

// 再生用の音声スレッド（設計理由は audio_decode.h の先頭）
void decode_thread::start_audio_decode()
{
    if (audio_decode_ || !VideoInfo.audio) return;

    audio_thread_ = new QThread;
    audio_decode_ = new audio_decode(QString::fromStdString(VideoInfo.Path),
                                     &play_pos_);
    audio_decode_->moveToThread(audio_thread_);

    connect(audio_thread_, &QThread::started, audio_decode_, &audio_decode::start);
    connect(audio_decode_, &audio_decode::finished, audio_thread_, &QThread::quit);

    // ★ 16K のデコード中に 10ms ごとの pump が遅れると、そのまま音が切れる
    audio_thread_->start(QThread::HighPriority);
    sync_audio_state();
}

void decode_thread::stop_audio_decode()
{
    if (!audio_thread_) return;

    if (audio_decode_) {
        audio_decode_->setPlaying(false);
        // ★ 所有スレッドで閉じさせる（QAudioSink はそのスレッドのもの）
        QMetaObject::invokeMethod(audio_decode_, "shutdown", Qt::BlockingQueuedConnection);
    }

    audio_thread_->quit();
    audio_thread_->wait();

    delete audio_decode_;  audio_decode_ = nullptr;
    delete audio_thread_;  audio_thread_ = nullptr;
}

// ★ 音を出してよいのは「順方向の通常再生中」だけ。
//   逆再生・コマ送り・スライダーのドラッグ中・エンコード中は止める。
//   位置の飛びは audio_decode 側が映像との差で気づいて合わせ直す。
void decode_thread::sync_audio_state()
{
    if (!video_play_flag || video_reverse_flag) play_pos_.clearHold();   // 止めたら画面も待つのをやめる
    if (!audio_decode_) return;
    audio_decode_->setPlaying(video_play_flag && !video_reverse_flag &&
                              !high_res_slider_flag &&
                              encode_state.load() == STATE_NOT_ENCODE);
}

// ★ エンコード入力の音声を作る（再生は audio_decode が別に行う）。
//   Frame.audio_pcm を使うのは save_encode だけなので、エンコード中以外は
//   呼ばれても何もしない。
void decode_thread::get_decode_audio()
{
    if (encode_state.load() == STATE_NOT_ENCODE) return;
    if (audio_seeking_ && !audio_from_seek_) return;

    if (avcodec_send_packet(audio_ctx, packet) < 0)
        return;

    while (avcodec_receive_frame(audio_ctx, audio_frame) >= 0) {

        const int out_channels = out_ch_layout.nb_channels;
        const int bps = av_get_bytes_per_sample(VideoInfo.out_format);

        int in_rate = audio_frame->sample_rate > 0
                          ? audio_frame->sample_rate
                          : audio_ctx->sample_rate;

        int max_out_samples = av_rescale_rnd(
            swr_get_delay(swr, in_rate) + audio_frame->nb_samples,
            VideoInfo.out_sample_rate,
            in_rate,
            AV_ROUND_UP
            );


        QByteArray pcm;
        pcm.resize(max_out_samples * out_channels * bps);

        uint8_t* out_planes[] = {
            reinterpret_cast<uint8_t*>(pcm.data())
        };

        int out_samples = swr_convert(
            swr,
            out_planes,
            max_out_samples,
            (const uint8_t**)audio_frame->extended_data,
            audio_frame->nb_samples
            );

        if (out_samples <= 0)
            continue;

        pcm.resize(out_samples * out_channels * bps);
        VideoInfo.audio_channels = out_channels;

        // ★ エンコード入力なので音量は掛けない（掛けるとスライダーの位置が
        //   録画結果に焼き付く）。
        const int64_t ts = audio_frame->best_effort_timestamp;
        const double sec = ts == AV_NOPTS_VALUE ? std::numeric_limits<double>::quiet_NaN()
                                                : ts * av_q2d(fmt_ctx->streams[audio_stream_index]->time_base);
        if (audio_seeking_) seek_audio_.push_back({sec, pcm});
        else                push_encode_audio(sec, pcm);
    }
}

void decode_thread::begin_seek_audio()
{
    seek_audio_.clear();
    audio_seeking_ = true;
}

// 出すコマ（リングの今の枠のタイル 0）が決まった: 控えた音声を、その時刻から渡す
void decode_thread::finish_seek_audio()
{
    audio_seeking_ = false;
    std::vector<AudioChunk> chunks;
    chunks.swap(seek_audio_);
    if (!audio_from_seek_ || audio_stream_index < 0 || encode_state.load() == STATE_NOT_ENCODE) return;

    const AVFrame* f = vd[0].hw_frames[ringNo];
    if (!f || f->best_effort_timestamp == AV_NOPTS_VALUE) {   // 映像の時刻が分からない: そろえずにそのまま渡す
        audio_end_sec_ = std::numeric_limits<double>::infinity();
        for (AudioChunk& c : chunks) push_encode_audio(c.sec, std::move(c.pcm));
        return;
    }
    const double tb = av_q2d(fmt_ctx->streams[vd[0].stream_index]->time_base);
    audio_start_sec_ = f->best_effort_timestamp * tb;
    // 範囲の終わりがファイルの終わりなら切らない（映像より少し長い音声をそのまま残す）
    audio_end_sec_ = VideoInfo.end_range_framesNo < VideoInfo.max_framesNo && VideoInfo.pts_per_frame > 0.0
                         ? (VideoInfo.end_range_framesNo + 1) * VideoInfo.pts_per_frame * tb
                         : std::numeric_limits<double>::infinity();
    audio_head_ = true;
    for (AudioChunk& c : chunks) push_encode_audio(c.sec, std::move(c.pcm));
}

// エンコード用の音声を Frame に足す。頭は先頭のコマの時刻にそろえ（早ければ捨て、遅ければ無音で埋める）、範囲の終わりより後は捨てる
void decode_thread::push_encode_audio(double sec, QByteArray pcm)
{
    const int bytes = out_ch_layout.nb_channels * av_get_bytes_per_sample(VideoInfo.out_format);
    const int rate  = VideoInfo.out_sample_rate;
    if (bytes <= 0 || rate <= 0 || pcm.isEmpty()) return;

    if (audio_head_ && !std::isnan(sec)) {
        const qint64 n   = pcm.size() / bytes;
        const qint64 pos = llround((sec - audio_start_sec_) * rate);   // 先頭のコマから何サンプル後か
        if (pos + n <= 0) return;
        if (pos < 0) {
            pcm.remove(0, -pos * bytes);
            sec = audio_start_sec_;
        } else if (pos > 0 && sec < audio_end_sec_) {
            // 無音は 1 秒ずつ（音声がずっと後から始まる素材で、1 つの塊を大きくしない）
            for (qint64 left = pos; left > 0; left -= rate)
                Frame.audio_pcm.push_back(QByteArray(std::min<qint64>(left, rate) * bytes, '\0'));
        }
    }
    audio_head_ = false;

    if (!std::isnan(sec) && std::isfinite(audio_end_sec_)) {
        const qint64 keep = llround((audio_end_sec_ - sec) * rate);
        if (keep <= 0) return;
        if (keep < pcm.size() / bytes) pcm.truncate(keep * bytes);
    }
    Frame.audio_pcm.push_back(pcm);
}

// ==============================================================
// GUIが1フレーム消費したことの通知（★デコード駆動の唯一の入口）
//
//   通常再生     : fps_thread が駆動。取りこぼし時のみ再投入
//   エンコード中 : fps_thread を切り離し「1枚消費 -> 1枚生成」
//
//   ★ ここ以外から processFrame を叩かないこと。1 表示フレームに 2 回
//     デコードが走ると hw_frames リングを追い越し、GUI が変換中の面を
//     上書きする（エンコード結果が帯状にズレる）。
// ==============================================================

// ==============================================================
// デコードの先行（描画と次のデコードを重ねる。順方向の通常再生だけ）
//   GUI の未受け取り（inflight_frames）が上限未満なら、受け取りを待たずに次の刻みでもデコードする。
//   リング 6 段に対し 未受け取り ≦ 2 ＋ GUI の GPU 処理中 2 ＋ デコード中 1 = 5。上限を上げるならリングも増やすこと
//   CUDA_VIEWER_DECODE_AHEAD=0（または 1）で従来の 1:1
// ==============================================================
int decode_thread::decode_ahead_limit() const
{
    static const int env = [] {
        bool ok = false;
        const int v = qEnvironmentVariableIntValue("CUDA_VIEWER_DECODE_AHEAD", &ok);
        return ok ? std::clamp(v, 0, 3) : 3;
    }();
    return std::min(env, max_decode_ahead());
}

bool decode_thread::can_decode_ahead() const
{
    return encode_state.load() == STATE_NOT_ENCODE
        && video_play_flag && !video_reverse_flag
        && inflight_frames.load() < decode_ahead_limit();
}

void decode_thread::receve_decode_flag(){
    QMutexLocker locker(&mutex);

    // GUIが1枚消費した
    if (inflight_frames.load() > 0)
        --inflight_frames;

    // 未受け取りが今の先行の上限を下回ったときだけ次のデコードへ進む（1:1 の経路は上限 1 と同じ）。
    //   上限は途中で下がる（NVDEC: リフレッシュより速い再生の 3 → 通常の 2。max_decode_ahead）。以前は返事のたびに
    //   無条件で進めていたので、下がった後も 3 枚先行したまま定着し、GUI の待ち行列（2 枚）が届くたびにあふれて
    //   揃ったコマから捨てられ、表示が約 10fps に落ちていた（16K 10bit・4 GPU・圧縮なしで 4 倍速 → 1 倍速）
    if(decode_state==STATE_WAIT_DECODE_FLAG && inflight_frames.load() < std::max(1, decode_ahead_limit())){
        decode_state = STATE_DECODE_READY;
    }

    // ★ エンコード中は自己駆動。ただし一時停止中は駆動しない
    //   （停止中フレームの emit で無限ループになるのを防ぐ）。
    const bool self_drive =
        (encode_state.load() == STATE_ENCODING) && video_play_flag;

    if(self_drive || drop_flag){
        drop_flag = false;
        QMetaObject::invokeMethod(this, "processFrame", Qt::QueuedConnection);
    }
}

void decode_thread::startProcessing() {
    if(initialized_ffmpeg()){
        Error_String="";
        VideoInfo.video_open_flag = true;
        start_audio_decode();
        qDebug() << "Live Thread: Start Processing";
    }else{
        emit decode_error(Error_String);
        emit finished();
    }
}

void decode_thread::stopProcessing() {
    thread_stop_flag = true;
    if (audio_decode_) audio_decode_->setPlaying(false);   // 先に黙らせる
    qDebug() << "decode_thread: stopProcessing called";
}

void decode_thread::sliderPlayback(int value){
    pausePlayback();
    // ★ 他のスロットと同じくロックの中で書く。slider_No はデコードスレッドが
    //   毎フレーム読む（get_*decode_image の先頭のシーク判定）。
    QMutexLocker locker(&mutex);
    slider_No=value;
    video_play_flag = false;
    video_reverse_flag = false;
    sync_audio_state();
}

void decode_thread::slider_range_end(int value){
    if(value>VideoInfo.max_framesNo){
        value = VideoInfo.max_framesNo;
    }
    VideoInfo.end_range_framesNo = value;
}

void decode_thread::slider_range_start(int value){
    if(value<0){
        value = 0;
    }
    VideoInfo.start_range_framesNo = value;
}

void decode_thread::resumePlayback() {
    QMutexLocker locker(&mutex);
    video_play_flag = true;
    video_reverse_flag = false;
    sync_audio_state();
}

void decode_thread::pausePlayback() {
    QMutexLocker locker(&mutex);
    video_play_flag = false;
    sync_audio_state();
}

void decode_thread::reversePlayback(){
    QMutexLocker locker(&mutex);
    video_play_flag = true;
    video_reverse_flag = true;
    sync_audio_state();   // 逆再生では鳴らさない
}

//1フレーム戻し
void decode_thread::back1frame(){
    QMutexLocker locker(&mutex);
    back1frame_flag = true;
    video_play_flag = false;
    video_reverse_flag = false;
    sync_audio_state();
}

//1フレーム送り
void decode_thread::go1frame(){
    QMutexLocker locker(&mutex);
    go1frame_flag = true;
    video_play_flag = false;
    video_reverse_flag = false;
    sync_audio_state();
}

//高精度スライダー
void decode_thread::high_res_sliderPlayback(int value){
    QMutexLocker locker(&mutex);
    high_res_sliderNo = value;
    high_res_slider_flag = true;
    sync_audio_state();
}

//デコードループ
void decode_thread::processFrame() {
    QMutexLocker locker(&mutex);

    // 続けられない失敗の後は何もしない（GUI がファイルを閉じる。fail_decode）
    if (decode_failed_) return;

    // ★ エンコードの開始/終了はスロットを通らないので、ここでも見る。
    sync_audio_state();

    Frame.audio_pcm.clear();

    //1フレーム戻し
    if(back1frame_flag){
        if(Frame.FrameNo-1 < VideoInfo.start_range_framesNo){
            // ★ 先頭での 1 コマ戻しは終端へ回す（1 コマ送りと対称）。
            //   high_res_seek_frame() に範囲外の番号を渡すと、停止中は
            //   「始端で待機」に丸められてその場から動かない。あの丸めは
            //   3/10/30 秒戻しのためのもので、1 コマ戻しには合わない。
            high_res_seek_frame(VideoInfo.end_range_framesNo,true);
        }else{
            high_res_seek_frame(back1FrameNo,true);
        }
        back1frame_flag = false;
        return;
    }

    //高精度スライダー
    if(high_res_slider_flag){
        audio_from_seek_ = true;    // 書き出しの開始もここを通る
        high_res_seek_frame(high_res_sliderNo,true);
        audio_from_seek_ = false;
        high_res_slider_flag = false;
        return;
    }

    //1フレーム送り
    if(go1frame_flag){
        if(Frame.FrameNo+1 > VideoInfo.end_range_framesNo){
            // ★ 終端での 1 コマ送りは先頭へ回す。
            //   high_res_seek_frame() に範囲外の番号を渡すと、停止中は
            //   「終端で待機」に丸められてその場から動かない。あの丸めは
            //   3/10/30 秒送りのためのもので、1 コマ送りには合わない。
            high_res_seek_frame(VideoInfo.start_range_framesNo,true);
        }else{
            get_decode_image();
        }
        go1frame_flag = false;
        return;
    }

    //停止ボタン押下でシークしていない場合は停止
    if (!video_play_flag && slider_No == Frame.FrameNo){
        if(decode_state==STATE_DECODE_READY){
            decode_state=STATE_DECODING;

            // ★ この経路は画像を書き換えないので slot は進めない
            ++inflight_frames;   // GUI が受け取ると receve_decode_flag で減る（先行の枚数の勘定を合わせる）
            emit send_decode_image(Frame,true,video_reverse_flag);
            decode_state=STATE_WAIT_DECODE_FLAG;
        }
        return;
    }

    //デコード
    if(decode_state==STATE_DECODE_READY){
        decode_state=STATE_DECODING;
        QElapsedTimer t;      // 性能 HUD 用（NVDEC の完了待ちを含む実時間）
        t.start();
        cur_tick_ns_         = g_last_tick_ns.load(std::memory_order_relaxed);   // 表示の計測
        cur_decode_begin_ns_ = mono_now_ns();
        get_decode_image();
        emit decode_time_ms(t.nsecsElapsed() / 1e6);
        decode_state = can_decode_ahead() ? STATE_DECODE_READY : STATE_WAIT_DECODE_FLAG;
    }else{
        drop_flag=true;
    }

    //デコード修了指示が出た場合は全ての処理を完了してから修了を通知
    if(thread_stop_flag){
        emit finished();
    }
}
