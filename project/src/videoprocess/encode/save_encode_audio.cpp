// save_encode のうち、音声（AAC / FLAC / PCM のエンコードと書き込み。別スレッド）
#include "src/videoprocess/encode/save_encode.h"
#include "src/videoprocess/encode/save_encode_common.h"
#include <QDebug>
#include <cmath>

//オーディオエンコーダー初期化
void save_encode::init_audio_encoder()
{
    // ★ UI は入らない組み合わせを出さないが、ini は手で書き換えられる。
    const QString want = encodeSettings.audio_codec.isEmpty()
                             ? QStringLiteral("aac") : encodeSettings.audio_codec;

    const AVCodec* codec = avcodec_find_encoder_by_name(want.toUtf8().constData());
    if (!codec) {
        qWarning() << "[save_encode] 音声コーデック" << want << "が見つかりません。aac にします";
        codec = avcodec_find_encoder(AV_CODEC_ID_AAC);
    }
    if (!codec) throw_text(QStringLiteral("音声エンコーダがありません"));

    const QString muxer = fmt_ctx->oformat->name;
    if (codec->id == AV_CODEC_ID_FLAC && muxer.contains("mov")) {
        qWarning() << "[save_encode] MOV は FLAC を格納できません。aac にします";
        codec = avcodec_find_encoder(AV_CODEC_ID_AAC);
        if (!codec) throw_text(QStringLiteral("音声エンコーダがありません"));
    }

    // ★ 可逆はビットレートを指定できない。PCM はサンプル幅で、FLAC は
    //   中身で決まる。立てても無視されるだけだが、立てない方が
    //   「UI でビットレートを無効にする条件」と一対一で読める。
    const bool lossless = (qstrncmp(codec->name, "pcm_", 4) == 0) ||
                          (codec->id == AV_CODEC_ID_FLAC);

    audio_enc_ctx = avcodec_alloc_context3(codec);
    if (!audio_enc_ctx) throw_text(QStringLiteral("メモリ不足（音声エンコーダ）"));
    audio_enc_ctx->sample_rate = VideoInfo.in_sample_rate;
    audio_enc_ctx->time_base = AVRational{1, audio_enc_ctx->sample_rate};
    if (!lossless) audio_enc_ctx->bit_rate = encodeSettings.audio_bitrate;

    av_channel_layout_default(
        &audio_enc_ctx->ch_layout,
        VideoInfo.audio_channels > 0 ? VideoInfo.audio_channels : 2
        );

    // ★ AVCodec::sample_fmts は FFmpeg 7.x で非推奨・新しい版では削除なので
    //   触らずに決め打つ（対応表は docs/encode-settings.md）。
    switch (codec->id) {
    case AV_CODEC_ID_FLAC:      audio_enc_ctx->sample_fmt = AV_SAMPLE_FMT_S16;  break;
    case AV_CODEC_ID_PCM_S16LE: audio_enc_ctx->sample_fmt = AV_SAMPLE_FMT_S16;  break;
    case AV_CODEC_ID_PCM_S24LE: audio_enc_ctx->sample_fmt = AV_SAMPLE_FMT_S32;  break;
    case AV_CODEC_ID_PCM_F32LE: audio_enc_ctx->sample_fmt = AV_SAMPLE_FMT_FLT;  break;
    default:                    audio_enc_ctx->sample_fmt = AV_SAMPLE_FMT_FLTP; break;
    }

    if (fmt_ctx->oformat->flags & AVFMT_GLOBALHEADER)
        audio_enc_ctx->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;

    if (avcodec_open2(audio_enc_ctx, codec, nullptr) < 0)
        throw_text(QStringLiteral("音声エンコーダを開けません"));

    // ★ PCM は frame_size を持たない。0 のまま FIFO の条件に使うと無限ループ。
    audio_frame_size_ = (audio_enc_ctx->frame_size > 0)
                            ? audio_enc_ctx->frame_size : 1024;

    qDebug() << "[save_encode] 音声 =" << codec->name
             << " fmt =" << av_get_sample_fmt_name(audio_enc_ctx->sample_fmt)
             << " ch =" << audio_enc_ctx->ch_layout.nb_channels
             << " rate =" << audio_enc_ctx->sample_rate
             << " frame =" << audio_frame_size_
             << " gain =" << encodeSettings.audio_gain_db << "dB"
             << (lossless ? " (可逆)" : "");

    audio_stream = avformat_new_stream(fmt_ctx, nullptr);
    if (!audio_stream)
        throw_text(QStringLiteral("メモリ不足（音声ストリーム）"));

    audio_stream->time_base = audio_enc_ctx->time_base;

    if (avcodec_parameters_from_context(audio_stream->codecpar, audio_enc_ctx) < 0)
        throw_text(QStringLiteral("音声の設定を書けません"));

    audio_fifo = av_audio_fifo_alloc(
        audio_enc_ctx->sample_fmt,
        audio_enc_ctx->ch_layout.nb_channels,
        8192
        );
    if (!audio_fifo)
        throw_text(QStringLiteral("メモリ不足（音声）"));

    AVSampleFormat in_fmt = VideoInfo.out_format;
    if (in_fmt == AV_SAMPLE_FMT_NONE)
        in_fmt = AV_SAMPLE_FMT_S16;

    int ret = swr_alloc_set_opts2(
        &swr_enc,
        &audio_enc_ctx->ch_layout,
        audio_enc_ctx->sample_fmt,
        audio_enc_ctx->sample_rate,
        &audio_enc_ctx->ch_layout,
        in_fmt,
        audio_enc_ctx->sample_rate,
        0,
        nullptr
        );

    if (ret < 0 || !swr_enc)
        throw_text(QStringLiteral("音声の変換を準備できません"));

    if (swr_init(swr_enc) < 0)
        throw_text(QStringLiteral("音声の変換を準備できません"));

    audio_pts = 0;
}

//音声エンコード
void save_encode::encode_audio(AudioJob Frame)
{
    if (!audio_enc_ctx || !audio_fifo || !swr_enc || failed_) return;

    const int ch     = audio_enc_ctx->ch_layout.nb_channels;
    // 入力形式はデコード側が決める（現在はインターリーブ float）
    const int in_bps = av_get_bytes_per_sample(VideoInfo.out_format);

    // ★ 0dB のときは配列に触らない。x 1.0f でも丸めが入り、
    //   pcm_f32le へ等倍で出したときのビット一致が崩れる。
    const bool  use_gain  = (std::fabs(encodeSettings.audio_gain_db) > 1e-9);
    const float gain      = use_gain
                              ? (float)std::pow(10.0, encodeSettings.audio_gain_db / 20.0)
                              : 1.0f;
    // float 出力のときは頭打ちしない（0dBFS 超えを保持できるのが取り柄）
    const bool  need_clamp = (audio_enc_ctx->sample_fmt != AV_SAMPLE_FMT_FLT);

    for (const QByteArray& pcm : Frame.audio_pcm) {
        int in_samples = pcm.size() / (ch * in_bps);
        if (in_samples <= 0) continue;

        // ★ float 出力のときは頭打ちしない（0dBFS 超えを保持できるのが取り柄）。
        QByteArray clamped;
        const uint8_t* src = reinterpret_cast<const uint8_t*>(pcm.constData());

        if (VideoInfo.out_format == AV_SAMPLE_FMT_FLT && (use_gain || need_clamp)) {
            clamped = pcm;                       // 暗黙共有。data() で複製される
            float*    q = reinterpret_cast<float*>(clamped.data());
            const int n = clamped.size() / (int)sizeof(float);
            for (int k = 0; k < n; k++) {
                float v = use_gain ? q[k] * gain : q[k];
                if (need_clamp) {
                    if      (v >  1.0f) v =  1.0f;
                    else if (v < -1.0f) v = -1.0f;
                }
                q[k] = v;
            }
            src = reinterpret_cast<const uint8_t*>(clamped.constData());
        }

        const uint8_t* in_data[1] = { src };

        // ★ 正しい delay 計算
        int max_out_samples = av_rescale_rnd(
            swr_get_delay(swr_enc, VideoInfo.in_sample_rate) + in_samples,
            audio_enc_ctx->sample_rate,
            VideoInfo.in_sample_rate,
            AV_ROUND_UP
            );

        uint8_t** converted = nullptr;
        if (av_samples_alloc_array_and_samples(&converted, nullptr, ch, max_out_samples,
                                               audio_enc_ctx->sample_fmt, 0) < 0) {
            fail(QStringLiteral("メモリ不足（音声）"));
            return;
        }

        const int out_samples = swr_convert(swr_enc, converted, max_out_samples, in_data, in_samples);
        if (out_samples < 0)
            fail(QStringLiteral("音声の変換エラー（%1）").arg(av_err_text(out_samples)));
        else if (out_samples > 0 && av_audio_fifo_write(audio_fifo, (void**)converted, out_samples) < out_samples)
            fail(QStringLiteral("メモリ不足（音声）"));

        av_freep(&converted[0]);
        av_freep(&converted);
        if (failed_) return;
    }

    // ---- 1 フレーム単位で吐き出し（PCM は自分で決めた長さ）----
    const int fs = audio_frame_size_;

    while (!failed_ && av_audio_fifo_size(audio_fifo) >= fs) {
        AVFrame* frame = alloc_audio_frame(fs);
        if (!frame) return;

        // ★ PTS は「取り出したサンプル数」基準
        int read_samples = av_audio_fifo_read(audio_fifo,(void**)frame->data,fs);
        if (read_samples < 0) { av_frame_free(&frame); fail(QStringLiteral("音声の読み出しエラー")); return; }
        frame->pts = audio_pts;
        audio_pts += (int)(((double)read_samples)*(VideoInfo.fps/encodeSettings.save_fps));   // ★ 必ず read_samples で進める

        send_audio(frame);
        av_frame_free(&frame);
    }
}

// 音声フレーム（n サンプル、バッファ付き）。失敗したら fail して nullptr
AVFrame* save_encode::alloc_audio_frame(int n)
{
    AVFrame* f = av_frame_alloc();
    if (f) {
        f->nb_samples  = n;
        f->format      = audio_enc_ctx->sample_fmt;
        f->sample_rate = audio_enc_ctx->sample_rate;
        if (av_channel_layout_copy(&f->ch_layout, &audio_enc_ctx->ch_layout) < 0 ||
            av_frame_get_buffer(f, 0) < 0)
            av_frame_free(&f);
    }
    if (!f) fail(QStringLiteral("メモリ不足（音声）"));
    return f;
}

// 音声 1 フレーム（nullptr = 終わりの合図）をエンコーダへ渡し、出たパケットを書く。失敗は fail
void save_encode::send_audio(AVFrame* f)
{
    int ret = avcodec_send_frame(audio_enc_ctx, f);
    if (ret < 0 && ret != AVERROR_EOF) {
        fail(QStringLiteral("音声エンコーダのエラー（%1）").arg(av_err_text(ret)));
        return;
    }
    AVPacket* pkt = av_packet_alloc();
    if (!pkt) { fail(QStringLiteral("メモリ不足（音声）")); return; }
    for (;;) {
        ret = avcodec_receive_packet(audio_enc_ctx, pkt);
        if (ret == AVERROR(EAGAIN) || ret == AVERROR_EOF) break;
        if (ret < 0) { fail(QStringLiteral("音声エンコーダのエラー（%1）").arg(av_err_text(ret))); break; }
        av_packet_rescale_ts(pkt, audio_enc_ctx->time_base, audio_stream->time_base);
        pkt->stream_index = audio_stream->index;
        {
            QMutexLocker locker(&muxMutex);
            const int wret = av_interleaved_write_frame(fmt_ctx, pkt);
            if (wret < 0) fail(write_error_text(wret));
        }
        av_packet_unref(pkt);
    }
    av_packet_free(&pkt);
}

//音声エンコード終了
void save_encode::stop_audio_thread()
{
    {
        std::lock_guard<std::mutex>
            lock(audioMutex);

        audioRunning = false;
    }

    audioCV.notify_all();

    if (audioThread.joinable())
        audioThread.join();

    qDebug() << "audio joined";
}

//音声エンコードスレッドループ
void save_encode::audio_loop()
{
    // ★ 映像ワーカーの優先度を上げたぶん、音声が相対的に押されないようにする
#ifdef _WIN32
    SetThreadPriority(GetCurrentThread(), kAudioThreadPriority);
    MmcssScope mmcss(L"Audio", AVRT_PRIORITY_NORMAL);
#endif

    // ★ 終わりの合図（audioRunning = false）が来ても、待ち行列が空になるまでは抜けない。
    //   以前は while (audioRunning) で、合図の時点で残っていた音声（止める直前の数コマ分）を捨てていた（docs/ENCODE_CORE.md 8）
    for (;;)
    {
        AudioJob job;

        {
            std::unique_lock<std::mutex> lock(audioMutex);

            audioCV.wait(lock, [&] {
                return !audioQueue.empty()
                || !audioRunning;
            });

            if (!audioRunning &&
                audioQueue.empty())
                break;

            job = std::move(audioQueue.front());
            audioQueue.pop();
        }

        encode_audio(job);   // 音声エンコーダを触るのはこのスレッドだけ
    }

    audio_flush();
}

//音声エンコード終了処理（途中で失敗していたら何もしない。映像側の close が結果を返す）
void save_encode::audio_flush(){
    if (!audio_enc_ctx || !audio_fifo || failed_) return;
    const int fs = audio_frame_size_;

    // サンプリングレートの変換器（swr）に残っている分を取り出して FIFO へ（44.1 → 48kHz などで数 ms 分残っている）
    if (swr_enc) {
        const int ch  = audio_enc_ctx->ch_layout.nb_channels;
        const int max = int(swr_get_out_samples(swr_enc, 0));
        if (max > 0) {
            uint8_t** converted = nullptr;
            if (av_samples_alloc_array_and_samples(&converted, nullptr, ch, max, audio_enc_ctx->sample_fmt, 0) >= 0) {
                const int out = swr_convert(swr_enc, converted, max, nullptr, 0);
                if (out > 0 && av_audio_fifo_write(audio_fifo, (void**)converted, out) < out)
                    fail(QStringLiteral("メモリ不足（音声）"));
                av_freep(&converted[0]);
                av_freep(&converted);
            }
        }
        if (failed_) return;
        // 取り出した分で 1 フレーム以上たまったら、いつもの長さで吐き出す
        while (av_audio_fifo_size(audio_fifo) >= fs) {
            AVFrame* frame = alloc_audio_frame(fs);
            if (!frame) return;
            if (av_audio_fifo_read(audio_fifo, (void**)frame->data, fs) < fs) {
                av_frame_free(&frame);
                fail(QStringLiteral("音声の読み出しエラー"));
                return;
            }
            frame->pts = audio_pts;
            audio_pts += (int)(((double)fs)*(VideoInfo.fps/encodeSettings.save_fps));
            send_audio(frame);
            av_frame_free(&frame);
        }
    }

    const int remain = av_audio_fifo_size(audio_fifo);

    if (remain > 0) {
        AVFrame* f = alloc_audio_frame(fs);
        if (!f) return;
        // FIFO → frame、不足分は無音
        if (av_audio_fifo_read(audio_fifo, (void**)f->data, remain) < remain) {
            av_frame_free(&f);
            fail(QStringLiteral("音声の読み出しエラー"));
            return;
        }
        av_samples_set_silence(f->data, remain, fs - remain,
                               audio_enc_ctx->ch_layout.nb_channels, audio_enc_ctx->sample_fmt);
        f->pts = audio_pts;
        audio_pts += remain; // ★ 実サンプル数で進める
        send_audio(f);
        av_frame_free(&f);
    }

    // NULL frame で drain
    send_audio(nullptr);
}
