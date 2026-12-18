#include "src/videoprocess/cpudecode.h"

// ===============================
// mp4 CPUデコード
// ===============================

// ffmpeg初期化（CPU）
bool cpudecode::initialized_ffmpeg()
{
    //最初にGPU設定
    if (cudaSetDevice(g_openglDeviceID) != cudaSuccess) {
        return fail_open(QStringLiteral("表示用 GPU を選べません（%1）").arg(QString::fromUtf8(cudaGetErrorString(cudaGetLastError()))));
    }

    packet = av_packet_alloc();
    int ret;

    // ------------------------
    // ファイルを開く
    // ------------------------
    ret = avformat_open_input(&fmt_ctx, input_filename, nullptr, nullptr);
    if (ret < 0) {
        return fail_open(QStringLiteral("ファイルを開けません（%1）")
        .arg(ffmpegErrStr(ret)));
    }

    // ------------------------
    // ストリーム情報取得
    // ------------------------
    ret = avformat_find_stream_info(fmt_ctx, nullptr);
    if (ret < 0) {
        return fail_open(QStringLiteral("ファイルの情報を読み取れません（%1）")
        .arg(ffmpegErrStr(ret)));
    }

    // ------------------------
    // 映像ストリーム検索
    // ------------------------
    int video_stream_index = -1;
    for (unsigned i = 0; i < fmt_ctx->nb_streams; i++) {   // カバー画像（attached pic）は映像に数えない
        if (fmt_ctx->streams[i]->codecpar->codec_type == AVMEDIA_TYPE_VIDEO
            && !(fmt_ctx->streams[i]->disposition & AV_DISPOSITION_ATTACHED_PIC)) {
            video_stream_index = i;
            break;
        }
    }

    if (video_stream_index == -1) {
        return fail_open(QStringLiteral("映像が入っていません"));
    }

    // ------------------------
    // bit depth 判定（CPU）
    // ------------------------
    AVCodecParameters* par = fmt_ctx->streams[video_stream_index]->codecpar;

    if (par->codec_id == AV_CODEC_ID_HEVC ||
        par->codec_id == AV_CODEC_ID_H264 ||
        par->codec_id == AV_CODEC_ID_AV1) {

        if (par->format == AV_PIX_FMT_YUV420P10 ||
            par->format == AV_PIX_FMT_P010) {
            VideoInfo.bitdepth = 10;
        } else {
            VideoInfo.bitdepth = 8;
        }
    }

    qDebug() << "bitdepth:" << VideoInfo.bitdepth;

    // ------------------------
    // デコーダ作成（CPU）
    // ------------------------
    {
        VideoDecorder dec;

        //リングバッファフレーム作成
        dec.hw_frames.resize(ringSize);
        for (int j = 0; j < ringSize; j++) {
            dec.hw_frames[j] = av_frame_alloc();
            if (!dec.hw_frames[j]) {
                return fail_open(QStringLiteral("メモリが足りません（av_frame_alloc）"));
            }
        }

        dec.stream_index = video_stream_index;
        AVCodecParameters* codecpar =
            fmt_ctx->streams[video_stream_index]->codecpar;

        const char* codec_name =
            avcodec_get_name(codecpar->codec_id);

        const char* decoder_name = selectDecoder(codec_name);
        if (!decoder_name) {
            return fail_open(QStringLiteral("未対応のコーデックです（%1）")
            .arg(codec_name));
        }

        dec.decoder = avcodec_find_decoder_by_name(decoder_name);
        if (!dec.decoder) {
            return fail_open(QStringLiteral("デコーダが見つかりません（%1）")
            .arg(decoder_name));
        }

        dec.codec_ctx = avcodec_alloc_context3(dec.decoder);
        if (!dec.codec_ctx) {
            return fail_open(QStringLiteral("メモリが足りません（avcodec_alloc_context3）"));
        }

        ret = avcodec_parameters_to_context(dec.codec_ctx, codecpar);
        if (ret < 0) {
            return fail_open(QStringLiteral("デコーダを準備できません（%1）")
            .arg(ffmpegErrStr(ret)));
        }

        // CPU デコード（hw_device_ctx は alloc 時点で null）
        dec.codec_ctx->pkt_timebase =
            fmt_ctx->streams[video_stream_index]->time_base;

        // 並列デコード（どのコーデックも。thread_count の既定は 1 なので、指定しないと libdav1d・HEVC は 1 スレッドで動く。
        //   以前は H.264 だけで、16K の AV1 は 1 コマに秒単位かかっていた。docs/DECODE_CORE.md 4.2）
        dec.codec_ctx->thread_count = 0;          // auto
        dec.codec_ctx->thread_type  = FF_THREAD_FRAME;

        ret = avcodec_open2(dec.codec_ctx, dec.decoder, nullptr);
        if (ret < 0) {
            return fail_open(QStringLiteral("デコーダを開けません（%1: %2）")
            .arg(decoder_name)
                .arg(ffmpegErrStr(ret)));
        }

        vd.push_back(dec);
    }

    // ------------------------
    // 動画情報取得
    // ------------------------
    VideoInfo.fps = getFrameRate(fmt_ctx, vd[0].stream_index);

    double time_base_d =
        av_q2d(fmt_ctx->streams[vd[0].stream_index]->time_base);

    VideoInfo.pts_per_frame =
        1.0 / (VideoInfo.fps * time_base_d);

    qDebug() << "1フレームのPTS数:" << VideoInfo.pts_per_frame;

    // ★ 欠番の多いファイルでは avg_frame_rate が下振れする。実測で補正する。
    fix_frame_grid(vd[0].stream_index, time_base_d);

    if (!get_last_frame_pts()) return false;   // 理由は get_last_frame_pts が入れる

    // ------------------------
    // デコードモード
    // ------------------------
    VideoInfo.decode_mode   = "Tiled Multi-Stream:stream_x1(tile:1)\n";
    VideoInfo.width_scale  = 1;
    VideoInfo.height_scale = 1;
    set_color_info(par, par->width, par->height);

    // ------------------------
    // YUVプレーンのGPU面を確保
    //   ★ RGBA 化は GUI スレッド（VideoEngine::upload）が全解像度の画像へ直接書く（ゼロコピー）。
    //     消費者が別スレッドなので、上書き事故を防ぐため多面化する。
    // ------------------------
    const int bytesPerSample = (VideoInfo.bitdepth == 10) ? 2 : 1;

    const size_t planeWidthBytes[3] = {
        (size_t)VideoInfo.width * bytesPerSample,
        (size_t)(VideoInfo.width / 2) * bytesPerSample,
        (size_t)(VideoInfo.width / 2) * bytesPerSample
    };
    const int planeHeights[3] = {
        VideoInfo.height,
        VideoInfo.height / 2,
        VideoInfo.height / 2
    };

    if (!planeRing.alloc(planeWidthBytes, planeHeights, 3, Error_String))
        return false;

    Frame.src_mode     = SRC_YUV_PLANE;
    Frame.plane_format = (VideoInfo.bitdepth == 10) ? YUVFMT_YUV420P_10
                                                    : YUVFMT_YUV420P_8;
    Frame.plane_is_be  = 0;

    // ------------------------
    // 音声ストリーム探索
    // ------------------------
    for (unsigned i = 0; i < fmt_ctx->nb_streams; i++) {
        if (fmt_ctx->streams[i]->codecpar->codec_type == AVMEDIA_TYPE_AUDIO) {
            audio_stream_index = i;
            break;
        }
    }

    // 音声（エンコード入力用）。開けなければ音声なしで続ける（decode_thread::open_audio_decoder）
    open_audio_decoder();

    //スライダー設定
    emit send_slider_info();

    // ------------------------
    // 再生初期化
    // ------------------------
    video_play_flag     = true;
    video_reverse_flag  = false;
    slider_No           = 0;

    return true;
}

//デコーダ設定
const char*cpudecode::selectDecoder(const char* codec_name) {
    const char*codec{};
    if (strcmp(codec_name, "h264") == 0) {
        codec="h264";
    } else if (strcmp(codec_name, "hevc") == 0) {
        codec="hevc";
    }else if (strcmp(codec_name, "av1") == 0){
        // FFmpeg の av1 は GPU（hwaccel）が無いとデコードできないので、ソフトウェアの libdav1d があればそちら
        codec = avcodec_find_decoder_by_name("libdav1d") ? "libdav1d" : "av1";
    }else{
        codec=nullptr;
    }
    // ★ nullptr を std::string へ代入してはいけない（未定義動作）。
    //   対応していないコーデックのときは表示名を変えずに返す。
    //   呼び出し側は戻り値の null を見てエラーにする。
    if (codec) VideoInfo.Codec = codec;
    return codec;
}

//GPUへアップロード（★ゼロコピー：RGBA化はGUIスレッドで行う）
void cpudecode::publish_frame(){
    const int bytesPerSample = (VideoInfo.bitdepth == 10) ? 2 : 1;
    AVFrame* f = vd[0].hw_frames[ringNo];

    // 取れていないコマ（終端でデコーダが空だった等）は送らない。前のコマを送り直してハンドシェイクだけ回す
    if (!f || !f->data[0]) {
        if (Frame.d_plane[0] != nullptr) {
            ++inflight_frames;
            emit send_decode_image(Frame, true, video_reverse_flag);
        }
        return;
    }

    // ★ 書き込む前にリングのslotを確定させる。
    //   emit 済みの前フレームは別の面を指しているので上書きされない。
    planeRing.select(Frame);
    cudaGetLastError();   // 前の呼び出しの残りを消す（下の転送の失敗の判定を、この転送の結果だけにする）

    // GPUアップロード
    //   cudaMemcpy2D(同期版) はホストに対して同期なので、
    //   戻った時点でデータはデバイス上にある。
    //   → GUIスレッドが後から起動するカーネルからは必ず見える。
    //   従来あったダミーカーネル + イベント同期は不要なので削除した。
    cudaMemcpy2D(Frame.d_plane[0], Frame.plane_pitch[0],
                 f->data[0], f->linesize[0],
                 VideoInfo.width * bytesPerSample,
                 VideoInfo.height,
                 cudaMemcpyHostToDevice);

    cudaMemcpy2D(Frame.d_plane[1], Frame.plane_pitch[1],
                 f->data[1], f->linesize[1],
                 (VideoInfo.width / 2) * bytesPerSample,
                 VideoInfo.height / 2,
                 cudaMemcpyHostToDevice);

    cudaMemcpy2D(Frame.d_plane[2], Frame.plane_pitch[2],
                 f->data[2], f->linesize[2],
                 (VideoInfo.width / 2) * bytesPerSample,
                 VideoInfo.height / 2,
                 cudaMemcpyHostToDevice);

    // 転送の失敗（GPU のエラー）。同期版 cudaMemcpy2D の失敗は直後の cudaGetLastError に出る。続けられないので止める
    if (const cudaError_t ce = cudaGetLastError(); ce != cudaSuccess) {
        fail_decode(QStringLiteral("GPU への転送に失敗しました（%1）").arg(QString::fromUtf8(cudaGetErrorString(ce))));
        return;
    }

    // 変換に必要な情報をフレームに載せる
    Frame.src_mode     = SRC_YUV_PLANE;
    Frame.plane_format = (VideoInfo.bitdepth == 10) ? YUVFMT_YUV420P_10
                                                    : YUVFMT_YUV420P_8;
    Frame.plane_is_be  = (f->format == AV_PIX_FMT_YUV420P10BE);

    // フレーム番号と時刻（基底で共通化。0 除算と NOPTS もそこでふさいでいる）
    advance_frame_no(vd[0].hw_frames[ringNo]->best_effort_timestamp);

    //リングを回す
    ringNo++;
    if(ringNo>=ringSize) ringNo = 0;

    // ★ 追い越し検出：GUIが消費する前に YuvPlaneRing を一周していないか
    //   （こちらの実効段数は planeRing の RING_SIZE）
    {
        const int n = ++inflight_frames;
        if (n >= YuvPlaneRing::RING_SIZE) {
            qWarning() << "[cpudecode] PLANE RING OVERRUN inflight =" << n
                       << "/" << YuvPlaneRing::RING_SIZE
                       << " FrameNo =" << Frame.FrameNo;
        }
    }

    stamp_frame_times();   // 表示の計測
    emit send_decode_image(Frame,false,video_reverse_flag);

    // ★ emit の後に次の面へ。
    //   GUIスレッドは今 emit した面を読むので、ここで進めておかないと
    //   次フレームが同じ面を踏む。
    planeRing.advance();
}
