#include "src/videoprocess/avidecode.h"
extern "C" {
#include <libavutil/pixdesc.h>   // av_get_pix_fmt_name（未対応の画素形式の表示）
}


// ===============================
// avi CPUデコード
// ===============================

// ffmpeg初期化（CPU）
bool avidecode::initialized_ffmpeg()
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
    // デコーダ作成（CPU）
    // ------------------------
    {
        VideoDecorder dec{};

        //リングバッファフレーム作成
        dec.hw_frames.resize(ringSize);
        for (int j = 0; j < ringSize; j++) {
            dec.hw_frames[j] = av_frame_alloc();
            if (!dec.hw_frames[j]) {
                return fail_open(QStringLiteral("メモリが足りません（av_frame_alloc）"));
            }
        }

        dec.stream_index = video_stream_index;
        AVCodecParameters* codecpar = fmt_ctx->streams[video_stream_index]->codecpar;

        // ★ decoder を必ず取得する
        dec.decoder = avcodec_find_decoder(codecpar->codec_id);
        if (!dec.decoder) {
            return fail_open(QStringLiteral("デコーダが見つかりません（%1）").arg(avcodec_get_name(codecpar->codec_id)));
        }

        // ★ 情報オーバーレイの「Decorder:」表示用。
        //   設定しないと前に開いたファイルの値が残ったままになる。
        VideoInfo.Codec = dec.decoder->name;

        dec.codec_ctx = avcodec_alloc_context3(dec.decoder);
        if (!dec.codec_ctx) {
            return fail_open(QStringLiteral("メモリが足りません（avcodec_alloc_context3）"));
        }

        ret = avcodec_parameters_to_context(dec.codec_ctx, codecpar);
        if (ret < 0) {
            return fail_open(QStringLiteral("デコーダを準備できません（%1）")
            .arg(ffmpegErrStr(ret)));
        }

        // ★ rawvideo は pix_fmt を上書きせず container の値を尊重する
        dec.codec_ctx->thread_count = 0;          // auto
        dec.codec_ctx->thread_type  = FF_THREAD_FRAME;
        dec.codec_ctx->pkt_timebase =fmt_ctx->streams[video_stream_index]->time_base;

        ret = avcodec_open2(dec.codec_ctx, dec.decoder, nullptr);
        if (ret < 0) {
            return fail_open(QStringLiteral("デコーダを開けません（%1）")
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

    // ------------------------
    // YUVプレーンのGPU面を確保
    //   ★ RGBA 化は GUI スレッド（VideoEngine::upload）が全解像度の画像へ直接書く（ゼロコピー）。
    //     消費者が別スレッドなので、上書き事故を防ぐため多面化する。
    // ------------------------
    size_t planeWidthBytes[3] = {};
    int    planeHeights[3]    = {};
    int    nplanes            = 0;

    AVCodecParameters* par = fmt_ctx->streams[video_stream_index]->codecpar;
    set_color_info(par, par->width, par->height);

    if(par->format==AV_PIX_FMT_UYVY422){
        VideoInfo.bitdepth = 8;
        Frame.plane_format = YUVFMT_UYVY422_8;
        nplanes = 1;                                  // packed
        planeWidthBytes[0] = (size_t)VideoInfo.width * 2;
        planeHeights[0]    = VideoInfo.height;
    }else if(par->format==AV_PIX_FMT_YUV420P){
        VideoInfo.bitdepth = 8;
        Frame.plane_format = YUVFMT_YUV420P_8;
        nplanes = 3;
        planeWidthBytes[0] = (size_t)VideoInfo.width;
        planeWidthBytes[1] = (size_t)VideoInfo.width / 2;
        planeWidthBytes[2] = (size_t)VideoInfo.width / 2;
        planeHeights[0]    = VideoInfo.height;
        planeHeights[1]    = VideoInfo.height / 2;
        planeHeights[2]    = VideoInfo.height / 2;
    }
    else if(par->format==AV_PIX_FMT_YUV420P10){
        VideoInfo.bitdepth = 10;
        Frame.plane_format = YUVFMT_YUV420P_10;
        nplanes = 3;
        planeWidthBytes[0] = (size_t)VideoInfo.width * 2;
        planeWidthBytes[1] = (size_t)(VideoInfo.width / 2) * 2;
        planeWidthBytes[2] = (size_t)(VideoInfo.width / 2) * 2;
        planeHeights[0]    = VideoInfo.height;
        planeHeights[1]    = VideoInfo.height / 2;
        planeHeights[2]    = VideoInfo.height / 2;
    }else if(par->format==AV_PIX_FMT_YUV422P){
        VideoInfo.bitdepth = 8;
        Frame.plane_format = YUVFMT_YUV422P_8;
        nplanes = 3;
        planeWidthBytes[0] = (size_t)VideoInfo.width;
        planeWidthBytes[1] = (size_t)VideoInfo.width / 2;
        planeWidthBytes[2] = (size_t)VideoInfo.width / 2;
        planeHeights[0]    = VideoInfo.height;
        planeHeights[1]    = VideoInfo.height;
        planeHeights[2]    = VideoInfo.height;
    }else if(par->format==AV_PIX_FMT_YUV422P10){
        VideoInfo.bitdepth = 10;
        Frame.plane_format = YUVFMT_YUV422P_10;
        nplanes = 3;
        planeWidthBytes[0] = (size_t)VideoInfo.width * 2;
        planeWidthBytes[1] = (size_t)(VideoInfo.width / 2) * 2;
        planeWidthBytes[2] = (size_t)(VideoInfo.width / 2) * 2;
        planeHeights[0]    = VideoInfo.height;
        planeHeights[1]    = VideoInfo.height;
        planeHeights[2]    = VideoInfo.height;
    }else if(par->format==AV_PIX_FMT_GBRP10){
        VideoInfo.bitdepth = 10;
        Frame.plane_format = YUVFMT_GBRP_10;
        nplanes = 3;                                  // plane[0]=G, [1]=B, [2]=R
        for (int p = 0; p < 3; p++) {
            planeWidthBytes[p] = (size_t)VideoInfo.width * 2;
            planeHeights[p]    = VideoInfo.height;
        }
    }else{
        return fail_open(QStringLiteral("未対応の画素形式です（%1）").arg(QString::fromUtf8(av_get_pix_fmt_name(static_cast<AVPixelFormat>(par->format)))));
    }

    if (!planeRing.alloc(planeWidthBytes, planeHeights, nplanes, Error_String))
        return false;

    Frame.src_mode    = SRC_YUV_PLANE;
    Frame.plane_is_be = 0;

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

//GPUへアップロード（★ゼロコピー：RGBA化はGUIスレッドで行う）
void avidecode::publish_frame(){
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
    //
    //   ★ GBRP10 は data[0]=G, data[1]=B, data[2]=R の順で入っている。
    //      プレーンもその並びのまま格納し、順序の入れ替えは
    //      呼び出し側（VideoEngine::upload）で行う。
    const int W = VideoInfo.width;
    const int H = VideoInfo.height;

    switch (f->format) {
    case AV_PIX_FMT_UYVY422:
        cudaMemcpy2D(Frame.d_plane[0], Frame.plane_pitch[0],
                     f->data[0], f->linesize[0],
                     W * 2, H, cudaMemcpyHostToDevice);
        Frame.plane_format = YUVFMT_UYVY422_8;
        Frame.plane_is_be  = 0;
        break;

    case AV_PIX_FMT_YUV420P:
        cudaMemcpy2D(Frame.d_plane[0], Frame.plane_pitch[0],
                     f->data[0], f->linesize[0], W,     H,     cudaMemcpyHostToDevice);
        cudaMemcpy2D(Frame.d_plane[1], Frame.plane_pitch[1],
                     f->data[1], f->linesize[1], W / 2, H / 2, cudaMemcpyHostToDevice);
        cudaMemcpy2D(Frame.d_plane[2], Frame.plane_pitch[2],
                     f->data[2], f->linesize[2], W / 2, H / 2, cudaMemcpyHostToDevice);
        Frame.plane_format = YUVFMT_YUV420P_8;
        Frame.plane_is_be  = 0;
        break;

    case AV_PIX_FMT_YUV420P10:
        cudaMemcpy2D(Frame.d_plane[0], Frame.plane_pitch[0],
                     f->data[0], f->linesize[0], W * 2,       H,     cudaMemcpyHostToDevice);
        cudaMemcpy2D(Frame.d_plane[1], Frame.plane_pitch[1],
                     f->data[1], f->linesize[1], (W / 2) * 2, H / 2, cudaMemcpyHostToDevice);
        cudaMemcpy2D(Frame.d_plane[2], Frame.plane_pitch[2],
                     f->data[2], f->linesize[2], (W / 2) * 2, H / 2, cudaMemcpyHostToDevice);
        Frame.plane_format = YUVFMT_YUV420P_10;
        Frame.plane_is_be  = 0;   // case ラベルが LE なので常に LE
        break;

    case AV_PIX_FMT_YUV422P:
        cudaMemcpy2D(Frame.d_plane[0], Frame.plane_pitch[0],
                     f->data[0], f->linesize[0], W,     H, cudaMemcpyHostToDevice);
        cudaMemcpy2D(Frame.d_plane[1], Frame.plane_pitch[1],
                     f->data[1], f->linesize[1], W / 2, H, cudaMemcpyHostToDevice);
        cudaMemcpy2D(Frame.d_plane[2], Frame.plane_pitch[2],
                     f->data[2], f->linesize[2], W / 2, H, cudaMemcpyHostToDevice);
        Frame.plane_format = YUVFMT_YUV422P_8;
        Frame.plane_is_be  = 0;
        break;

    case AV_PIX_FMT_YUV422P10:
        cudaMemcpy2D(Frame.d_plane[0], Frame.plane_pitch[0],
                     f->data[0], f->linesize[0], W * 2,       H, cudaMemcpyHostToDevice);
        cudaMemcpy2D(Frame.d_plane[1], Frame.plane_pitch[1],
                     f->data[1], f->linesize[1], (W / 2) * 2, H, cudaMemcpyHostToDevice);
        cudaMemcpy2D(Frame.d_plane[2], Frame.plane_pitch[2],
                     f->data[2], f->linesize[2], (W / 2) * 2, H, cudaMemcpyHostToDevice);
        Frame.plane_format = YUVFMT_YUV422P_10;
        Frame.plane_is_be  = 0;   // case ラベルが LE なので常に LE
        break;

    case AV_PIX_FMT_GBRP10:
        cudaMemcpy2D(Frame.d_plane[0], Frame.plane_pitch[0],
                     f->data[0], f->linesize[0], W * 2, H, cudaMemcpyHostToDevice);  // G
        cudaMemcpy2D(Frame.d_plane[1], Frame.plane_pitch[1],
                     f->data[1], f->linesize[1], W * 2, H, cudaMemcpyHostToDevice);  // B
        cudaMemcpy2D(Frame.d_plane[2], Frame.plane_pitch[2],
                     f->data[2], f->linesize[2], W * 2, H, cudaMemcpyHostToDevice);  // R
        Frame.plane_format = YUVFMT_GBRP_10;
        Frame.plane_is_be  = 0;
        break;

    default:
        // ★ ここで何も出さずに返すと emit が飛ばず、GUI からの
        //   receve_decode_flag が返ってこないので再生が止まったままになる。
        //   前のコマを送り直してハンドシェイクだけ回す。
        qWarning() << "[avidecode] unsupported pixel format:" << f->format;
        if (Frame.d_plane[0] != nullptr) {
            ++inflight_frames;
            emit send_decode_image(Frame, true, video_reverse_flag);
        }
        return;
    }

    // 転送の失敗（GPU のエラー）。同期版 cudaMemcpy2D の失敗は直後の cudaGetLastError に出る。続けられないので止める
    if (const cudaError_t ce = cudaGetLastError(); ce != cudaSuccess) {
        fail_decode(QStringLiteral("GPU への転送に失敗しました（%1）").arg(QString::fromUtf8(cudaGetErrorString(ce))));
        return;
    }

    Frame.src_mode = SRC_YUV_PLANE;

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
            qWarning() << "[avidecode] PLANE RING OVERRUN inflight =" << n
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
