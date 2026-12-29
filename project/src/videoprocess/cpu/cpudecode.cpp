#include "src/videoprocess/cpu/cpudecode.h"
#include "src/videoprocess/cpu/pixfmt_layout.h"
#include "src/videoprocess/common/stream_info.h"
extern "C" {
#include <libavutil/cpu.h>
#include <libavutil/imgutils.h>
#include <libavutil/pixdesc.h>
#include <libswscale/swscale.h>
}
#include <algorithm>

// ===============================
// CPU デコード
// ===============================

cpudecode::~cpudecode()
{
    // ページ固定の池を外す。フレーム並列の作業スレッドがまだコマを作っていることがあるので、flush で終わるのを待ってから
    if (!vd.empty() && vd[0].codec_ctx) {
        if (vd[0].codec_ctx->codec && vd[0].codec_ctx->internal) avcodec_flush_buffers(vd[0].codec_ctx);
        pinned_.detach(vd[0].codec_ctx);
    }
    sws_freeContext(sws_);
    av_frame_free(&swsFrame_);
}

// 動画情報の Decode Mode の文字列（経路の名前。swscale を通すときはその向きを付ける）
QString cpudecode::decode_mode_text(const QString& sws) const
{
    QString t = decode_mode_name();
    if (!sws.isEmpty()) t += " + " + sws;
    return t + "\n";
}

// 入力を開く（連番は seqdecode が最初の画像を image2 で開く）
int cpudecode::open_input()
{
    return avformat_open_input(&fmt_ctx, input_filename, nullptr, nullptr);
}

int cpudecode::read_stream_info()
{
    return readStreamInfo(fmt_ctx);
}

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
    ret = open_input();
    if (ret < 0) {
        return fail_open(QStringLiteral("ファイルを開けません（%1）").arg(ffmpegErrStr(ret)));
    }

    ret = read_stream_info();
    if (ret < 0) {
        return fail_open(QStringLiteral("ファイルの情報を読み取れません（%1）").arg(ffmpegErrStr(ret)));
    }

    // ------------------------
    // 映像ストリーム検索（カバー画像 = attached pic は映像に数えない）
    // ------------------------
    int video_stream_index = -1;
    for (unsigned i = 0; i < fmt_ctx->nb_streams; i++) {
        if (fmt_ctx->streams[i]->codecpar->codec_type == AVMEDIA_TYPE_VIDEO
            && !(fmt_ctx->streams[i]->disposition & AV_DISPOSITION_ATTACHED_PIC)) {
            video_stream_index = i;
            break;
        }
    }
    if (video_stream_index == -1) {
        return fail_open(QStringLiteral("映像が入っていません"));
    }
    AVCodecParameters* par = fmt_ctx->streams[video_stream_index]->codecpar;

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

        // デコーダは FFmpeg が選ぶ。AV1 だけは FFmpeg の av1 が GPU（hwaccel）無しではデコードできないので、
        //   ソフトウェアの libdav1d があればそちら
        dec.decoder = nullptr;
        if (par->codec_id == AV_CODEC_ID_AV1) dec.decoder = avcodec_find_decoder_by_name("libdav1d");
        if (!dec.decoder) dec.decoder = avcodec_find_decoder(par->codec_id);
        if (!dec.decoder) {
            return fail_open(QStringLiteral("デコーダが見つかりません（%1）").arg(avcodec_get_name(par->codec_id)));
        }
        // 情報オーバーレイの「Decoder」（設定しないと前に開いたファイルの値が残る）
        VideoInfo.Codec = dec.decoder->name;

        dec.codec_ctx = avcodec_alloc_context3(dec.decoder);
        if (!dec.codec_ctx) {
            return fail_open(QStringLiteral("メモリが足りません（avcodec_alloc_context3）"));
        }
        ret = avcodec_parameters_to_context(dec.codec_ctx, par);
        if (ret < 0) {
            return fail_open(QStringLiteral("デコーダを準備できません（%1）").arg(ffmpegErrStr(ret)));
        }
        dec.codec_ctx->pkt_timebase = fmt_ctx->streams[video_stream_index]->time_base;

        // 並列デコード（どのコーデックも。thread_count の既定は 1 なので、指定しないと libdav1d・HEVC は 1 スレッドで動く。
        //   以前は H.264 だけで、16K の AV1 は 1 コマに秒単位かかっていた）
        dec.codec_ctx->thread_count = 0;          // auto
        dec.codec_ctx->thread_type  = FF_THREAD_FRAME;

        // コマの置き場をページ固定メモリにする（GPU への転送が 3GB/s → PCIe の速さ。pinned_frames.h）。
        //   1 コマが大きい（8K の float で 400MB）と、デコード中のコマ（スレッドの数）＋リングの分で上限を超えるので、
        //   その素材だけスレッドを減らして収める（超えた分は普通のメモリになり、そのコマの転送が遅くなる）
        pinned_.attach(dec.codec_ctx, g_openglDeviceID);
        if (par->format != AV_PIX_FMT_NONE && par->width > 0 && par->height > 0) {
            const int64_t frameBytes = av_image_get_buffer_size(static_cast<AVPixelFormat>(par->format), par->width, par->height, 64);
            const int     autoThreads = std::min(16, av_cpu_count() + 1);   // FFmpeg の auto と同じ
            const int64_t budget = PinnedFramePool::budgetBytes();
            const int     extra = ringSize + 3;                             // リング・転送中・並べ替えの分
            QString note = QString("スレッド %1（auto）").arg(autoThreads);
            if (frameBytes > 0 && frameBytes * (autoThreads + extra) > budget) {
                const int fit = int(budget / frameBytes) - extra;
                if (fit >= 2) {
                    dec.codec_ctx->thread_count = fit;
                    note = QString("スレッド %1 → %2（上限に収める）").arg(autoThreads).arg(fit);
                } else {
                    note = QString("スレッド %1（1 コマが大きく上限に収まらない。収まらない分は普通のメモリ）").arg(autoThreads);
                }
            }
            qDebug().noquote() << QString("[cpudecode] ページ固定メモリ: 1 コマ %1 MB・上限 %2 GB・%3")
                                      .arg(frameBytes / 1e6, 0, 'f', 0).arg(budget / 1073741824.0, 0, 'f', 1).arg(note);
        }

        ret = avcodec_open2(dec.codec_ctx, dec.decoder, nullptr);
        if (ret < 0) {
            return fail_open(QStringLiteral("デコーダを開けません（%1: %2）").arg(dec.decoder->name).arg(ffmpegErrStr(ret)));
        }
        vd.push_back(dec);
    }

    // 大きさはデコーダを開いた後に埋める（FFmpeg の上限を超える大きさを渡すと avcodec_open2 が失敗する）
    if (!fill_missing_size(par)) return false;

    // ------------------------
    // 動画情報取得
    // ------------------------
    VideoInfo.fps = getFrameRate(fmt_ctx, vd[0].stream_index);
    const double time_base_d = av_q2d(fmt_ctx->streams[vd[0].stream_index]->time_base);
    VideoInfo.pts_per_frame = 1.0 / (VideoInfo.fps * time_base_d);
    qDebug() << "1フレームのPTS数:" << VideoInfo.pts_per_frame;

    // ★ 欠番の多いファイルでは avg_frame_rate が下振れする。実測で補正する。
    fix_frame_grid(vd[0].stream_index, time_base_d);

    if (!get_last_frame_pts()) return false;   // 理由は get_last_frame_pts が入れる

    VideoInfo.decode_mode  = decode_mode_text(QString());   // swscale を通すときは setup_planes が書き直す
    VideoInfo.width_scale  = 1;
    VideoInfo.height_scale = 1;
    set_color_info(par, par->width, par->height);

    // ------------------------
    // プレーンの読み方と GPU の面（RGBA 化は GUI スレッドが全解像度の画像へ直接書く。消費者が別スレッドなので多面化する）
    //   入れ物に画素形式が書いていない素材は、最初のコマで決める（publish_frame）
    // ------------------------
    if (par->format != AV_PIX_FMT_NONE && !setup_planes(par->format)) return fail_open(Error_String);
    Frame.src_mode = SRC_CPU_PLANES;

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

// 画素形式の読み方を決めて GPU の面を確保する。直接読めなければ swscale で読める形式へ並べ替える（sws_target_for）
bool cpudecode::setup_planes(int pixfmt)
{
    const int W = VideoInfo.width, H = VideoInfo.height;
    const char* name = av_get_pix_fmt_name(static_cast<AVPixelFormat>(pixfmt));
    sws_freeContext(sws_);   // 決め直すとき（開くときの形式と最初のコマが違った）
    sws_ = nullptr;
    av_frame_free(&swsFrame_);
    int uploadFmt = pixfmt;
    if (!layout_from_pixfmt(pixfmt, W, H, layout_, rowBytes_)) {
        uploadFmt = sws_target_for(pixfmt);
        if (uploadFmt == AV_PIX_FMT_NONE || !layout_from_pixfmt(uploadFmt, W, H, layout_, rowBytes_)) {
            Error_String = QStringLiteral("未対応の画素形式です（%1）").arg(QString::fromUtf8(name ? name : "?"));
            return false;
        }
        sws_ = sws_getContext(W, H, static_cast<AVPixelFormat>(pixfmt), W, H, static_cast<AVPixelFormat>(uploadFmt),
                              SWS_POINT | SWS_ACCURATE_RND | SWS_FULL_CHR_H_INT | SWS_FULL_CHR_H_INP, nullptr, nullptr, nullptr);
        swsFrame_ = av_frame_alloc();
        if (swsFrame_) {
            swsFrame_->format = uploadFmt;
            swsFrame_->width  = W;
            swsFrame_->height = H;
        }
        if (!sws_ || !swsFrame_ || av_frame_get_buffer(swsFrame_, 0) < 0) {
            Error_String = QStringLiteral("画素形式を変換できません（%1）").arg(QString::fromUtf8(name ? name : "?"));
            return false;
        }
    }

    if (!uses_alpha()) layout_.a = PlaneComp();

    size_t widthBytes[3] = {};
    int    heights[3]    = {};
    for (int p = 0; p < layout_.planes; p++) { widthBytes[p] = rowBytes_[p]; heights[p] = layout_.rows[p]; }
    if (uses_upload_ring() && !uploadRing.alloc(widthBytes, heights, layout_.planes, Error_String)) return false;

    // 情報の表示（Bit Depth）: 素材の値のビット数
    const AVPixFmtDescriptor* d = av_pix_fmt_desc_get(static_cast<AVPixelFormat>(pixfmt));
    VideoInfo.bitdepth = d ? d->comp[0].depth : 8;
    planesFmt_ = pixfmt;
    // 動画情報の Decode Mode: 直接読む → "CPU (FFmpeg)"、並べ替える → "CPU (FFmpeg) + swscale (pal8 → bgra)"
    VideoInfo.decode_mode = decode_mode_text(sws_ ? QString("swscale (%1 → %2)")
                                                        .arg(QString::fromUtf8(name ? name : "?"))
                                                        .arg(QString::fromUtf8(av_get_pix_fmt_name(static_cast<AVPixelFormat>(uploadFmt))))
                                                  : QString());

    static const char* kinds[] = { "?", "YUV", "RGB", "GRAY" };
    QString comps;   // 成分ごとの読み方（プレーン・1 画素のバイト数・先頭からのバイト・ずらすビット・ビット数・語のバイト数）
    for (int i = 0; i < (layout_.kind == PLK_GRAY ? 1 : 3); i++) {
        const PlaneComp& c = layout_.c[i];
        comps += QString(" c%1=p%2/s%3/o%4/sh%5/d%6/b%7").arg(i).arg(c.plane).arg(c.step).arg(c.offset).arg(c.shift).arg(c.depth).arg(c.bytes);
    }
    qDebug().noquote() << QString("[cpudecode] 読み方:%1 間引き=%2,%3 BE=%4 sizeof(PlaneLayout)=%5")
                              .arg(comps).arg(layout_.log2_cw).arg(layout_.log2_ch).arg(layout_.is_be).arg(sizeof(PlaneLayout));
    qDebug().noquote() << QString("[cpudecode] 画素形式 %1 → %2（%3・%4bit%5・%6 面・%7）")
                              .arg(QString::fromUtf8(name ? name : "?"))
                              .arg(sws_ ? QString("swscale で %1 へ並べ替えて読む").arg(av_get_pix_fmt_name(static_cast<AVPixelFormat>(uploadFmt)))
                                        : QStringLiteral("直接読む"))
                              .arg(kinds[layout_.kind]).arg(layout_.c[0].depth).arg(layout_.is_float ? " 浮動小数" : "")
                              .arg(layout_.planes).arg(layout_.wants16() ? "RGBA16" : "RGBA8");
    return true;
}

//GPUへアップロード（★ゼロコピー：RGBA化はGUIスレッドで行う）
void cpudecode::publish_frame(){
    AVFrame* f = vd[0].hw_frames[ringNo];

    // 取れていないコマ（終端でデコーダが空だった等）は送らない。前のコマを送り直してハンドシェイクだけ回す
    if (!f || !f->data[0]) {
        if (Frame.d_plane[0] != nullptr) {
            ++inflight_frames;
            emit send_decode_image(Frame, true, video_reverse_flag);
        }
        return;
    }

    // 画素形式: 開くときに分からなかった・入れ物の値とデコーダの出力が違った（yuv420p と yuvj420p など）ときは、
    //   まだ 1 枚も送っていなければ最初のコマで決め直す。送った後に変わる・大きさが変わる素材は扱わない
    if (f->format != planesFmt_) {
        if (Frame.d_plane[0] != nullptr) {
            fail_decode(QStringLiteral("途中で画素形式が変わる動画には対応していません（%1 → %2）")
                            .arg(av_get_pix_fmt_name(static_cast<AVPixelFormat>(planesFmt_)))
                            .arg(av_get_pix_fmt_name(static_cast<AVPixelFormat>(f->format))));
            return;
        }
        if (!setup_planes(f->format)) { fail_decode(Error_String); return; }
    }
    if (f->width != VideoInfo.width || f->height != VideoInfo.height) {
        fail_decode(QStringLiteral("途中で大きさが変わる動画には対応していません（%1x%2 → %3x%4）")
                        .arg(VideoInfo.width).arg(VideoInfo.height).arg(f->width).arg(f->height));
        return;
    }

    // 直接読めない形式は読める形式へ並べ替える（YUV と RGB の間の色の計算はしない。CUDA でまとめてやる）
    const AVFrame* src = f;
    if (sws_) {
        const int r = sws_scale_frame(sws_, swsFrame_, f);
        if (r < 0) { fail_decode(QStringLiteral("画素形式を変換できません（%1）").arg(ffmpegErrStr(r))); return; }
        src = swsFrame_;
    }

    // ★ 書き込む前にリングのslotを確定させる。emit 済みの前フレームは別の面を指しているので上書きされない。
    uploadRing.select(Frame);
    cudaGetLastError();   // 前の呼び出しの残りを消す（下の転送の失敗の判定を、この転送の結果だけにする）

    // GPU へ上げる（同期版の cudaMemcpy2D: 戻った時点でデバイス上にあるので、GUI スレッドが後で起動するカーネルから見える）。
    //   下から上へ並んだコマ（linesize が負。無圧縮の AVI の RGB など）は、メモリの順のまま上げて読むときに行を返す
    PlaneLayout L = layout_;
    L.flip_y = src->linesize[0] < 0 ? 1 : 0;
    for (int p = 0; p < L.planes; p++) {
        const uint8_t* s  = src->data[p];
        int            ls = src->linesize[p];
        if (ls < 0) { s += (ptrdiff_t)(L.rows[p] - 1) * ls; ls = -ls; }
        cudaMemcpy2D(Frame.d_plane[p], Frame.plane_pitch[p], s, ls, rowBytes_[p], L.rows[p], cudaMemcpyHostToDevice);
    }

    // 転送の失敗（GPU のエラー）。同期版 cudaMemcpy2D の失敗は直後の cudaGetLastError に出る。続けられないので止める
    if (const cudaError_t ce = cudaGetLastError(); ce != cudaSuccess) {
        fail_decode(QStringLiteral("GPU への転送に失敗しました（%1）").arg(QString::fromUtf8(cudaGetErrorString(ce))));
        return;
    }

    // 変換に必要な情報をフレームに載せる
    Frame.src_mode     = SRC_CPU_PLANES;
    Frame.plane_layout = L;

    // フレーム番号と時刻（基底で共通化。0 除算と NOPTS もそこでふさいでいる）
    advance_frame_no(f->best_effort_timestamp);

    //リングを回す
    ringNo++;
    if(ringNo>=ringSize) ringNo = 0;

    // ★ 追い越し検出：GUIが消費する前に UploadRing を一周していないか（こちらの実効段数は uploadRing の RING_SIZE）
    {
        const int n = ++inflight_frames;
        if (n >= UploadRing::RING_SIZE) {
            qWarning() << "[cpudecode] PLANE RING OVERRUN inflight =" << n
                       << "/" << UploadRing::RING_SIZE
                       << " FrameNo =" << Frame.FrameNo;
        }
    }

    stamp_frame_times();   // 表示の計測
    emit send_decode_image(Frame,false,video_reverse_flag);

    // ★ emit の後に次の面へ。GUIスレッドは今 emit した面を読むので、ここで進めておかないと次フレームが同じ面を踏む。
    uploadRing.advance();
}

// GPU のメモリにあるコマをそのまま送る（seqdecode の GPU 経路。publish_frame の後半と同じ流れで、上げる先の面へは写さない）。
//   以前は上げる先の面へ GPU の中で写していたが、デコードで GPU が埋まると 1 枚 6〜7ms 待たされた（8K・120fps 指定。2026-12-20）
void cpudecode::publish_device_planes(const uint8_t* src, size_t pitch, int64_t pts)
{
    Frame.d_plane[0]     = const_cast<uint8_t*>(src);
    Frame.plane_pitch[0] = pitch;
    for (int p = 1; p < 3; p++) { Frame.d_plane[p] = nullptr; Frame.plane_pitch[p] = 0; }
    Frame.src_mode     = SRC_CPU_PLANES;
    Frame.plane_layout = layout_;
    advance_frame_no(pts);
    ringNo++;
    if (ringNo >= ringSize) ringNo = 0;
    {
        const int n = ++inflight_frames;
        if (n >= UploadRing::RING_SIZE) {
            qWarning() << "[cpudecode] PLANE RING OVERRUN inflight =" << n << "/" << UploadRing::RING_SIZE << " FrameNo =" << Frame.FrameNo;
        }
    }
    stamp_frame_times();
    emit send_decode_image(Frame, false, video_reverse_flag);
}
