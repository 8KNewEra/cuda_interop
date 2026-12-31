#include "src/videoprocess/encode/save_encode.h"
#include "src/videoprocess/encode/save_encode_common.h"
#include "src/videoprocess/encode/encode_chroma.h"
#include <QDebug>
#include <cmath>
#include <cstring>
#include "cuda_kernels/hdr_color.h"   // HdrTrc
extern "C" {
#include <libavutil/mastering_display_metadata.h>
#include <libavutil/pixdesc.h>
#include <libavutil/spherical.h>
#include <libavutil/stereo3d.h>
}

// ==============================================================
// 生成と破棄
//   コンストラクタの途中で失敗（VRAM 不足、エンコーダを開けない、出力ファイルを開けない等）したら、
//   それまでに確保したものを release_all で全部返してから例外を投げ直す（呼び出し側は catch してエラー表示。
//   返さないと、失敗するたびに VRAM・CUDA のストリーム・イベント・FFmpeg のコンテキストが残り続ける）
//   init の途中のどこで止まっても release_all が後始末できるよう、メンバは全て nullptr / 空から始め、確保したらすぐメンバへ置く
// ==============================================================
save_encode::save_encode(int h,int w,bool srcRgba16_, bool srcHdr, bool hdrGraded, int turn) : turn_(turn), hdrGraded_(hdrGraded) {
    try {
        init(h, w, srcRgba16_, srcHdr);
    } catch (...) {
        qWarning() << "[save_encode] 初期化に失敗したので確保したものを解放する";
        stop_encoder_threads();   // 起動前なら何もしない
        stop_audio_thread();
        release_all(false);
        throw;
    }
}

void save_encode::init(int h,int w,bool srcRgba16_, bool srcHdr) {
    //最初にGPU設定
    cuda_check(cudaSetDevice(g_openglDeviceID), "GPU の選択");

    // 入力の形式と出力のビット深度（10bit は P010。設定画面と同じ判定 encode_out_10bit）
    srcRgba16 = srcRgba16_;
    out10     = encode_out_10bit(encodeSettings, srcRgba16, srcHdr);
    chroma    = encode_chroma(encodeSettings, out10);
    hdrOut    = encode_keep_hdr(encodeSettings, srcHdr);
    logOut    = encode_keep_log(encodeSettings, srcHdr, VideoInfo.color.logRestorable());
    qDebug() << "[save_encode] 入力" << (logOut ? "RGBA16F（Log に戻す）" : hdrOut ? "RGBA16F（HDR のまま）" : srcRgba16 ? "RGBA16（10bit 経路）" : "RGBA8（8bit 経路）")
             << " 出力" << (out10 ? "10bit" : "8bit") << chromaName(chroma) << av_get_pix_fmt_name(encodePixFmt(chroma, out10));

    // ★ 画像処理インスタンスの生成
    //   これが無いと encode_video() 内の
    //   CUDA_IMG_Proc->encode_rows_*() が nullptr 参照になる。
    //   メンバを触らない実装だと「たまたま動く」ため気づきにくい。
    if (!CUDA_IMG_Proc) {
        CUDA_IMG_Proc = new CUDA_ImageProcess();
    }

    // 書き出す大きさは偶数に切り下げる（4:4:4 でも同じにする。4:2:0 では奇数だと NVENC が偶数に切り上げ、余った列・行に未初期化の値が入る）。
    //   右端 1 列・下端 1 行を捨てる。入力は元の大きさのまま読む（texW_ / texH_）
    texW_ = w;
    texH_ = h;
    width_  = w & ~1;
    height_ = h & ~1;
    if (width_ != w || height_ != h)
        qDebug() << "[save_encode] 幅・高さが奇数なので" << w << "x" << h << "→" << width_ << "x" << height_ << "で書き出す";
    frame_index = 0;
    int ret = 0;

    // ★ 出力の形は最初に確定させる。下のログも分岐も参照する。
    separate_ = encodeSettings.separate_files;

    // ------------------------------------------------------------------
    // ★ B-frame から surfaces / async_depth / ring 段数を決める
    //
    //   【デッドロックの構造】
    //   NVENC は「入力サーフェスを nvenc_surfaces 枚まで受け取り、
    //   出力の準備ができた段階で packet を返す」。B-frame があると
    //   frameIntervalP(= b_frames+1) 段ぶんリオーダのために入力を保持し、
    //   さらに async_depth 段ぶん出力キューに溜めてから返し始める。
    //   その間 AVFrame の参照は返ってこない。
    //
    //   ここでこちらの ring が NVENC の入力プールより小さいと、
    //   NVENC が出力を開始する前にこちらが空き slot 待ちで止まる。
    //   （実測: b_frames=3 で submitted=11 / completed=0 のまま停止）
    //
    //   【解決】不変条件 ring > nvenc_surfaces を必ず満たす。
    //   こうすれば、こちらが詰まる前に必ず NVENC の入力プールが満杯になり、
    //   NVENC は出力を出さざるを得なくなる（出さなければ ffmpeg 本体でも
    //   デッドロックするので、そういう状態は存在しない）。
    //
    //   FFmpeg は nb_surfaces を内部で
    //     FFMAX(4 + frameIntervalP, async_depth + frameIntervalP + 1, 指定値)
    //   のように決めるため、こちらから十分大きい surfaces を明示して
    //   「NVENC が最大何枚掴むか」を確定させてから ring を決める。
    //   （surfaces は出力ビットストリームバッファ等が主なので、
    //     入力が hw frame の場合は増やしてもVRAMをほとんど食わない）
    // ------------------------------------------------------------------
    //   ★ B-frame はまずエンコーダの上限で抑える。
    //     上限を超えると NVENC が出力を開始せず、ring をいくら増やしても
    //     completed=0 のまま停止する（nvenc_max_bframes のコメント参照）。
    const int codec_max_bf = nvenc_max_bframes(encodeSettings.codec);
    const int requested_bf = std::max(0, std::min(kMaxBFrames, encodeSettings.b_frames));

    b_frames_ = std::min(requested_bf, codec_max_bf);

    if (encodeSettings.b_frames != b_frames_) {
        qWarning() << "[save_encode] b_frames" << encodeSettings.b_frames
                   << "-> clamped to" << b_frames_
                   << " (codec =" << encodeSettings.codec
                   << ", NVENC max =" << codec_max_bf << ")";
    }

    const int frameIntervalP = b_frames_ + 1;

    // NVENC 内部のパイプライン段数。
    //   B-frame があるときはリオーダ自体がパイプラインになっており、
    //   こちらもワーカースレッドで並列化しているので ffmpeg 側で
    //   さらに出力を溜める必要はない。1 にして
    //   output_ready() の条件 (nb_ready + nb_pending >= async_depth) を
    //   即座に満たし、最初の packet が出るまでの枚数を減らす。
    //   ★ nvenc_surface_estimate() の中の async と必ず同じ値にすること。
    //   VRAM が足りないとき（compact_ring）は短くする
    async_depth_ = nvenc_async_depth(b_frames_, encodeSettings.compact_ring);

    // ★ 式は __global__.h（設定画面の VRAM 表示と共有）。別計算にしないこと。
    nvenc_surfaces_ = nvenc_surface_estimate(b_frames_, encodeSettings.compact_ring);
    encodeRingSize  = encode_ring_size(b_frames_, encodeSettings.compact_ring);

    // ---- 参考: リングが消費する VRAM を出しておく ----
    {
        const int wt = std::max(1, encodeSettings.width_tile);
        const int ht = std::max(1, encodeSettings.height_tile);
        const int tiles = std::max(1, encodeSettings.encode_tile);
        const double one_mb =
            (double)(width_ / wt) * (double)(height_ / ht) * chromaElemsPerPixel(chroma) * (out10 ? 2 : 1) / (1024.0 * 1024.0);
        // ★ 設定画面の「想定使用 VRAM」と同じ式（encode_pool_mb。P010 は 1 サンプル 2 バイト）
        const int total_mb = encode_pool_mb(width_ / wt, height_ / ht,
                                            encodeRingSize, tiles, out10 ? 2 : 1, chroma);

        qDebug() << "[save_encode] 出力 =" << (separate_ ? "タイルごとに別ファイル" : "1ファイル")
                 << " files =" << (separate_ ? tiles : 1);
        qDebug() << "[save_encode] b_frames =" << b_frames_
                 << " async_depth =" << async_depth_
                 << " frameIntervalP =" << frameIntervalP
                 << " nvenc surfaces =" << nvenc_surfaces_
                 << " ring =" << encodeRingSize << (encodeSettings.compact_ring ? "（VRAM に合わせて短縮）" : "")
                 << " / pool VRAM =" << total_mb << "MB"
                 << "(" << encodeRingSize * tiles << "frames x"
                 << (int)one_mb << "MB )";

        // ★ レート制御とビットレート。ビットレートは「1 本あたり」なので、
        //   ファイル全体の合計はタイル数倍になる。両方出しておく。
        if (encodeSettings.rc_mode == "cqp") {
            qDebug() << "[save_encode] rc = constqp  qp =" << qBound(1, encodeSettings.cq, 51);
        } else if (encodeSettings.rc_mode == "cq") {
            qDebug() << "[save_encode] rc = vbr(CQ)  cq =" << qBound(1, encodeSettings.cq, 51)
                     << " 上限 1本あたり =" << encodeSettings.max_bit_rate / 1000000 << "Mbps"
                     << " / タイル" << tiles << "-> 合計上限 ="
                     << (qint64)encodeSettings.max_bit_rate * tiles / 1000000 << "Mbps";
        } else {
            qDebug() << "[save_encode] rc =" << encodeSettings.rc_mode
                     << " 1本あたり target ="
                     << encodeSettings.target_bit_rate / 1000000 << "Mbps  max ="
                     << encodeSettings.max_bit_rate / 1000000 << "Mbps"
                     << " / タイル" << tiles << "-> 合計 target ="
                     << (qint64)encodeSettings.target_bit_rate * tiles / 1000000 << "Mbps";
        }
    }

    // ★ 別ファイル構成では out.mp4 -> out.tile0.mp4 ... と拡張子の手前へ
    //   差し込む。音声はタイル 0 のファイルにだけ入れる。
    const auto open_fmt = [&](const QString& path) -> AVFormatContext* {
        AVFormatContext* f = nullptr;
        const int r = avformat_alloc_output_context2(
            &f, nullptr, nullptr, path.toUtf8().constData());
        if (r < 0 || !f) throw_text(QStringLiteral("出力形式を作れません（拡張子を確認）"));
        files_.push_back(f);
        return f;
    };

    const auto tile_path = [&](int i) {
        const QString& p = encodeSettings.encode_path;
        const int dot = p.lastIndexOf('.');
        const QString tag = QString(".tile%1").arg(i);
        return (dot < 0) ? (p + tag) : (p.left(dot) + tag + p.mid(dot));
    };

    if (!separate_)
        fmt_ctx = open_fmt(encodeSettings.encode_path);

    // ② Encoder / Stream を複数作る
    //   タイルの本数と並びは cuda_kernels/tile_layout.h（NV12Tiles の配列も kMaxTiles）。GPU の割り当て（tile_gpu_map）はタイル数ぶん要る（開始時に作る）
    if (!tileCountSupported(encodeSettings.encode_tile) ||
        (int)encodeSettings.tile_gpu_map.size() < encodeSettings.encode_tile)
        throw_text(QStringLiteral("タイル数か GPU の割り当てが不正"));
    if (encodeSettings.encode_tile > 1 &&
        (width_ % (2 * encodeSettings.width_tile) != 0 || height_ % (2 * encodeSettings.height_tile) != 0))
        qWarning() << "[save_encode] 1 タイルの幅・高さが偶数になりません（" << width_ << "x" << height_
                   << "を" << encodeSettings.width_tile << "x" << encodeSettings.height_tile
                   << "分割）。書き出したファイルの大きさが変わり、色がにじみます";
    for (int i = 0; i < encodeSettings.encode_tile; i++) {
        ve.emplace_back(std::make_unique<VideoEncoder>());

        // ★ 書き込み先を先に決める。コーデックコンテキストの
        //   AVFMT_GLOBALHEADER 判定がこれを見るので、必ずその前に。
        if (separate_) {
            ve[i]->own_fmt = open_fmt(tile_path(i));
            if (i == 0) fmt_ctx = ve[i]->own_fmt;   // 音声はタイル 0 へ
        }
        ve[i]->fmt = separate_ ? ve[i]->own_fmt : fmt_ctx;

        //CUDAデバイスコンテキスト
        //  別 GPU のタイルは primary_ctx=1 で開く（Runtime API と同じコンテキストにして、
        //  こちらのストリームから AVFrame へ書けるようにする。transfer_remote の条件）
        const int dev = encodeSettings.tile_gpu_map[i];
        for (const GPUInfo& g : g_GPUInfo)   // 設定画面（EncodeController::gpuBlock）が割り振らないので、普通は来ない
            if (g.deviceID == dev && !encodeChromaOk(g, chroma, out10))
                throw_text(QStringLiteral("GPU %1 は %2 を書き出せません").arg(dev).arg(chromaName(chroma)));
        const QString gpuId = QString::number(dev);
        ve[i]->dev = dev;
        bool primaryCtx = false;
        if (dev != g_openglDeviceID) {
            AVDictionary* o = nullptr;
            av_dict_set(&o, "primary_ctx", "1", 0);
            ret = av_hwdevice_ctx_create(&ve[i]->hw_device_ctx, AV_HWDEVICE_TYPE_CUDA, gpuId.toUtf8().data(), o, 0);
            av_dict_free(&o);
            primaryCtx = (ret >= 0);
            if (!primaryCtx) {
                qWarning() << "[save_encode] GPU" << dev << "primary_ctx で開けないのでデバイス間コピーで送る:" << ret;
                if (ve[i]->hw_device_ctx) av_buffer_unref(&ve[i]->hw_device_ctx);
            }
        }
        if (!primaryCtx)
            ret = av_hwdevice_ctx_create(&ve[i]->hw_device_ctx,AV_HWDEVICE_TYPE_CUDA,gpuId.toUtf8().data(),nullptr,0);
        if (ret < 0) throw_text(QStringLiteral("GPU %1 を開けません（%2）").arg(dev).arg(av_err_text(ret)));

        initialized_ffmpeg_hardware_context(i);   // ここで hw_frames.resize() される
        initialized_ffmpeg_codec_context(i);

        // ★ stream 作成だけ
        ve[i]->stream = avformat_new_stream(ve[i]->fmt, nullptr);
        if (!ve[i]->stream) throw_text(QStringLiteral("メモリ不足（映像ストリーム）"));

        ve[i]->stream->time_base = ve[i]->codec_ctx->time_base;
        ve[i]->stream->avg_frame_rate = ve[i]->codec_ctx->framerate;
        ve[i]->stream->r_frame_rate   = ve[i]->codec_ctx->framerate;
        ret = avcodec_parameters_from_context(ve[i]->stream->codecpar, ve[i]->codec_ctx);
        if (ret < 0) throw_text(QStringLiteral("エンコーダの設定を書けません（%1）").arg(av_err_text(ret)));
        copy_light_info(ve[i]->codec_ctx, ve[i]->stream->codecpar);
        if (turn_) {
            AVCodecParameters* cp = ve[i]->stream->codecpar;
            AVPacketSideData* sd = av_packet_side_data_new(&cp->coded_side_data, &cp->nb_coded_side_data, AV_PKT_DATA_DISPLAYMATRIX, 9 * sizeof(int32_t), 0);
            if (!sd) throw_text(QStringLiteral("メモリ不足（向きの印）"));
            turnToMatrix(turn_, reinterpret_cast<int*>(sd->data));
        }
        write_vr_info(ve[i]->fmt, ve[i]->stream->codecpar);

        //Stream作成
        cuda_check(cudaStreamCreateWithFlags(&ve[i]->st, cudaStreamNonBlocking), "CUDA ストリームの作成");

        // 別 GPU のタイル: メインメモリ経由の転送の準備（圧縮するなら XferCodec も）。失敗したらデバイス間コピー
        const bool remote = (dev != g_openglDeviceID);
        if (remote && primaryCtx)
            ve[i]->remoteXfer = init_remote_xfer(*ve[i]);

        // 別 GPU のタイルの中継（変換の書き込み先）。圧縮転送するタイルは変換が詰めた並びへ直接書くので要らない
        if (remote && !ve[i]->codec) {
            const TileSize ts = tileSize();
            for (FrameSlot& fs : ve[i]->hw_frames) {
                cuda_check(cudaMallocPitch(&fs.d_y,  &fs.y_pitch,  ts.yBytes,  ts.h),     "転送の中継の確保");
                cuda_check(cudaMallocPitch(&fs.d_uv, &fs.uv_pitch, ts.uvBytes, ts.uvRows), "転送の中継の確保");
                if (chroma == CHROMA_444)
                    cuda_check(cudaMallocPitch(&fs.d_v, &fs.v_pitch, ts.uvBytes, ts.uvRows), "転送の中継の確保");
            }
        }

        //event作成（ready は記録するストリームの GPU に作る。transfer_remote なら別 GPU の rst）
        //  cudaEventBlockingSync は効果が無かったので付けない（スピン待ちのまま）
        cudaError_t evErr = ve[i]->remoteXfer ? cudaSetDevice(dev) : cudaSuccess;
        for (int j = 0; j < encodeRingSize && evErr == cudaSuccess; j++)
            evErr = cudaEventCreateWithFlags(&ve[i]->hw_frames[j].ready, cudaEventDisableTiming);
        const cudaError_t backErr = cudaSetDevice(g_openglDeviceID);
        cuda_check(evErr, "CUDA イベントの作成");
        cuda_check(backErr, "GPU の選択");

        // ★ パイプライン用の初期化
        ve[i]->pkt = av_packet_alloc();
        if (!ve[i]->pkt) throw_text(QStringLiteral("メモリ不足（パケット）"));
    }

    //音声エンコーダー作成
    //   ★ 「音声を含める」を外しているときは音声ストリーム自体を作らない。
    audio_on_ = (VideoInfo.audio && encodeSettings.audio_enable);
    //   ★ スレッドはヘッダを書き終えてから起こす（下の avio_open などで例外になると、
    //     動いている std::thread が破棄されて std::terminate で落ちるため）
    if(audio_on_){
        init_audio_encoder();
    }

    // ③④ 全ファイルを開いてヘッダを書く
    //     ★ 必ず全 stream（映像 N 本 + 音声）を作り終えてから。
    for (int fi = 0; fi < (int)files_.size(); fi++) {
        AVFormatContext* f = files_[fi];
        const QString p = separate_ ? tile_path(fi) : encodeSettings.encode_path;

        ret = avio_open(&f->pb, p.toUtf8().constData(), AVIO_FLAG_WRITE);
        if (ret < 0) throw_text(QStringLiteral("出力ファイルを開けません（%1）").arg(av_err_text(ret)));
        openedPaths_.push_back(p);   // 失敗したときに消す

        ret = avformat_write_header(f, nullptr);
        if (ret < 0) throw_text(QStringLiteral("ヘッダを書けません（%1）").arg(write_error_text(ret)));
        headersWritten_ = fi + 1;
    }

    //Stream作成
    cuda_check(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "CUDA ストリームの作成");

    //event作成
    cuda_check(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "CUDA イベントの作成");

    // ⑤ ★ ヘッダを書き終えてからワーカー起動（mux 可能になってから）。スレッドの生成に失敗したら、コンストラクタの catch が止めてから解放する
    if(audio_on_){
        audioRunning = true;
        audioThread =
            std::thread(
                &save_encode::audio_loop,
                this
                );
    }
    start_encoder_threads();
}

save_encode::~save_encode() {
    close();
    qDebug() << "save_encode: Destructor called";
}

// 終了処理。呼び出し側は delete の前に呼び、結果（false なら failMessage）を画面に出す。2 回目以降は何もしない
bool save_encode::close()
{
    if (!closed_) {
        closed_ = true;
        // ==========================
        // ① 映像ワーカーを止める
        //    キュー末尾に eos を積むので、投入済みフレームは全部エンコードされ、
        //    NULL frame → EOF まで drain された上で join される
        // ==========================
        stop_encoder_threads();

        // ==========================
        // ② audioスレッド終了とflush処理
        // ==========================
        stop_audio_thread();

        release_all(true);
    }
    return !failed_;
}

// 途中の失敗を記録する（どのスレッドからでも。最初の 1 回の文言を残す）
void save_encode::fail(const QString& msg)
{
    std::lock_guard<std::mutex> lk(failMutex_);
    if (failed_) return;
    failMsg_ = msg;
    failed_ = true;
    qWarning() << "[save_encode] 失敗:" << msg;
}

// CUDA API の戻り値を見る（エンコード中。失敗したら fail して false）
bool save_encode::ck(cudaError_t e, const char* what)
{
    if (e == cudaSuccess) return true;
    cudaGetLastError();
    fail(QStringLiteral("%1に失敗（%2）").arg(QString::fromUtf8(what), QString::fromUtf8(cudaGetErrorString(e))));
    return false;
}

QString save_encode::failMessage() const
{
    std::lock_guard<std::mutex> lk(failMutex_);
    return failMsg_;
}

// ==============================================================
// 全部の解放（デストラクタと、コンストラクタの失敗の両方から。スレッドは止めてから呼ぶ）
//   finalize = true : ファイルを書き終える（trailer）
//   finalize = false: 初期化の失敗。trailer は書かず、開いたファイルは消す（中身はヘッダまで）
//   途中まで確保した状態でも動くこと（nullptr / 空はとばす）
// ==============================================================
void save_encode::release_all(bool finalize)
{
    // ==========================
    // ③ ファイルの終了処理（mux 参加者が全員止まってから）
    // ==========================
    //   ★ 所有は files_ 1 箇所。fmt_ctx と ve[]->own_fmt は同じものを
    //     指すことがあるので、ここで畳んでから両方 null にする。
    for (int fi = 0; fi < (int)files_.size(); fi++) {
        AVFormatContext* f = files_[fi];
        if (!f) continue;
        if (f->pb) avio_flush(f->pb);

        // trailer はヘッダを書けたファイルだけ（書いていないファイルに書くと FFmpeg の中で落ちうる）
        if (finalize && fi < headersWritten_) {
            const int tret = av_write_trailer(f);
            qDebug() << "trailer ret =" << tret;
            if (tret < 0) fail(write_error_text(tret));
        }

        if (f->pb) {
            const int cret = avio_closep(&f->pb);   // 残りを書き出して閉じる（空き不足はここでも出る）
            if (finalize && cret < 0) fail(write_error_text(cret));
        }
        avformat_free_context(f);
    }
    files_.clear();
    if (!finalize)
        for (const QString& p : openedPaths_) QFile::remove(p);
    openedPaths_.clear();
    headersWritten_ = 0;
    fmt_ctx = nullptr;
    for (auto& e : ve) { if (e) { e->fmt = nullptr; e->own_fmt = nullptr; } }

    // ==========================
    // ④ 各メモリ解放
    //    ★ hw_frames.clear() は「全部触り終えた最後」に行う
    // ==========================
    for (size_t i = 0; i < ve.size(); i++) {

        //Streamの残処理を待つ
        if (ve[i]->st) {
            cudaStreamSynchronize(ve[i]->st);
        }
        if (ve[i]->rst) {
            cudaStreamSynchronize(ve[i]->rst);
        }

        for (int j = 0; j < (int)ve[i]->hw_frames.size(); j++) {

            //event削除（transfer_remote のタイルは別 GPU に作ってある）
            if (ve[i]->hw_frames[j].ready) {
                if (ve[i]->remoteXfer) cudaSetDevice(ve[i]->dev);
                cudaEventDestroy(ve[i]->hw_frames[j].ready);
                ve[i]->hw_frames[j].ready = nullptr;
                cudaSetDevice(g_openglDeviceID);
            }

            //中間バッファ解放（primary GPU の場合は AVFrame の中身を指しているので触らない）
            //  dev は GPU を決めた時点で入る（それより前に失敗したタイルは d_y も無い）
            if (ve[i]->dev != g_openglDeviceID) {
                if (ve[i]->hw_frames[j].d_y) {
                    cudaFree(ve[i]->hw_frames[j].d_y);
                    ve[i]->hw_frames[j].d_y = nullptr;
                }
                if (ve[i]->hw_frames[j].d_uv) {
                    cudaFree(ve[i]->hw_frames[j].d_uv);
                    ve[i]->hw_frames[j].d_uv = nullptr;
                }
                if (ve[i]->hw_frames[j].d_v) {
                    cudaFree(ve[i]->hw_frames[j].d_v);
                    ve[i]->hw_frames[j].d_v = nullptr;
                }
            } else {
                ve[i]->hw_frames[j].d_y  = nullptr;
                ve[i]->hw_frames[j].d_uv = nullptr;
                ve[i]->hw_frames[j].d_v  = nullptr;
            }

            //ハードウェアフレームを解放
            if (ve[i]->hw_frames[j].frame) {
                av_frame_free(&ve[i]->hw_frames[j].frame);
                ve[i]->hw_frames[j].frame = nullptr;
            }
        }

        // ★ ここまで触り終えてから clear
        ve[i]->hw_frames.clear();
        release_remote_xfer(*ve[i]);

        //Stream削除
        if (ve[i]->st) {
            cudaStreamDestroy(ve[i]->st);
            ve[i]->st = nullptr;
        }

        //ハードウェアフレームコンテキストを解放
        if (ve[i]->hw_frames_ctx) {
            av_buffer_unref(&ve[i]->hw_frames_ctx);
            ve[i]->hw_frames_ctx = nullptr;
        }
        //コーデックコンテキストを解放
        if (ve[i]->codec_ctx) {
            avcodec_free_context(&ve[i]->codec_ctx);
            ve[i]->codec_ctx = nullptr;
        }
        //ハードウェアデバイスコンテキストを解放
        if (ve[i]->hw_device_ctx) {
            av_buffer_unref(&ve[i]->hw_device_ctx);
            ve[i]->hw_device_ctx = nullptr;
        }
        //パケット解放
        if (ve[i]->pkt) {
            av_packet_free(&ve[i]->pkt);
            ve[i]->pkt = nullptr;
        }
    }
    ve.clear();

    if (audio_enc_ctx){
        avcodec_free_context(&audio_enc_ctx);
    }
    if (swr_enc) {
        swr_free(&swr_enc);
    }
    if (audio_fifo) {
        av_audio_fifo_free(audio_fifo);
        audio_fifo = nullptr;
    }

    //Stream削除
    if(st){
        cudaStreamSynchronize(st);
        cudaStreamDestroy(st);
        st=nullptr;
    }

    //event削除
    if (ev) {
        cudaEventDestroy(ev);
        ev = nullptr;
    }

    delete CUDA_IMG_Proc;
    CUDA_IMG_Proc=nullptr;

    cudaGetLastError();   // 失敗の後始末で出たエラーを次の CUDA 呼び出しへ持ち越さない
    cudaSetDevice(g_openglDeviceID);
}

// ==============================================================
// 色の印と、HDR の明るさの情報（docs/ENCODE_CORE.md 4.1.1）
//   HDR のまま: BT.2020（非定輝度）limited、伝達特性は素材と同じ PQ / HLG（encode_rows_rgba16f_to_p010_kernel の出力）
//   SDR       : BT.709 limited（encode_8bit.cu / encode_10bit.cu の出力）。原色は、SDR 素材なら画素の値を変えていないので素材の印のまま（色の範囲を選んでいれば、その印）
// ==============================================================
//   Log のまま : 素材と同じ行列（BT.2020 か BT.709）の limited、曲線と原色も素材と同じ（encode_rows_rgba16f_to_log_p010_kernel の出力）
static LogEncodeArgs logEncodeArgs(const SourceColor& c)
{
    LogEncodeArgs e = {};
    e.curve = c.log;
    logGamutMatrix(c.logGamut, true, e.fromBt2020);
    const bool wide = c.matrix == YUVMAT_BT2020;
    e.kr = wide ? 0.2627f : 0.2126f;
    e.kb = wide ? 0.0593f : 0.0722f;
    return e;
}

void save_encode::set_color_tags(AVCodecContext* c) const
{
    c->color_range = AVCOL_RANGE_MPEG;
    if (!hdrOut) {
        c->colorspace      = AVCOL_SPC_BT709;
        c->color_primaries = AVCOL_PRI_BT709;
        c->color_trc       = AVCOL_TRC_BT709;
        const auto pri = static_cast<AVColorPrimaries>(VideoInfo.color.primaries);
        if (VideoInfo.color.trc == HDR_TRC_NONE && pri != AVCOL_PRI_UNSPECIFIED && pri != AVCOL_PRI_RESERVED && av_color_primaries_name(pri))
            c->color_primaries = pri;
        return;
    }
    if (logOut) {   // カメラのファイルと同じく、Log であることは書かない（決まった番号が無い）。行列は logEncodeArgs と同じもの
        c->colorspace      = VideoInfo.color.matrix == YUVMAT_BT2020 ? AVCOL_SPC_BT2020_NCL : AVCOL_SPC_BT709;
        const auto pri = static_cast<AVColorPrimaries>(VideoInfo.tag.primaries);
        c->color_primaries = pri != AVCOL_PRI_RESERVED && av_color_primaries_name(pri) ? pri : AVCOL_PRI_UNSPECIFIED;
        c->color_trc       = AVCOL_TRC_UNSPECIFIED;
        return;
    }
    c->colorspace      = AVCOL_SPC_BT2020_NCL;
    c->color_primaries = AVCOL_PRI_BT2020;
    c->color_trc       = VideoInfo.color.trc == HDR_TRC_HLG ? AVCOL_TRC_ARIB_STD_B67 : AVCOL_TRC_SMPTE2084;

    // 素材にあった明るさの情報を引き継ぐ（NVENC が映像の中に書く。入れ物には copy_light_info）。書けなくても続ける
    //   補正をかけたら MaxCLL / MaxFALL は書かない（書き終わるまで正しい値が分からない）。作ったモニターの情報は残す
    const hdrlight::Light& l = VideoInfo.color.light;
    if (l.maxCll > 0 && !hdrGraded_) {
        if (AVFrameSideData* sd = av_frame_side_data_new(&c->decoded_side_data, &c->nb_decoded_side_data,
                                                         AV_FRAME_DATA_CONTENT_LIGHT_LEVEL, sizeof(AVContentLightMetadata), 0)) {
            auto* m = reinterpret_cast<AVContentLightMetadata*>(sd->data);
            m->MaxCLL  = unsigned(l.maxCll);
            m->MaxFALL = unsigned(l.maxFall);
        }
    }
    if (l.masteringMax > 0 && l.white[0] > 0 && l.white[1] > 0) {
        if (AVFrameSideData* sd = av_frame_side_data_new(&c->decoded_side_data, &c->nb_decoded_side_data,
                                                         AV_FRAME_DATA_MASTERING_DISPLAY_METADATA, sizeof(AVMasteringDisplayMetadata), 0)) {
            auto* m = reinterpret_cast<AVMasteringDisplayMetadata*>(sd->data);
            *m = {};
            const auto q = [](double v, int den) { return av_make_q(int(std::lround(v * den)), den); };
            for (int k = 0; k < 2; k++) {
                for (int i = 0; i < 3; i++) m->display_primaries[i][k] = q(l.prim[i][k], 50000);
                m->white_point[k] = q(l.white[k], 50000);
            }
            m->max_luminance = q(l.masteringMax, 10000);
            m->min_luminance = q(l.masteringMin, 10000);
            m->has_primaries = m->has_luminance = 1;
        }
    }
}

void save_encode::copy_light_info(const AVCodecContext* c, AVCodecParameters* par) const
{
    const struct { AVFrameSideDataType from; AVPacketSideDataType to; } kinds[] = {
        { AV_FRAME_DATA_CONTENT_LIGHT_LEVEL,        AV_PKT_DATA_CONTENT_LIGHT_LEVEL },
        { AV_FRAME_DATA_MASTERING_DISPLAY_METADATA, AV_PKT_DATA_MASTERING_DISPLAY_METADATA } };
    for (const auto& k : kinds) {
        const AVFrameSideData* src = av_frame_side_data_get(c->decoded_side_data, c->nb_decoded_side_data, k.from);
        if (!src) continue;
        if (AVPacketSideData* dst = av_packet_side_data_new(&par->coded_side_data, &par->nb_coded_side_data, k.to, src->size, 0))
            std::memcpy(dst->data, src->data, src->size);
    }
}

// VR・立体の記載。書けない形式（魚眼・EAC など）は書かず、名前の目印（vrNameMark）に任せる
//   タイル分割は 1 本ずつが絵の一部なので書かない（ほかのプレーヤーが 1 枚を全体と思って開く）。
//   向きを直す印のある素材も書かない（mkv は両方を書けず、向きのほうが消える）
void save_encode::write_vr_info(AVFormatContext* f, AVCodecParameters* par) const
{
    const VrSource& v = encodeSettings.vr;
    if (!v.on() || turn_ || encodeSettings.encode_tile > 1) return;
    const QByteArray mux(f->oformat->name);
    const bool mp4 = mux == "mp4", mov = mux == "mov";
    // FFmpeg がファイルに書けるものだけを付ける
    AVSphericalMapping m{};
    bool sphere = false;
    if (v.proj == VR_EQUIRECT) {
        // 全周に対する、絵の外側の割合
        const double l = (v.lonLeft / kVrPi + 1.0) * 0.5, w = v.lonSpan / (2.0 * kVrPi);
        const double t = 0.5 - v.latTop / kVrPi,          h = v.latSpan / kVrPi;
        auto fixed = [](double x) { return x < 1e-6 ? 0u : uint32_t(std::llround(std::min(x, 0.999) * 4294967296.0)); };   // 0.32 の固定小数
        m.bound_left = fixed(l);  m.bound_right  = fixed(1.0 - l - w);
        m.bound_top  = fixed(t);  m.bound_bottom = fixed(1.0 - t - h);
        const bool full = !(m.bound_left | m.bound_right | m.bound_top | m.bound_bottom);
        const bool half = std::fabs(l - 0.25) < 1e-4 && std::fabs(w - 0.5) < 1e-4 && !m.bound_top && !m.bound_bottom;
        m.projection = full ? AV_SPHERICAL_EQUIRECTANGULAR : mov ? AV_SPHERICAL_HALF_EQUIRECTANGULAR : AV_SPHERICAL_EQUIRECTANGULAR_TILE;
        sphere = full || half || !mov;   // mov は 360° と 180° だけ
    } else if (v.proj == VR_CUBE && v.poleTurn && !mov) {   // 記載の並びは Google のものだけ（VrSource::poleTurn）
        m.projection = AV_SPHERICAL_CUBEMAP;
        m.padding = uint32_t(v.facePad);
        sphere = true;
    }
    // mov には並びの記載が無い。mp4 は右目が先のものを書けない
    const bool stereo = !mov && !(mp4 && v.stereo != VR_MONO && v.swapEyes) && (sphere || v.stereo != VR_MONO);

    if (sphere) {
        size_t size = 0;
        AVSphericalMapping* d = av_spherical_alloc(&size);
        if (d) *d = m;
        if (!d || !av_packet_side_data_add(&par->coded_side_data, &par->nb_coded_side_data, AV_PKT_DATA_SPHERICAL, d, size, 0)) {
            av_free(d);
            throw_text(QStringLiteral("メモリ不足（VR の記載）"));
        }
    }
    if (stereo) {
        size_t size = 0;
        AVStereo3D* d = av_stereo3d_alloc_size(&size);
        if (d) {
            d->type  = v.stereo == VR_SBS ? AV_STEREO3D_SIDEBYSIDE : v.stereo == VR_TB ? AV_STEREO3D_TOPBOTTOM : AV_STEREO3D_2D;
            d->flags = v.stereo != VR_MONO && v.swapEyes ? AV_STEREO3D_FLAG_INVERT : 0;
            d->view  = AV_STEREO3D_VIEW_UNSPEC;   // 既定（PACKED）だと mp4 に Apple の記載（vexu の eyes）も書かれ、読むときに並びが「不明」で上書きされる
        }
        if (!d || !av_packet_side_data_add(&par->coded_side_data, &par->nb_coded_side_data, AV_PKT_DATA_STEREO3D, d, size, 0)) {
            av_free(d);
            throw_text(QStringLiteral("メモリ不足（立体の記載）"));
        }
    }
    if (mp4 && (sphere || stereo)) f->strict_std_compliance = FF_COMPLIANCE_UNOFFICIAL;   // 付けないと mp4 には書かれない
    qInfo() << "[save_encode] VR の記載: 投影" << (sphere ? av_spherical_projection_name(m.projection) : "なし")
            << " 立体" << (stereo ? (v.stereo == VR_SBS ? "左右" : v.stereo == VR_TB ? "上下" : "1 枚") : "なし");
}

//コーデックコンテキスト初期化
void save_encode::initialized_ffmpeg_codec_context(int i){
    //エンコーダの取得とコンテキスト作成
    const AVCodec* codec = avcodec_find_encoder_by_name(encodeSettings.codec.toUtf8().constData());
    if (!codec) throw_text(QStringLiteral("エンコーダ %1 がありません").arg(encodeSettings.codec));

    ve[i]->codec_ctx = avcodec_alloc_context3(codec);
    if (!ve[i]->codec_ctx) throw_text(QStringLiteral("メモリ不足（エンコーダ）"));

    // codec_ctx->pix_fmt: NVENC が hw_frames_ctx で受け取る形式（AV_PIX_FMT_CUDA）
    enum AVPixelFormat hw_pix_fmt = AV_PIX_FMT_NONE;
    for (int k = 0; const AVCodecHWConfig* config = avcodec_get_hw_config(codec, k); k++) {
        if (config->methods & AV_CODEC_HW_CONFIG_METHOD_HW_FRAMES_CTX) {
            hw_pix_fmt = config->pix_fmt;
            break;
        }
    }
    if (hw_pix_fmt == AV_PIX_FMT_NONE)
        throw_text(QStringLiteral("エンコーダ %1 が GPU のフレームを受け取れません").arg(encodeSettings.codec));

    //メタデータ設定
    ve[i]->codec_ctx->width = width_/encodeSettings.width_tile;
    ve[i]->codec_ctx->height = height_/encodeSettings.height_tile;
    ve[i]->codec_ctx->pix_fmt = hw_pix_fmt;
    ve[i]->codec_ctx->sw_pix_fmt = encodePixFmt(chroma, out10);
    set_color_tags(ve[i]->codec_ctx);

    //フレームレート設定
    AVRational fps = av_d2q(encodeSettings.save_fps, 100000);
    ve[i]->codec_ctx->framerate = fps;
    ve[i]->codec_ctx->time_base = av_inv_q(fps);

    //初期化された hw_* を参照
    ve[i]->codec_ctx->hw_device_ctx = av_buffer_ref(ve[i]->hw_device_ctx);
    ve[i]->codec_ctx->hw_frames_ctx = av_buffer_ref(ve[i]->hw_frames_ctx);
    if (!ve[i]->codec_ctx->hw_device_ctx || !ve[i]->codec_ctx->hw_frames_ctx)
        throw_text(QStringLiteral("メモリ不足（エンコーダ）"));

    // ★ 自分が書き込むファイルの flags を見ること（別ファイル構成では
    //   fmt_ctx はタイル 0 のものなので、そちらを見ると i>0 で食い違う）
    AVFormatContext* const own = ve[i]->fmt;
    if (own && (own->oformat->flags & AVFMT_GLOBALHEADER))
        ve[i]->codec_ctx->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;

    //ビットレート周りの設定
    AVDictionary* opts = nullptr;

    // ★ "rc" は必ず明示する。省略すると FFmpeg が bit_rate / global_quality /
    //   tune から推測するので、版によって選ばれ方が変わる。
    //   ビットレートは 1 ストリームあたり（docs/encode-settings.md）。
    const int quality = qBound(1, encodeSettings.cq, 51);

    if (encodeSettings.rc_mode == "cqp") {
        // --- 固定量子化 ---
        //   ビットレートには一切触らない。品質は常に一定で、容量は素材次第。
        av_dict_set(&opts, "rc", "constqp", 0);
        av_dict_set_int(&opts, "qp", quality, 0);
    } else if (encodeSettings.rc_mode == "cq") {
        // --- CQ（品質指定VBR）---
        //   ★ bit_rate は 0 のままにすること（= -b:v 0）。
        //     目標ビットレートを与えると NVENC はそちらを優先し、
        //     cq は上限としてしか効かなくなる。
        //   最大ビットレートは「ここまでは出してよい」という上限として使う。
        av_dict_set(&opts, "rc", "vbr", 0);
        av_dict_set_int(&opts, "cq", quality, 0);
        ve[i]->codec_ctx->bit_rate = 0;
        if (encodeSettings.max_bit_rate > 0) {
            ve[i]->codec_ctx->rc_max_rate    = encodeSettings.max_bit_rate;
            ve[i]->codec_ctx->rc_buffer_size = encodeSettings.max_bit_rate;
        }
    } else if (encodeSettings.rc_mode == "vbr") {
        // --- VBR ---
        av_dict_set(&opts, "rc", "vbr", 0);
        ve[i]->codec_ctx->bit_rate       = encodeSettings.target_bit_rate;
        ve[i]->codec_ctx->rc_max_rate    = encodeSettings.max_bit_rate;
        ve[i]->codec_ctx->rc_buffer_size = encodeSettings.max_bit_rate;
    } else {
        // --- CBR ---
        //   bufsize = 目標にすると 1 秒窓で張り付く。
        av_dict_set(&opts, "rc", "cbr", 0);
        ve[i]->codec_ctx->bit_rate       = encodeSettings.target_bit_rate;
        ve[i]->codec_ctx->rc_max_rate    = encodeSettings.max_bit_rate;
        ve[i]->codec_ctx->rc_buffer_size = encodeSettings.target_bit_rate;
    }

    // 共通オプション
    av_dict_set(&opts, "preset", encodeSettings.preset.toUtf8().constData(), 0);
    av_dict_set(&opts, "tune", encodeSettings.tune.toUtf8().constData(), 0);
    av_dict_set_int(&opts, "g", encodeSettings.gop_size, 0);
    // ★ ring / async_depth を決めるのに使ったクランプ後の値を渡す。
    //   UI 値をそのまま渡すと、段数計算と実際のリオーダ量がズレる。
    av_dict_set_int(&opts, "bf", b_frames_, 0);
    av_dict_set(&opts, "rc-lookahead", "0", 0);
    // ★ zerolatency は「リオーダなし＝出力を溜めない」ことを要求するチューニング
    //   なので B-frame とは両立しない。b_frames > 0 のときは無効にする。
    av_dict_set(&opts, "zerolatency", b_frames_ > 0 ? "0" : "1", 0);

    // ★ async_depth を上げて NVENC 内部でもパイプラインさせる
    //    （元は "1"。ring との整合はコンストラクタでクランプ済み）
    av_dict_set_int(&opts, "async_depth", async_depth_, 0);

    // ★ NVENC の入力サーフェス数を明示的に固定する。
    //   ffmpeg は nb_surfaces = FFMAX(内部計算値, この指定値) とするので、
    //   こちらから大きめに与えることで「NVENC が最大何枚掴むか」が確定し、
    //   encodeRingSize > nvenc_surfaces_ の不変条件が成立する。
    //   （これを指定しないと版によって内部計算値が ring を超え、
    //     B-frame 使用時に wait_slot_free で止まる）
    av_dict_set_int(&opts, "surfaces", nvenc_surfaces_, 0);

    if(encodeSettings.split_encode_mode=="0"){
        av_dict_set_int(&opts, "split_encode_mode", 0, 0);
    }else{
        av_dict_set_int(&opts, "split_encode_mode", 3, 0);
    }

    // 1pass / 2pass 切り替え
    if (encodeSettings.pass_mode == "2pass-quarter-res") {
        av_dict_set_int(&opts, "multipass", 1, 0);
    } else if (encodeSettings.pass_mode == "2pass-full-res") {
        av_dict_set_int(&opts, "multipass", 2, 0);
    } else {
        av_dict_set_int(&opts, "multipass", 0, 0);
    }

    // HEVC のプロファイル: 4:2:2 / 4:4:4 は拡張（rext）、4:2:0 の 10bit は Main10（AV1 は入力が P010 なら 10bit になる）
    if (chroma != CHROMA_420)
        av_dict_set(&opts, "profile", "rext", 0);
    else if (out10 && encodeSettings.codec.contains("hevc"))
        av_dict_set(&opts, "profile", "main10", 0);

    int ret = avcodec_open2(ve[i]->codec_ctx, codec, &opts);
    av_dict_free(&opts);
    if (ret < 0)
        // NVENC は VRAM 不足も同時使用数の上限（GeForce）も ENOMEM で返す
        throw_text(ret == AVERROR(ENOMEM)
                       ? QStringLiteral("GPU %1: エンコーダを開けません（VRAM 不足か同時使用数の上限）").arg(ve[i]->dev)
                       : QStringLiteral("GPU %1: エンコーダを開けません（%2）").arg(ve[i]->dev).arg(av_err_text(ret)));
}

//CUDAデバイスコンテキスト初期化
void save_encode::initialized_ffmpeg_hardware_context(int i)
{
    int ret = 0;

    // ---- hw_frames_ctx ----
    ve[i]->hw_frames_ctx = av_hwframe_ctx_alloc(ve[i]->hw_device_ctx);
    if (!ve[i]->hw_frames_ctx) {
        throw_text(QStringLiteral("メモリ不足（フレーム）"));
    }

    AVHWFramesContext* frames_ctx =
        (AVHWFramesContext*)(ve[i]->hw_frames_ctx->data);

    frames_ctx->format    = AV_PIX_FMT_CUDA;
    frames_ctx->sw_format = encodePixFmt(chroma, out10);
    frames_ctx->width     = width_  / encodeSettings.width_tile;
    frames_ctx->height    = height_ / encodeSettings.height_tile;
    frames_ctx->initial_pool_size = encodeRingSize;   // 下で全部取り出して使い回す
    ret = av_hwframe_ctx_init(ve[i]->hw_frames_ctx);
    if (ret < 0)
        throw_text(QStringLiteral("GPU %1: VRAM 不足（エンコード用フレーム。%2）")
                       .arg(ve[i]->dev).arg(av_err_text(ret)));

    // hw_frameリング確保
    ve[i]->hw_frames.resize(encodeRingSize);

    // リングバッファ構築 AVFrame/cudamalloc
    for (int j = 0; j < encodeRingSize; j++) {
        AVFrame* f = av_frame_alloc();
        if (!f) throw_text(QStringLiteral("メモリ不足（フレーム）"));

        f->format = AV_PIX_FMT_CUDA;
        f->width  = frames_ctx->width;
        f->height = frames_ctx->height;

        ret = av_hwframe_get_buffer(ve[i]->hw_frames_ctx, f, 0);
        if (ret < 0) {
            av_frame_free(&f);
            throw_text(QStringLiteral("GPU %1: VRAM 不足（エンコード用フレーム。%2）")
                           .arg(ve[i]->dev).arg(av_err_text(ret)));
        }
        ve[i]->hw_frames[j].frame = f;
    }
}

//エンコード
void save_encode::encode(VideoFrame Frame, const SplitTex& srcTex,
                         cudaEvent_t inputReady, cudaEvent_t* convertDone)
{
    if (!Frame.audio_pcm.isEmpty() && audio_on_)
    {
        AudioJob job;

        job.audio_pcm =
            Frame.audio_pcm;

        {
            std::lock_guard<std::mutex>
                lock(audioMutex);

            audioQueue.push(
                std::move(job)
                );
        }
        audioCV.notify_one();
    }

    encode_video(srcTex, inputReady, convertDone);
}

//映像エンコード（メインスレッド側 = 変換と発行のみ。CPUはブロックしない）
void save_encode::encode_video(const SplitTex& srcTex, cudaEvent_t inputReady, cudaEvent_t* convertDone)
{
    if (convertDone) *convertDone = nullptr;

    if (!srcTex.valid()) {
        qWarning() << "[save_encode] encode_video: srcTex is null";
        return;
    }
    // 途中で失敗していたら何もしない（呼び出し側が failed() を見て終える）
    if (failed_) return;

    const int slot = encodeRingNo;

    // ==========================================================
    // 0) ★ 上書き防止バリア
    //    この slot を使っていた「前のフレーム」が全エンコーダで
    //    完全に終わる（= ワーカーが送出し、NVENC が入力refを離す）まで待つ。
    //    ここを通過した時点で hw_frames[slot] は誰も参照していない。
    //    ★ slot を指定して待つ。出力順に依存しない判定になっている。
    // ==========================================================
    for (auto& e : ve) {
        wait_slot_free(*e, slot);
    }

    // ==========================================================
    // 1) 表示用 GPU のタイルは NVENC の入力フレームを直接書き込み先にする
    // ==========================================================
    for (int i = 0; i < (int)ve.size(); i++)
    {
        if (ve[i]->dev == g_openglDeviceID)
        {
            AVFrame* out = ve[i]->hw_frames[slot].frame;
            ve[i]->hw_frames[slot].d_y      = out->data[0];
            ve[i]->hw_frames[slot].y_pitch  = out->linesize[0];
            ve[i]->hw_frames[slot].d_uv     = out->data[1];
            ve[i]->hw_frames[slot].uv_pitch = out->linesize[1];
            ve[i]->hw_frames[slot].d_v      = out->data[2];   // 4:4:4 だけ（ほかは nullptr）
            ve[i]->hw_frames[slot].v_pitch  = out->linesize[2];
        }
    }

    // ==========================================================
    // 1.5) ★ 処理後の画像を書き終えるのを待つ（GPU 側で待つ。CPU は止めない）
    //    これを踏まないと、処理パスが書いている最中に変換カーネルが読み始める
    // ==========================================================
    if (inputReady) {
        ck(cudaStreamWaitEvent(st, inputReady, 0), "処理の完了待ち");
    }

    // ==========================================================
    // 2) CUDA で RGBA → YUV に変換
    //    行ごとのカーネル 1 本（encode_rows.cuh。8bit / 10bit、タイル数によらない）。
    //    圧縮転送のタイルは XferCodec の詰めた並びへ直接書く（前処理 xfer_fwd を兼ねる。encodeRowsTiles）
    //    テクスチャは元の大きさ（texW_ / texH_）で渡す。書くのはタイル（width_ / height_ の範囲）だけ
    // ==========================================================
    {
        const NV12Tiles t = encodeRowsTiles(slot);
        bool ok;
        if (logOut)
            ok = CUDA_IMG_Proc->encode_rows_rgba16f_to_log_p010(srcTex, t, texW_, texH_, logEncodeArgs(VideoInfo.color), st);
        else if (hdrOut)
            ok = CUDA_IMG_Proc->encode_rows_rgba16f_to_p010(srcTex, t, texW_, texH_, VideoInfo.color.trc, st);
        else if (!srcRgba16)
            ok = CUDA_IMG_Proc->encode_rows_rgba8_to_nv12(srcTex, t, texW_, texH_, st);
        else if (out10)
            ok = CUDA_IMG_Proc->encode_rows_rgba16_to_p010(srcTex, t, texW_, texH_, st);
        else
            ok = CUDA_IMG_Proc->encode_rows_rgba16_to_nv12(srcTex, t, texW_, texH_, encodeSettings.dither, st);   // 8bit 化のディザは設定
        if (!ok) fail(QStringLiteral("変換カーネルのエラー（%1）").arg(QString::fromUtf8(cudaGetErrorString(cudaGetLastError()))));
    }

    // ==========================================================
    // 3) ★ 変換完了を「イベントで記録するだけ」。CPU は待たない
    //    （各タイルのストリームは下の cudaStreamWaitEvent で GPU 側で待つ。convert(N+1) が copy(N) / encode(N) と重なる）
    // ==========================================================
    ck(cudaEventRecord(ev, st), "変換の完了の記録");

    // 呼び出し側は、このイベントを次に全解像度の画像へ書く前に待たせる（変換中の画像を上書きしない）
    if (convertDone) *convertDone = ev;

    // ==========================================================
    // 4) 各GPUへ転送を「発行するだけ」（待たない）
    //    ★ どの経路も、まず変換完了(ev)を GPU 側で待つ。
    //      cudaStreamWaitEvent はデバイス跨ぎで有効。
    //    表示用 GPU のタイル: 変換結果が NVENC の入力フレームに入っているので ready を記録するだけ
    //    別 GPU のタイル    : transfer_remote（メインメモリ経由。圧縮あり / なし）。準備に失敗していれば transfer_peer
    // ==========================================================
    for (int i = 0; i < (int)ve.size(); i++)
    {
        FrameSlot& fs = ve[i]->hw_frames[slot];

        // 変換が終わるまでこのストリームを進ませない
        ck(cudaStreamWaitEvent(ve[i]->st, ev, 0), "変換の完了待ち");

        if (ve[i]->dev == g_openglDeviceID)
        {
            // 変換結果が直接 hw_frame に入っているのでコピー不要。
            // 直前の wait があるので、この ready は変換完了後に発火する。
            ck(cudaEventRecord(fs.ready, ve[i]->st), "フレームの完了の記録");
            continue;
        }

        if (ve[i]->remoteXfer)
            transfer_remote(*ve[i], fs, xferStage_);
        else
            transfer_peer(*ve[i], fs);
    }

    // ==========================================================
    // 5) 各エンコーダスレッドへ投入（ブロックしない）
    //    以降の「コピー完了待ち → send_frame → drain → mux」は
    //    エンコーダごとのワーカーが並列に行う。
    // ==========================================================
    for (int i = 0; i < (int)ve.size(); i++)
    {
        submit_job(*ve[i], slot, frame_index);
    }

    encodeRingNo++;
    if (encodeRingNo >= encodeRingSize)
        encodeRingNo = 0;
    xferStage_ = (xferStage_ + 1) % kXferStage;
    log_xfer_stats();

    frame_index++;
}

// ==============================================================
// 1 タイルの大きさ（書き出す大きさ width_ / height_ をタイル数で割ったもの。P010 は 1 要素 2 バイト）
// ==============================================================
save_encode::TileSize save_encode::tileSize() const
{
    const int w = width_ / encodeSettings.width_tile;
    const int h = height_ / encodeSettings.height_tile;
    const size_t bps = out10 ? 2 : 1;
    return { w, h, size_t(w) * bps, size_t(chromaRowElems(chroma, w)) * bps, chromaRows(chroma, h) };
}

// ==============================================================
// 行ごとの変換カーネル（encode_rows.cuh）に渡すタイル情報
//   普段: hw_frames[slot] の d_y / d_uv（表示用 GPU のタイルは NVENC の入力フレーム、別 GPU のタイルは転送の中継）
//   圧縮転送のタイル: XferCodec の次の組の詰めた並び（packed）。その組を前回使い終えるまで変換を待たせる
// ==============================================================
NV12Tiles save_encode::encodeRowsTiles(int slot)
{
    NV12Tiles t = {};
    t.count = (int)ve.size();
    t.cols  = (t.count == 1) ? 1 : encodeSettings.width_tile;
    t.outW  = (t.count == 1) ? width_  : width_  / encodeSettings.width_tile;
    t.outH  = (t.count == 1) ? height_ : height_ / encodeSettings.height_tile;
    t.chroma = chroma;
    // 全タイルに書き込み先を入れる（入れ損ねたタイルはカーネルが空の先へ書いて不正アクセスになる）。
    //   本数はコンストラクタで tileCountSupported を確かめ済み（kMaxTiles 以下）
    for (int i = 0; i < t.count; i++) {
        VideoEncoder& e = *ve[i];
        if (e.codec) {
            cudaEvent_t reuse = nullptr;
            uint8_t* tight = e.codec->nextTight(&reuse);
            if (reuse) ck(cudaStreamWaitEvent(st, reuse, 0), "圧縮転送の作業領域の空き待ち");
            t.y  [i] = tight + e.codec->planeOffset(0);
            t.yp [i] = e.codec->planeRowBytes(0);
            t.uv [i] = tight + e.codec->planeOffset(1);
            t.uvp[i] = e.codec->planeRowBytes(1);
            if (e.codec->planesPerTile() == 3) {   // 4:4:4
                t.v [i] = tight + e.codec->planeOffset(2);
                t.vp[i] = e.codec->planeRowBytes(2);
            }
            t.packed[i] = 1;
            t.delta = e.codec->delta() ? 1 : 0;   // 全タイル同じ設定（xfer_delta）
        } else {
            const FrameSlot& fs = e.hw_frames[slot];
            t.y  [i] = fs.d_y;
            t.yp [i] = fs.y_pitch;
            t.uv [i] = fs.d_uv;
            t.uvp[i] = fs.uv_pitch;
            t.v  [i] = fs.d_v;
            t.vp [i] = fs.v_pitch;
        }
    }
    return t;
}
