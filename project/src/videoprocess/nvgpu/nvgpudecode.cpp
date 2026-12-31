#include "src/videoprocess/nvgpu/nvgpudecode.h"
#include "src/videoprocess/nvgpu/decode_gpu_map.h"
#include "src/videoprocess/nvgpu/nvdec_probe.h"
#include "src/videoprocess/cpu/pixfmt_layout.h"
#include "src/videoprocess/common/stream_info.h"
#include "src/main/gpuworklog.h"
#include "src/main/apicheck.h"

#include <QStringList>
#include <QElapsedTimer>
#include <QVariantMap>
#include <algorithm>
#include <cmath>
#include <cstdlib>   // std::llabs

extern "C" {
#include <libavutil/hwcontext_cuda.h>
#include <libavutil/pixdesc.h>
}

// ===============================
// mp4 NVIDIA向けGPUデコード
// ===============================

// ==============================================================
// 開く（docs/DECODE_CORE.md 3）
//   表示用 GPU のデバイスコンテキスト → ファイル → 映像ストリーム（タイル）ごとのデコーダ → 動画情報 → 完了待ちのイベント → 音声
// ==============================================================
bool nvgpudecode::initialized_ffmpeg()
{
    if (const cudaError_t e = cudaSetDevice(g_openglDeviceID); e != cudaSuccess) {
        cudaGetLastError();
        return fail_open(QStringLiteral("表示用 GPU を選べません（%1）").arg(QString::fromUtf8(cudaGetErrorString(e))));
    }

    // リング 8 段（基底は 6）。GUI がリフレッシュより速い再生でデータが揃うのを待つコマを 3 枚まで持つため（max_decode_ahead）。
    //   勘定: 未受け取り 3 ＋ GUI の GPU 処理中 2 ＋ デコード中 1 = 6 ≦ 8
    ringSize = 8;

    packet = av_packet_alloc();
    if (!packet) return fail_open(QStringLiteral("メモリが足りません（av_packet_alloc）"));

    bool ctxShared = false;
    if (!create_display_device(ctxShared)) return false;

    int ret = avformat_open_input(&fmt_ctx, input_filename, nullptr, nullptr);
    if (ret < 0) return fail_open(QStringLiteral("ファイルを開けません（%1）").arg(ffmpegErrStr(ret)));
    ret = readStreamInfo(fmt_ctx);
    if (ret < 0) return fail_open(QStringLiteral("ファイルの情報を読み取れません（%1）").arg(ffmpegErrStr(ret)));

    // 映像ストリーム = タイル（左上から行ごとの順）。カバー画像（attached pic）は映像に数えない
    std::vector<int> streams;
    for (unsigned i = 0; i < fmt_ctx->nb_streams; i++)
        if (fmt_ctx->streams[i]->codecpar->codec_type == AVMEDIA_TYPE_VIDEO
            && !(fmt_ctx->streams[i]->disposition & AV_DISPOSITION_ATTACHED_PIC)) streams.push_back(int(i));
    if (streams.empty()) return fail_open(QStringLiteral("映像が入っていません"));
    // タイル分割の動画は 1 / 2 / 4 / 8 / 16 本（cuda_kernels/tile_layout.h）。ほかの本数は並びが決まらないので開かない
    if (!tileCountSupported(int(streams.size()))) {
        return fail_open(QStringLiteral("映像ストリームが %1 本あります。タイル分割は 1 / 2 / 4 / 8 / 16 本に対応しています").arg(streams.size()));
    }

    // ビット深度と色差の間引き（どの形式を NVDEC に回すかは PlayerController::probeSource）
    //   4:2:0 の 10bit までと、タイル分割の 4:2:2・4:4:4（10bit まで。chroma_）: タイルの変換で読む。
    //   映像 1 本の 4:2:2・4:4:4・12bit: 出た面を CPU デコードと同じ変換で読む（planeMode_。SRC_CPU_PLANES）
    //   以前は H.264 / HEVC / AV1 のときだけ入れていて、ほかのコーデックでは前に開いたファイルの値が残っていた
    const AVCodecParameters* par = fmt_ctx->streams[streams[0]]->codecpar;
    const AVPixFmtDescriptor* pd = av_pix_fmt_desc_get(static_cast<AVPixelFormat>(par->format));
    const int depth = pd ? pd->comp[0].depth : 8;
    log2cw_ = pd ? pd->log2_chroma_w : 1;
    log2ch_ = pd ? pd->log2_chroma_h : 1;
    planeMode_ = log2cw_ != 1 || log2ch_ != 1 || depth > 10;
    planeFmt_  = AV_PIX_FMT_NONE;
    chroma_    = CHROMA_420;
    if (streams.size() > 1) {   // タイル分割: 4:2:0・4:2:2・4:4:4 の 10bit まで。全タイルが同じ形式（probeSource で確かめてある）
        if (depth > 10 || (planeMode_ && !(log2ch_ == 0 && log2cw_ <= 1)))
            return fail_open(QStringLiteral("タイル分割の動画は 10bit まで対応しています"));
        if (planeMode_) chroma_ = chromaFromLog2(log2cw_, log2ch_);
        planeMode_ = false;
    }
    VideoInfo.bitdepth = planeMode_ ? depth : depth > 8 ? 10 : 8;
    qDebug() << "bit depth:" << VideoInfo.bitdepth;

    // マルチ GPU デコード: 転送の圧縮とタイルの割り振り（開くときの設定。docs/DECODE_CORE.md 8）
    xferAlgo_  = XferCodec::parse(g_AppSettings.decode_xfer_codec);
    xferDelta_ = g_AppSettings.decode_xfer_delta;
    //   世代で違う形式（表示用 GPU で試してある: nvdecTryStream）は表示用 GPU で開く。planeMode_ は別 GPU からの転送も無い
    const bool probed = planeMode_ || (par->codec_id == AV_CODEC_ID_H264 && (depth > 8 || par->width > 4096 || par->height > 4096));
    //   タイル分割の 4:2:2・4:4:4 は、対応する GPU だけに割り振る（gpuCanDecode）
    const std::vector<int> tileGpu = probed && streams.size() == 1 ? std::vector<int>(1, g_openglDeviceID)
                                                : assignDecodeTiles(int(streams.size()), avcodec_get_name(par->codec_id), chroma_);
    VideoInfo.tile_chroma = chroma_;
    VideoInfo.tile_gpu.clear();
    for (int i = 0; i < int(streams.size()); i++)
        if (!open_tile_decoder(i, streams[i], tileGpu[i])) return false;

    // 動画情報（フレームの間隔は欠番の多いファイルで avg_frame_rate が下振れするので実測で補正する）
    VideoInfo.fps = getFrameRate(fmt_ctx, vd[0].stream_index);
    const double time_base_d = av_q2d(fmt_ctx->streams[vd[0].stream_index]->time_base);
    VideoInfo.pts_per_frame = 1.0 / (VideoInfo.fps * time_base_d);
    qDebug() << "1フレームのPTS数:" << VideoInfo.pts_per_frame;
    fix_frame_grid(vd[0].stream_index, time_base_d);
    if (!get_last_frame_pts()) return false;

    describe_tile_layout(par->codec_id);
    set_color_info(par, par->width * VideoInfo.width_scale, par->height * VideoInfo.height_scale);
    if (!init_ready_events(ctxShared)) return false;

    // 音声（エンコード入力用）。開けなければ音声なしで続ける（decode_thread::open_audio_decoder）
    for (unsigned i = 0; i < fmt_ctx->nb_streams; i++) {
        if (fmt_ctx->streams[i]->codecpar->codec_type == AVMEDIA_TYPE_AUDIO) { audio_stream_index = int(i); break; }
    }
    open_audio_decoder();

    emit send_slider_info();
    video_play_flag = true;
    video_reverse_flag = false;
    slider_No = 0;
    return true;
}

// 表示用 GPU の FFmpeg デバイスコンテキスト（開き方は nvdecCreateDevice。試しに開くとき（nvdecTryStream）と同じ）
//   ctxShared = false なら同期できない（イベントで待てない）ので init_ready_events で警告する
bool nvgpudecode::create_display_device(bool& ctxShared)
{
    qDebug() << "GPU No:" << g_openglDeviceID;
    if (const int ret = nvdecCreateDevice(&hw_device_ctx, g_openglDeviceID, ctxShared); ret < 0)
        return fail_open(QStringLiteral("NVDEC を使えません（GPU %1: %2）").arg(g_openglDeviceID).arg(ffmpegErrStr(ret)));
    return true;
}

// タイル i（映像ストリーム streamIndex）のデコーダを開く。gpu = デコードする GPU（開けなければ表示用 GPU に戻す）
bool nvgpudecode::open_tile_decoder(int i, int streamIndex, int gpu)
{
    vd.emplace_back();
    VideoDecorder& dec = vd.back();
    dec.gpu = gpu;
    dec.stream_index = streamIndex;

    // リング（GUI が hw_frames を直接読むので、読み終える前に上書きされない段数。ringSize の勘定）と受信用の作業フレーム
    dec.hw_frames.resize(ringSize);
    for (AVFrame*& f : dec.hw_frames) {
        f = av_frame_alloc();
        if (!f) return fail_open(QStringLiteral("メモリが足りません（av_frame_alloc）"));
    }
    dec.tmp_frame = av_frame_alloc();   // receive_into_slot が使う
    if (!dec.tmp_frame) return fail_open(QStringLiteral("メモリが足りません（av_frame_alloc）"));

    const AVStream* st = fmt_ctx->streams[streamIndex];
    const char* codec_name = avcodec_get_name(st->codecpar->codec_id);
    const char* decoder_name = selectDecoder(st->codecpar->codec_id);
    if (!decoder_name) return fail_open(QStringLiteral("未対応のコーデックです（%1）").arg(codec_name));
    dec.decoder = avcodec_find_decoder_by_name(decoder_name);
    if (!dec.decoder) return fail_open(QStringLiteral("デコーダが見つかりません（%1）").arg(decoder_name));
    dec.codec_ctx = avcodec_alloc_context3(dec.decoder);
    if (!dec.codec_ctx) return fail_open(QStringLiteral("メモリが足りません（avcodec_alloc_context3）"));

    // 別 GPU のタイルはその GPU のデバイスコンテキストで開く
    AVBufferRef* devctx = hw_device_ctx;
    if (dec.gpu != g_openglDeviceID) {
        devctx = remote_hw_ctx(dec.gpu);
        if (!devctx) {
            // 戻す先の表示用 GPU が、タイル分割の 4:2:2・4:4:4 を扱えないことがある
            if (chroma_ != CHROMA_420 && nvdecEngines(g_openglDeviceID, st->codecpar->codec_id, log2cw_, log2ch_, VideoInfo.bitdepth) <= 0)
                return fail_open(QStringLiteral("GPU %1 を使えません（%2 のデコードに必要です）").arg(dec.gpu).arg(chromaName(chroma_)));
            qWarning() << "[nvgpudecode] GPU" << dec.gpu << "で開けないので表示用 GPU でデコードします tile" << i;
            dec.gpu = g_openglDeviceID;
            devctx = hw_device_ctx;
        }
    }
    VideoInfo.tile_gpu.push_back(dec.gpu);
    dec.codec_ctx->hw_device_ctx = av_buffer_ref(devctx);
    if (!dec.codec_ctx->hw_device_ctx) return fail_open(QStringLiteral("メモリが足りません（av_buffer_ref）"));
    dec.codec_ctx->pkt_timebase = st->time_base;

    // MV-HEVC（空間ビデオ）: もう一方の目の設定（SPS など）を抜く。混ざったまま渡すと基本の映像の設定が書き換わる。
    //   コマのデータの分は keep_base_layer
    AVCodecParameters* par = st->codecpar;
    if (par->codec_id == AV_CODEC_ID_HEVC && par->extradata_size > 0) {
        const std::vector<uint8_t> base = nalunits::baseLayerConfig(par->extradata, size_t(par->extradata_size));
        if (!base.empty()) {
            std::memcpy(par->extradata, base.data(), base.size());
            std::memset(par->extradata + base.size(), 0, size_t(par->extradata_size) - base.size());
            par->extradata_size = int(base.size());
        }
    }
    int ret = avcodec_parameters_to_context(dec.codec_ctx, par);
    if (ret < 0) return fail_open(QStringLiteral("デコーダを準備できません（%1）").arg(ffmpegErrStr(ret)));

    // ★ 出力サーフェスの数は cuvid の surfaces で明示する（既定 25 枚。リング 8 段 ＋ 余裕）。
    //   extra_hw_frames は使わない: *_cuvid は hwaccel ではなく自前のプールを持つデコーダで、extra_hw_frames を与えると
    //   ulNumDecodeSurfaces との整合が崩れ、シーク（flush + av_seek_frame）の後に "cuvid decode callback error" で落ちる
    AVDictionary* opts = nullptr;
    av_dict_set_int(&opts, "surfaces", kNvdecSurfaces, 0);
    ret = avcodec_open2(dec.codec_ctx, dec.decoder, &opts);
    av_dict_free(&opts);
    if (ret < 0) {
        return fail_open(QStringLiteral("デコーダを開けません（%1: %2）").arg(decoder_name).arg(ffmpegErrStr(ret)));
    }
    return true;
}

// タイルの並び（VideoInfo.width_scale / height_scale）と表示用の説明。GPU ごとの NVDEC の基数（性能 HUD のデコード上限の目安）
//   と割り振り（"Decode GPU: 0×3 + 1×1"。複数 GPU のときだけ）
void nvgpudecode::describe_tile_layout(AVCodecID codec)
{
    int cols = 1, rows = 1;
    tileGrid(int(vd.size()), cols, rows);   // 本数は開くときに確かめた
    VideoInfo.width_scale  = cols;
    VideoInfo.height_scale = rows;
    // 動画情報の Decode Mode（"NVDEC" / "NVDEC Tiled ×8 (4×2)"。CPU デコードは cpudecode::setup_planes）
    VideoInfo.decode_mode  = vd.size() > 1
        ? QString("NVDEC Tiled ×%1 (%2×%3)\n").arg(vd.size()).arg(cols).arg(rows)
        : QStringLiteral("NVDEC\n");

    std::map<int, int> per;
    for (int g : VideoInfo.tile_gpu) per[g]++;
    VideoInfo.gpu_nvdecs.clear();
    for (const auto& [g, n] : per) {
        const int e = nvdecEngines(g, codec, log2cw_, log2ch_, VideoInfo.bitdepth);
        if (e > 0) VideoInfo.gpu_nvdecs[g] = e;
        qDebug().noquote() << QString("[nvgpudecode] GPU%1: NVDEC %2 基、%3 タイル").arg(g).arg(e > 0 ? QString::number(e) : "?").arg(n);
    }
    if (per.size() > 1) {
        QStringList parts;
        parts << QString("%1×%2").arg(g_openglDeviceID).arg(per[g_openglDeviceID]);
        for (const auto& [g, n] : per) if (g != g_openglDeviceID) parts << QString("%1×%2").arg(g).arg(n);
        VideoInfo.decode_mode = VideoInfo.decode_mode.trimmed() + "\nDecode GPU: " + parts.join(" + ") + "\n";
        qDebug().noquote() << "[nvgpudecode] マルチ GPU デコード:" << parts.join(" + ");
    }
}

// NVDEC の出力コピーの完了（decode_ready）と、engine が枠を読み終えた印（consumed）のイベント（リングの段ごと）
//   表示用 GPU のデコーダは hw_device_ctx を共有しているので、タイルの出力コピーは全部同じストリーム（dec_stream）に積まれる。
//   全タイルを受け取った後に 1 回記録すれば全タイルの完了を表せる
bool nvgpudecode::init_ready_events(bool ctxShared)
{
    // ★ hwcontext_cuda.c は hwctx->stream に常に NULL（既定ストリーム）を入れる。正常値なので弾かない。cuvid も同じ所へ積む
    const AVCUDADeviceContext* cu = static_cast<const AVCUDADeviceContext*>(
        reinterpret_cast<const AVHWDeviceContext*>(hw_device_ctx->data)->hwctx);
    dec_stream = (cudaStream_t)cu->stream;

    bool recordOk = false;
    cudaEvent_t probe = nullptr;
    if (cudaEventCreateWithFlags(&probe, cudaEventDisableTiming) == cudaSuccess) {
        recordOk = cudaEventRecord(probe, dec_stream) == cudaSuccess;
        cudaEventDestroy(probe);
    }
    cudaGetLastError();

    dec_sync_by_event = ctxShared && recordOk;
    if (!dec_sync_by_event) {
        decode_ready_ev.clear();
        // ★ ここに来たら NVDEC の転送完了を待てていない（症状: タイルの途中に水平の継ぎ目。pts は正しいので
        //   TILE PTS MISMATCH には出ない）。VideoFrame::consumed を付けないので、engine の interop_stream は blocking のまま
        //   （レガシー既定ストリームとの暗黙の同期が保険）。切り分け:
        //   - ctxShared = false: 上に primary_ctx / current_ctx の失敗が出ている。FFmpeg がオプション名を変えた
        //     （libavutil/hwcontext_cuda.c の cuda_flags_from_opts）
        //   - recordOk = false: hwctx->stream が Runtime API から触れない値になった（cuda_context_init）
        //   - 警告は出ないのに割れる: --default-stream per-thread でビルドすると Runtime API の 0 がスレッドごとの既定ストリーム
        //     になり、cuvid のコピー先（Driver API の NULL = レガシー既定ストリーム）とずれる。dec_stream に cudaStreamLegacy を入れる
        //   再現しやすいのは、16K タイル動画の再生中に裏で YouTube を流す（NVDEC を取り合う）
        qWarning() << "[nvgpudecode] NVDEC 完了待ちを確立できません" << "ctxShared =" << ctxShared << "recordOk =" << recordOk
                   << "- 映像が割れる可能性があります";
        return true;
    }

    decode_ready_ev.assign(ringSize, nullptr);
    for (cudaEvent_t& e : decode_ready_ev) {
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            return fail_open(QStringLiteral("CUDA のイベントを作れません"));
        }
    }
    qDebug() << "[nvgpudecode] NVDEC 完了待ち: イベント方式";

    // engine が枠を読み終えた印（VideoFrame::consumed）。作れなければ付けない（engine は blocking のまま）
    consumed_ev.assign(ringSize, nullptr);
    for (cudaEvent_t& e : consumed_ev) {
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            for (cudaEvent_t& x : consumed_ev) if (x) cudaEventDestroy(x);
            consumed_ev.clear();
            qWarning() << "[nvgpudecode] 読み終えた印のイベントを作れません（変換は blocking のまま）";
            break;
        }
    }
    return true;
}

//デコーダ設定
const char* nvgpudecode::selectDecoder(AVCodecID id) {
    const char* codec = nvdecDecoderName(id);
    // ★ nullptr を std::string へ代入してはいけない（未定義動作）。
    //   対応していないコーデックのときは表示名を変えずに返す。
    //   呼び出し側は戻り値の null を見てエラーにする。
    if (codec) VideoInfo.Codec = codec;
    return codec;
}

//映像取得: 1 本は decode_thread（CPU デコードと共通）、タイル分割はここ
void nvgpudecode::get_decode_image(){
    if (vd.size() > 1) get_multidecode_image();
    else decode_thread::get_decode_image();
}


// ==============================================================
// ★ デストラクタ：保留パケットを解放する
// ==============================================================
nvgpudecode::~nvgpudecode()
{
    clear_pending();
    release_remote();
}

// 全デコーダ（映像・音声）を flush し、保留パケットも捨てる（シーク前のパケットをシーク後のデコーダへ入れない）
void nvgpudecode::flush_decoders()
{
    decode_thread::flush_decoders();
    clear_pending();
    dovi_queue_.clear();
}

// 終端: デコーダに残っている出力を出させる（2 回目以降は AVERROR_EOF が返るだけ）
void nvgpudecode::send_eof(int i)
{
    const int r = avcodec_send_packet(vd[i].codec_ctx, nullptr);
    if (r < 0 && r != AVERROR_EOF) warn_ffmpeg("avcodec_send_packet(EOF)", r);
}

// 1 本（タイル分割なし）: packet を送り、出たコマをリングへ受け取る。コマが出たら true
//   ★ EAGAIN（出力が満杯）でパケットを捨てない（そのぶんコマが欠けてカクつく）。1 枚受け取って空けてから送り直す。
//     受け取れたときも送り直す（以前は受け取れたらそのパケットを捨てていた）
bool nvgpudecode::send_video_packet()
{
    if (VideoInfo.tag.dvReadable) read_dovi(packet);
    int r = avcodec_send_packet(vd[0].codec_ctx, packet);
    bool got = false;
    if (r == AVERROR(EAGAIN)) {
        got = receive_into_slot(0);
        r = avcodec_send_packet(vd[0].codec_ctx, packet);
    }
    if (r < 0 && r != AVERROR_EOF) warn_ffmpeg("avcodec_send_packet", r);   // 壊れたパケット等。捨てて続ける
    if (got) return true;
    return r == 0 && receive_into_slot(0);
}

// ---- Dolby Vision プロファイル 5 の補正の情報 ----
bool nvgpudecode::can_read_dovi() const
{
    return vd.size() == 1 && !planeMode_ && VideoInfo.bitdepth == 10
        && fmt_ctx->streams[vd[0].stream_index]->codecpar->codec_id == AV_CODEC_ID_HEVC;
}

void nvgpudecode::read_dovi(const AVPacket* p)
{
    const AVCodecParameters* par = fmt_ctx->streams[vd[0].stream_index]->codecpar;
    const auto r = dovi_reader_.read(par->extradata, size_t(std::max(0, par->extradata_size)), p->data, size_t(std::max(0, p->size)));
    if (!r) {   // このコマは前のコマの補正で出す
        if (++dovi_misses_ <= 5) qWarning() << "[nvgpudecode] Dolby Vision の RPU を読めないパケット pts =" << p->pts;
        return;
    }
    dovi_queue_.emplace_back(p->pts != AV_NOPTS_VALUE ? p->pts : p->dts, std::make_shared<const DoviParams>(r->params));
    while (dovi_queue_.size() > 64) dovi_queue_.pop_front();   // デコーダの遅れ（並べ替え ＋ 出力の遅れ）は 20 枚ほど
}

// 出てきたコマの pts に一番近いものを付ける（cuvid を通ると pts が 1 ずれることがある）。無ければ前のコマのまま
void nvgpudecode::attach_dovi(int64_t pts)
{
    if (pts == AV_NOPTS_VALUE) return;
    const int64_t tol = std::max<int64_t>(1, half_frame_pts());
    int64_t best = tol + 1;
    for (const auto& [t, params] : dovi_queue_) {
        const int64_t d = std::abs(t - pts);
        if (d < best) { best = d; Frame.dovi = params; }
    }
}

// 1 本: 終わりでデコーダに残りを出させて 1 コマ受け取る
bool nvgpudecode::drain_one()
{
    send_eof(0);
    return receive_into_slot(0);
}

// 各タイルから 1 枚ずつ取り出す。戻り値 = 終端に当たった
//   ★ パケットは pending_ に積んでから、まだフレームを取れていないタイルにだけ投入する（全員へ一斉に送らない。
//     遅れているタイルだけが進む）。投入したら必ず受け取る（cuvid のプールを食わない）。
//     pump_stream が送れず受け取れもしない・映像パケットがいつまでも来ないときに回り続けないよう、読み足しの回数で打ち切る
bool nvgpudecode::collect_tile_frames(std::vector<bool>& got, std::vector<int64_t>& pts, int& got_count)
{
    const int N = (int)vd.size();
    int read_guard = 0;
    while (got_count < N && read_guard < kLoopGuard) {
        // ① 保留分から、まだ取れていないタイルを進める
        for (int i = 0; i < N; i++) {
            for (int spin = 0; !got[i] && !pending_[i].empty() && spin < kLoopGuard; spin++)
                pump_stream(i, got, pts, got_count);
        }
        if (got_count >= N) return false;

        // ② 足りなければ読み足す（pending_ に積むだけ）
        QElapsedTimer tr;
        tr.start();
        const bool more = read_into_pending();
        prof_.read += tr.nsecsElapsed() / 1e6;
        if (!more) return true;
        read_guard++;
    }
    if (read_guard >= kLoopGuard)
        warn_once_in_a_while(QString("[nvgpudecode] フレームを揃えられずに打ち切りました FrameNo=%1 (取得 %2/%3)")
                                 .arg(Frame.FrameNo).arg(got_count).arg(N));
    return false;
}

//映像マルチストリーム
void nvgpudecode::get_multidecode_image() {
    QElapsedTimer total;   // 性能 HUD の内訳（全体。残りを「その他」にする）
    total.start();
    prof_.clear();
    const int N = (int)vd.size();
    if ((int)pending_.size() != N) pending_.resize(N);

    std::vector<bool>    got_frame(N, false);
    std::vector<int64_t> pts(N, AV_NOPTS_VALUE);   // ★ 各タイルが掴んだ絵の pts
    int got_count = 0;

    if (!prepare_next_frame()) return;

    const bool eof = collect_tile_frames(got_frame, pts, got_count);

    // ----------- EOF 処理 -----------
    if (eof) {
        for (int i = 0; i < N; i++) {
            // ★ 取得済みのタイルには触らない（receive が消してしまう）
            if (got_frame[i]) continue;
            send_eof(i);
            if (receive_into_slot(i, &pts[i])) {
                got_frame[i] = true; got_count++;
            }
        }

        // 範囲の終わり、または引き切っても揃わないタイルがある（= ファイルが先に終わった）なら終端。
        //   以前は後者で前のコマを送り直し続け、再生は終端で止まったまま・書き出しは終わらなかった（docs/DECODE_CORE.md 3.1）
        if (Frame.FrameNo >= VideoInfo.end_range_framesNo || got_count < N) {
            finish_at_end();   // ここで 1 コマ送るので抜ける
            return;
        }
    }

    // -------------------------------------------------------------
    // ★ タイル間の pts を揃える（順再生のまま。シークはしない）
    //
    //   揃わなかった場合もここでは何もしない。前フレームを保持したまま
    //   次のラウンドへ進めば、遅れているタイルだけが前進して自然に揃う。
    //   publish 側が null を弾くので、割れた絵は表示されない。
    // -------------------------------------------------------------
    bool alignEof = false;
    if (!align_tiles_pts(pts, &alignEof)) {
        // ★ ファイルの終わりで、遅れているタイルにもう続きが無い。デコーダに残っている分を出させても揃わなければ
        //   （終わりが壊れていて、残ったコマがタイルで違う。例: 588 の次が左 590・右 592）、今のコマ（全タイルにある最後のコマ）を終端にする。
        //   以前はずれたコマを出さずに前のコマを送り直していたので、1 コマ送りが 1 回空振りしてから先頭へ戻っていた（2026-12-17）
        if (alignEof) {
            if (!drain_lagging_tiles(pts)) {
                finish_at_end();   // ここで 1 コマ送る
                return;
            }
        } else {
            warn_once_in_a_while(
                QString("[nvgpudecode] タイルの pts がまだ揃っていません FrameNo=%1")
                    .arg(Frame.FrameNo));
        }
    }

    publish_decode_frame(&got_frame);
    emit_decode_breakdown(total.nsecsElapsed() / 1e6);
}

// 性能 HUD: デコード（待ち）の内訳を送る（表示用 GPU を先頭に、GPU ごとの送る・受け取る）
void nvgpudecode::emit_decode_breakdown(double totalMs)
{
    QVariantList parts;
    double sum = prof_.read + prof_.xfer;
    auto add = [&](const QString& key, const QString& label, double ms) {
        parts << QVariantMap{ {"key", key}, {"label", label}, {"ms", ms} };
    };
    add("read", QStringLiteral("Read"), prof_.read);
    std::vector<int> gpus{ g_openglDeviceID };
    for (const auto& [g, ms] : prof_.recv) if (g != g_openglDeviceID) gpus.push_back(g);
    for (int g : gpus) {
        const double s = prof_.send.count(g) ? prof_.send[g] : 0.0;
        const double r = prof_.recv.count(g) ? prof_.recv[g] : 0.0;
        if (!prof_.send.count(g) && !prof_.recv.count(g)) continue;
        add(QString("send%1").arg(g), QString("GPU%1 send").arg(g), s);
        add(QString("recv%1").arg(g), QString("GPU%1 recv").arg(g), r);
        sum += s + r;
    }
    add("xfer",  QStringLiteral("Issue copies"), prof_.xfer);
    add("other", QStringLiteral("Other"), (std::max)(0.0, totalMs - sum));
    emit decode_breakdown(parts);
}

namespace {
AVPixelFormat swFormat(const AVFrame* f)
{
    return f->hw_frames_ctx ? reinterpret_cast<const AVHWFramesContext*>(f->hw_frames_ctx->data)->sw_format : AV_PIX_FMT_NONE;
}
}

void nvgpudecode::fail_format_changed(const AVFrame* f)
{
    const char* name = av_get_pix_fmt_name(swFormat(f));
    fail_decode(QStringLiteral("途中で映像の形式が変わりました（%1 %2x%3）").arg(QString::fromUtf8(name ? name : "?")).arg(f->width).arg(f->height));
}

// 変換と転送は、開いたときの形式と大きさで面を読む。途中で変わると面の外を読む（GPU の不正アクセスになる）ので、その前に止める
bool nvgpudecode::tile_format_ok(const AVFrame* f)
{
    const AVPixelFormat sw = swFormat(f);
    const AVPixFmtDescriptor* d = av_pix_fmt_desc_get(sw);
    if (d && chromaFromLog2(d->log2_chroma_w, d->log2_chroma_h) == chroma_ && av_pix_fmt_count_planes(sw) == chromaPlanes(chroma_)
        && d->comp[0].step == (VideoInfo.bitdepth > 8 ? 2 : 1) && f->width >= VideoInfo.width && f->height >= VideoInfo.height) return true;
    fail_format_changed(f);
    return false;
}

// 4:2:0 の 10bit までに入らない形式（planeMode_）: NVDEC が出した面を、読み方を付けてそのまま渡す（変換は CPU デコードと同じカーネル）
bool nvgpudecode::set_frame_planes(const AVFrame* f)
{
    const int sw = swFormat(f);
    if (sw != planeFmt_ || f->width != VideoInfo.width || f->height != VideoInfo.height) {
        if (f->width != VideoInfo.width || f->height != VideoInfo.height
            || !layout_from_nvdec(sw, VideoInfo.bitdepth, f->width, f->height, planeLayout_)) {
            fail_format_changed(f);
            return false;
        }
        planeFmt_ = sw;
        qDebug().noquote() << "[nvgpudecode] 出力の面:" << av_get_pix_fmt_name(AVPixelFormat(sw)) << "素材" << VideoInfo.bitdepth << "bit";
    }
    Frame.src_mode     = SRC_CPU_PLANES;
    Frame.plane_layout = planeLayout_;
    for (int p = 0; p < 3; p++) {
        const bool on = p < planeLayout_.planes;
        Frame.d_plane[p]     = on ? f->data[p] : nullptr;
        Frame.plane_pitch[p] = on ? size_t(f->linesize[p]) : 0;
    }
    return true;
}

// ==============================================================
// デコード結果の引き渡し（タイルのポインタを VideoFrame に載せて送る。RGBA への変換は GUI スレッド）
//   ・★ cuvid は出力コピーを積むだけで同期せずに戻る。待ちは下で記録する decode_ready を GUI 側に GPU で待たせる
//   ・タイルの寿命は vd[i].hw_frames のリングが一周するまで。枠を使い回す前に engine の「読み終えた」印
//     （VideoFrame::consumed）を GPU 側で待つ（wait_slot_consumed。engine の変換は non-blocking のストリームなので、
//     段数の余裕だけには頼らない）
// ==============================================================
void nvgpudecode::publish_decode_frame(const std::vector<bool>* got){

    // -------------------------------------------------------------
    // ★ 1 タイルでもフレームを取れていなければ、新しい Frame を作らない。
    //
    //   hw_frames[ringNo] が埋まっていないタイルの data[0] は null で、
    //   そのまま GUI へ渡すと「入力データが null です」になる。
    //   前回の Frame を pause 扱いで再送し、ハンドシェイクだけ回す
    //   （emit しないと receve_decode_flag が来ず、再生が止まる）。
    // -------------------------------------------------------------
    if (got) {
        for (int i = 0; i < (int)vd.size() && i < (int)got->size(); i++) {
            if ((*got)[i]) continue;

            if (warn_due())
                warn_once_in_a_while(
                    QString("[nvgpudecode] tile%1 のフレームを取得できませんでした。"
                            "前フレームを再送します FrameNo=%2").arg(i).arg(Frame.FrameNo));

            resend_last_frame();
            return;
        }
    }

    // ★ 念のためポインタを直接確認する（上の got と二重だが、
    //   got を渡さない経路からの呼び出しもあるため）
    for (int i = 0; i < (int)vd.size() && i < VideoFrame::MAX_TILES; i++) {
        if (vd[i].hw_frames[ringNo]->data[0] == nullptr) {
            if (warn_due())
                warn_once_in_a_while(
                    QString("[nvgpudecode] tile%1 の中身が空です。前フレームを再送します")
                        .arg(i));
            resend_last_frame();
            return;
        }
    }

    // ★ タイル間の pts がずれていたらこのコマは出さない。
    //   エンコード中は割れた絵が出力ファイルに焼き付いて直せないため。
    //   前フレームを再送してハンドシェイクだけ回し、次ラウンドで揃え直す。
    //   連続 kMaxMismatchSkips 回で諦めて通す（再生が止まらないように）。
    if (!check_tile_pts_mismatch()) {
        if (mismatch_skips_ < kMaxMismatchSkips) {
            mismatch_skips_++;
            resend_last_frame();
            ++Frame.decode_seq;   // 出さなかったコマも数える（再送した後に。Skipped）
            return;
        }
        qWarning().noquote()
            << QString("[nvgpudecode] タイルが連続 %1 回揃わないので、"
                       "割れたまま出力します FrameNo=%2")
                   .arg(kMaxMismatchSkips).arg(Frame.FrameNo);
        mismatch_skips_ = 0;
    } else {
        mismatch_skips_ = 0;
    }

    // ★ 表示に回らないコマは送らない（出せる速さより速い再生。判断は can_skip_for_display、経緯は RENDER_CORE.md 2.3）。
    //   デコードは済んでいる（HEVC は前のコマを参照するので飛ばせない）。別 GPU からの転送・表示用 GPU での組み立て・
    //   GUI への受け渡しを、このコマの全タイルまとめてやめ、番号と再生位置だけ進める（1 コマに 1 回の判断なので割れない）。
    //   ★ 捨てたコマはリングを回さない（次のデコードは同じ枠へ）。回すと、GUI が vblank を待って持っているコマの枠まで
    //     一周して上書きし、表示用 GPU のタイルだけ新しいコマになって絵が割れる（DECODE_CORE.md 3.6）
    if (got && can_skip_for_display()) {
        advance_frame_no(vd[0].hw_frames[ringNo]->best_effort_timestamp);
        if (decode_skipped_ < 65535) ++decode_skipped_;
        return;
    }

    // ★ 下で Frame を書き換える（タイルのポインタ・番号）。転送に失敗して「前のコマを再送」するときは
    //   この写しへ戻してから送る。戻さないと、表示用 GPU のタイルは新しいコマ、別 GPU のタイルはまだ届いて
    //   いない面（圧縮転送なら展開前の面）を指したまま、前のコマの decode_ready で送ってしまう
    const VideoFrame prevFrame = Frame;

    if (planeMode_ && !set_frame_planes(vd[0].hw_frames[ringNo])) return;   // 4:2:2・4:4:4・12bit（理由は出した）
    if (!planeMode_) {
        Frame.src_mode   = SRC_NV12_TILE;
        Frame.chroma     = chroma_;
        Frame.tile_count = (int)vd.size();   // MAX_TILES 以下（開くときに tileCountSupported で確かめた）
        Frame.tile_w     = VideoInfo.width;
        Frame.tile_h     = VideoInfo.height;
    }
    if (VideoInfo.tag.dvReadable) attach_dovi(vd[0].hw_frames[ringNo]->best_effort_timestamp);

    std::vector<int> remoteTiles;   // このコマで別の GPU から送るタイル（transfer_remote）
    for (uint8_t& p : Frame.tile_packed) p = 0;   // 詰めたタイルは transfer_compressed が付け直す
    Frame.packed_delta = 0;
    for (int i = 0; !planeMode_ && i < (int)vd.size(); i++) {
        AVFrame* f = vd[i].hw_frames[ringNo];
        if (!tile_format_ok(f)) return;
        const int planes = chromaPlanes(chroma_);
        if (vd[i].gpu >= 0 && vd[i].gpu != g_openglDeviceID) {
            // 別の GPU でデコードしたタイル: 表示用 GPU のリングへ送ってから、そちらを渡す
            if (!alloc_remote_tile(i, f)) {
                // 確保は毎コマやり直しても同じ結果なので止める（VRAM・ページ固定メモリの不足）
                fail_decode(QStringLiteral("GPU %1 のタイルの転送先を確保できません（VRAM かメインメモリの不足）").arg(vd[i].gpu));
                return;
            }
            // 詰めたまま渡すときは ring が無い（transfer_compressed が展開先に向け直す）
            for (int k = 0; k < planes; k++) {
                Frame.tile_data [i][k] = vd[i].ring[k].empty() ? nullptr : vd[i].ring[k][ringNo];
                Frame.tile_pitch[i][k] = vd[i].ringPitch[k];
            }
            remoteTiles.push_back(i);
            continue;
        }
        for (int k = 0; k < planes; k++) {
            Frame.tile_data [i][k] = f->data[k];
            Frame.tile_pitch[i][k] = size_t(f->linesize[k]);
        }
    }

    // ==============================================================
    // ★ NVDEC の出力コピー完了を記録する
    //
    //   cuviddec.c の cuvid_output_frame は cuMemcpy2DAsync を積むだけで
    //   cuStreamSynchronize を呼ばずに戻る。したがって Frame.tile_data が指す
    //   NV12 面はこの時点でまだ転送中。GUI 側に GPU 側で待たせる。
    //   ★ dec_stream は NULL（既定ストリーム）でも正常。判定は
    //     dec_sync_by_event で行うこと。
    // ==============================================================
    if (!remoteTiles.empty()) {
        // 別の GPU のタイルがあるコマ: 転送して decode_ready を記録（transfer_remote）
        QElapsedTimer tx;   // 性能 HUD の内訳（転送の発行）
        tx.start();
        const bool sent = transfer_remote(remoteTiles);
        prof_.xfer += tx.nsecsElapsed() / 1e6;
        if (!sent) {
            // 1 コマの失敗は前のコマで埋める。続くなら止める（毎コマ同じ絵のまま固まらないように）
            if (++xfer_fail_ >= kMaxXferFails) {
                fail_decode(QStringLiteral("別の GPU からの転送が続けて失敗しました（%1 回）").arg(xfer_fail_));
                return;
            }
            Frame = prevFrame;   // 前のコマのまま（写しを取った時点の音声 = このコマで読んだ分はそのまま残る）
            resend_last_frame();
            return;
        }
        xfer_fail_ = 0;
    } else if (dec_sync_by_event && ringNo < (int)decode_ready_ev.size() && decode_ready_ev[ringNo]) {
        if (cudaEventRecord(decode_ready_ev[ringNo], dec_stream) == cudaSuccess) {
            Frame.decode_ready = decode_ready_ev[ringNo];
        } else {
            cudaGetLastError();
            CUDA_OK(cudaDeviceSynchronize());   // 印を付けられなければデコードの終わりを待ってから渡す
            Frame.decode_ready = nullptr;
        }
    } else {
        // フォールバック。初期化時に警告済み（同じコンテキストでなければ
        // これでは待てない）。
        CUDA_OK(cudaDeviceSynchronize());
        Frame.decode_ready = nullptr;
    }

    // engine が読み終えた印（この枠を次に使い回す前に wait_slot_consumed で待つ）
    Frame.consumed = (ringNo < (int)consumed_ev.size()) ? consumed_ev[ringNo] : nullptr;

    // フレーム番号と時刻（基底で共通化。0 除算と NOPTS もそこでふさいでいる）
    //   ★ 転送が済んでから進める。失敗して前のコマを再送するときに番号（slider_No も）が進んでいると、
    //     次のデコードが「シークされた」と見て flush からやり直してしまう
    advance_frame_no(vd[0].hw_frames[ringNo]->best_effort_timestamp);

    //リングを回す（次のデコードは別の面へ）
    ringNo++;
    if(ringNo>=ringSize) ringNo = 0;

    // ★ 追い越し検出：GUIが消費する前にリングを一周していないか
    {
        const int n = ++inflight_frames;
        if (n >= ringSize) {
            qWarning() << "[nvgpudecode] RING OVERRUN inflight =" << n
                       << "/" << ringSize << " FrameNo =" << Frame.FrameNo;
        }
    }

    // ★ 送り出すコマの深さを抑える: 2 つ前に送ったコマのデータが表示用 GPU に揃うまで、ここ（デコードのスレッド）で待つ。
    //   cuvid の出力・別 GPU からの転送は積むだけで戻るので、目標（4 倍速なら 240 コマ/秒）が運べる量（16K・4 GPU・圧縮なしで
    //   約 135 コマ/秒）を超えると、NVDEC・コピーの待ち行列が満杯のまま回り、どのコマもデータが揃うのは送ってから
    //   約 60ms（8bit）・約 150ms（10bit）後だった（CSV の data_ready_ms）。vsync オフは遅れて出るだけで速さは変わらないが、
    //   vsync オンでは表示の処理がデータを待って vblank に間に合わず、表示が 34fps・17fps に落ちていた。
    //   2 つ前を待てば、転送は 2 本ずつ重なって流れるので運べる量は変わらず、遅れは約 2 コマ分になる
    //   （16K・4 GPU・圧縮なしの 4 倍速で、遅れ 61 → 14ms・147 → 28ms、vsync オンの表示 60fps・進み 140 / 72 コマ/秒）。
    //   vsync オフ・高速（display_paced() = false）は待たない: 届いたコマを全部描くので表示の GPU の仕事が多く、待つと
    //   デコード側の転送と重なりにくくなって 137 → 122fps に落ちた。締め切りが無いので遅れても速さは落ちない
    if (Frame.decode_ready && display_paced()) {
        readyFifo_.push_back(Frame.decode_ready);
        while ((int)readyFifo_.size() > kReadyDepth) {
            CUDA_OK(cudaEventSynchronize(readyFifo_.front()));   // その枠の印は 4 コマ先まで記録し直されないので、このコマのもの
            readyFifo_.pop_front();
        }
    } else {
        readyFifo_.clear();
    }

    stamp_frame_times();   // 表示の計測
    Frame.decode_skipped = uint16_t(decode_skipped_);
    decode_skipped_ = 0;
    emit send_decode_image(Frame,false,video_reverse_flag);
    Frame.decode_skipped = 0;   // 前のコマの再送（resend_last_frame）で二重に数えない
}

// 測れた「送ってから揃うまで」を見込み（指数移動平均）に入れる
void nvgpudecode::harvestDataLatency()
{
    if (!readyStamps_) return;
    for (int i = 0; i < ringSize; i++) {
        ReadyStamp& st = readyStamps_[i];
        const int64_t p = st.publishNs.load(), r = st.readyNs.load();
        // 診断: 戻す仕事の始まりと終わり（揃った時刻）。終わりが始まりより後のときだけ（次の周回の始まりと混ぜない）
        if (const int64_t s = st.expandStartNs.load(); s > 0 && r > s) {
            GpuWorkLog::add(xferDeferred_ ? "fetch" : "expand", i, s, r);   // 詰めたまま渡すときは取り込みだけ
            st.expandStartNs.store(0);
        }
        if (p <= 0 || r <= 0) continue;
        const double l = double(r - p);
        st.publishNs.store(0);   // 拾った
        if (l < 0 || l > 500e6) continue;
        if (dataLatencyNs_ > 0) dataLatencyDevNs_ = dataLatencyDevNs_ * 0.8 + std::abs(l - dataLatencyNs_) * 0.2;
        dataLatencyNs_ = dataLatencyNs_ > 0 ? dataLatencyNs_ * 0.8 + l * 0.2 : l;
    }
}

// 表示に回らないコマとして送らずに捨ててよいか（publish_decode_frame）
//   出せる速さより速い再生では、データが表示用 GPU に揃ったコマのうち一番新しいものが、次にコマを選ぶ時刻（g_vblank_anchor_ns から
//   g_vblank_period_ns = 出す間隔ごと。PlayerController::tryPresent）に選ばれて出る。このコマのデータが揃う見込みの時刻（今 ＋ 揃うまでの
//   時間）の後の最初の選ぶ時刻より前に、次のコマのデータも揃う見込み（今 ＋ デコードの間隔 ＋ 揃うまでの時間 ＋ そのばらつきの 2 倍）なら、
//   このコマはどのみち次のコマに置き換えられて出ないので送らない。収まらないかもしれなければ送る（迷ったら送る）。
//   以前の条件（待ち行列にコマがあれば送らない）は、待っていたコマが裏に回った直後に次に出すコマが無く（新しく
//   デコード・転送するので間に合わない）表示が 50fps に落ち、それを見たデコードの上限が等倍まで下がっていた。
//   順方向の通常再生の流れのコマだけ。シーク直後・コマ送り / 戻し・逆再生・エンコード中・一時停止は必ず送る
bool nvgpudecode::can_skip_for_display()
{
    const int64_t now = mono_now_ns();
    // 1 コマのデコードにかかる時間（この刻みでデコードを始めてから今まで。GUI の受け取りを待った時間は入らない）
    if (cur_decode_begin_ns_ > 0) {
        const double cost = double(now - cur_decode_begin_ns_);
        if (cost > 0 && cost < 200e6) {
            if (decodeCostNs_ > 0) decodeCostDevNs_ = decodeCostDevNs_ * 0.8 + std::abs(cost - decodeCostNs_) * 0.2;
            decodeCostNs_ = decodeCostNs_ > 0 ? decodeCostNs_ * 0.8 + cost * 0.2 : cost;
        }
    }

    static const bool enabled = qEnvironmentVariable("CUDA_VIEWER_DECODE_SKIP").trimmed() != "0";
    if (!enabled) return false;
    if (!g_decode_skip_active.load(std::memory_order_acquire)) return false;
    if (!g_display_back_busy.load(std::memory_order_acquire)) return false;   // 裏が空いている: 届けばすぐ描かれて出る
    if (!video_play_flag.load() || video_reverse_flag.load()) return false;
    if (seek_flag || high_res_slider_flag || go1frame_flag || back1frame_flag.load()) return false;
    if (encode_state.load() != STATE_NOT_ENCODE) return false;
    const int64_t per    = g_vblank_period_ns.load(std::memory_order_acquire);
    const int64_t anchor = g_vblank_anchor_ns.load(std::memory_order_acquire);
    // 次のコマが出てくる見込みの間隔 = 刻みの間隔（fps_thread。再生速度・デコードの上限込み）と 1 コマのデコードにかかる時間の長い方。
    //   以前は前に送るか決めた時刻からの間隔を測っていた。それは GUI の受け取り（未受け取りの上限）を待った時間を含むので、
    //   捨てないと受け取り待ちで間隔が延び → 延びた間隔では次のコマが間に合わないと見て捨てない、が続いて抜けられなかった
    //   （240Hz・重い画像処理で、捨てる 0 コマ/秒・デコーダ 30%・進み 60 コマ/秒（等倍）。60Hz の同じ処理は捨てる約 210 コマ/秒・
    //   進み 230（4 倍））。モニターで変わるのは表示の間隔だけなのに、デコードの速さが別の落ち着き先に入っていた
    const double tick = double(g_tick_period_ns.load(std::memory_order_relaxed));
    const double nextIn = (std::max)(tick, decodeCostNs_);
    if (per <= 0 || anchor <= 0 || nextIn <= 0) return false;
    harvestDataLatency();
    const int64_t readyThis = now + int64_t(dataLatencyNs_);
    const int64_t swapAt    = anchor + int64_t(std::ceil(double(readyThis - anchor) / double(per))) * per;   // このコマが出るはずの入れ替え
    // 次のコマが揃う見込みに足す余裕は、測ったばらつき（1 コマのデコードの時間と揃うまでの時間の、平均からの差）の 2 倍。
    //   以前は決め打ちの「× 1.25 ＋ 1.5ms」（16K の 4 倍速で約 3.9ms）で、コマを選ぶ間隔 8.3ms（240Hz・2 vblank ごと）のうち捨てられるのが
    //   3% だけになり、届いた 216 コマ/秒のうち出たのは 112 だった（出ないコマも転送・展開して表示用 GPU を取り合う）
    const double margin = 2.0 * (decodeCostDevNs_ + dataLatencyDevNs_);
    const int64_t readyNext = now + int64_t(nextIn + dataLatencyNs_ + margin);
    return readyNext < swapAt;
}
