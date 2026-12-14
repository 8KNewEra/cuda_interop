#include "src/videoprocess/nvgpudecode.h"
#include "src/imageprocess/procsnapshot.h"
#include "src/videoprocess/decode_gpu_map.h"
#include "src/main/gpuworklog.h"
#include "src/main/apicheck.h"

#include <QStringList>
#include <QLibrary>
#include <QElapsedTimer>
#include <QVariantMap>
#include <algorithm>
#include <cmath>

extern "C" {
#include <libavutil/hwcontext_cuda.h>
}

// ===============================
// mp4 NVIDIA向けGPUデコード
// ===============================

// NVDEC の基数（cuvidGetDecoderCaps の nNumNVDECs。取れなければ 0）。性能 HUD のデコード上限の目安に使う
//   1 タイル = 1 セッション = 1 基なので、タイル数が基数より少ない GPU は一部の基が遊ぶ
//   nvcuvid はドライバ付属なので実行時に読み込む（Video Codec SDK のヘッダは使わない）
namespace {
struct NvDecCaps {                      // CUVIDDECODECAPS（SDK 12 以降）と同じ並び
    int            eCodecType;          // IN  cudaVideoCodec
    int            eChromaFormat;       // IN  cudaVideoChromaFormat
    unsigned int   nBitDepthMinus8;     // IN
    unsigned int   reserved1[3];
    unsigned char  bIsSupported;        // OUT
    unsigned char  nNumNVDECs;          // OUT（SDK 12 以降）
    unsigned short nOutputFormatMask;
    unsigned int   nMaxWidth, nMaxHeight, nMaxMBCount;
    unsigned short nMinWidth, nMinHeight;
    unsigned char  bIsHistogramSupported, nCounterBitDepth;
    unsigned short nMaxHistogramBins;
    unsigned int   reserved3[10];
};
using GetDecoderCapsFn = int (*)(NvDecCaps*);   // CUresult CUDAAPI（x64 は呼び出し規約が 1 つ）

int nvdecEngines(int gpu, AVCodecID codec, int bitdepth)
{
    static GetDecoderCapsFn fn = [] {
#ifdef _WIN32
        static QLibrary lib("nvcuvid");
#else
        static QLibrary lib("nvcuvid", 1);
#endif
        return lib.load() ? reinterpret_cast<GetDecoderCapsFn>(lib.resolve("cuvidGetDecoderCaps")) : nullptr;
    }();
    if (!fn) return 0;
    int type;   // cudaVideoCodec
    switch (codec) {
    case AV_CODEC_ID_H264: type = 4;  break;
    case AV_CODEC_ID_HEVC: type = 8;  break;
    case AV_CODEC_ID_VP9:  type = 10; break;
    case AV_CODEC_ID_AV1:  type = 11; break;
    default: return 0;
    }
    int prev = 0;
    if (!CUDA_OK(cudaGetDevice(&prev)) || !CUDA_OK(cudaSetDevice(gpu))) return 0;
    CUDA_OK(cudaFree(nullptr));   // cuvid はドライバ API の current context を使うので primary context を current に
    NvDecCaps c{};
    c.eCodecType = type;
    c.eChromaFormat = 1;   // 4:2:0
    c.nBitDepthMinus8 = unsigned(std::max(0, bitdepth - 8));
    const int r = fn(&c);
    CUDA_OK(cudaSetDevice(prev));
    return (r == 0 && c.bIsSupported) ? int(c.nNumNVDECs) : 0;
}
} // namespace

// ==============================================================
// 開く（docs/DECODE_CORE.md 3）
//   表示用 GPU のデバイスコンテキスト → ファイル → 映像ストリーム（タイル）ごとのデコーダ → 動画情報 → 完了待ちのイベント → 音声
// ==============================================================
bool nvgpudecode::initialized_ffmpeg()
{
    if (const cudaError_t e = cudaSetDevice(g_openglDeviceID); e != cudaSuccess) {
        cudaGetLastError();
        Error_String = QStringLiteral("表示用 GPU を選べません（%1）").arg(QString::fromUtf8(cudaGetErrorString(e)));
        return false;
    }

    // リング 8 段（基底は 6）。GUI がリフレッシュより速い再生でデータが揃うのを待つコマを 3 枚まで持つため（max_decode_ahead）。
    //   勘定: 未受け取り 3 ＋ GUI の GPU 処理中 2 ＋ デコード中 1 = 6 ≦ 8
    ringSize = 8;

    packet = av_packet_alloc();
    if (!packet) { Error_String = "メモリ不足（av_packet_alloc）"; return false; }

    bool ctxShared = false;
    if (!create_display_device(ctxShared)) return false;

    int ret = avformat_open_input(&fmt_ctx, input_filename, nullptr, nullptr);
    if (ret < 0) { Error_String = QString("avformat_open_input failed: %1").arg(ffmpegErrStr(ret)); return false; }
    ret = avformat_find_stream_info(fmt_ctx, nullptr);
    if (ret < 0) { Error_String = QString("avformat_find_stream_info failed: %1").arg(ffmpegErrStr(ret)); return false; }

    // 映像ストリーム = タイル（左上から行ごとの順）
    std::vector<int> streams;
    for (unsigned i = 0; i < fmt_ctx->nb_streams; i++)
        if (fmt_ctx->streams[i]->codecpar->codec_type == AVMEDIA_TYPE_VIDEO) streams.push_back(int(i));
    if (streams.empty()) { Error_String = "No video streams found"; return false; }
    // タイル分割の動画は 1 / 2 / 4 / 8 / 16 本（cuda_kernels/tile_layout.h）。ほかの本数は並びが決まらないので開かない
    if (!tileCountSupported(int(streams.size()))) {
        Error_String = QString("映像ストリームが %1 本あります（タイル分割として扱えるのは 1 / 2 / 4 / 8 / 16 本）").arg(streams.size());
        return false;
    }

    // ビット深度（P010 で出るのは 10bit の HEVC / H.264 / AV1）
    const AVCodecParameters* par = fmt_ctx->streams[streams[0]]->codecpar;
    const bool p010Codec = par->codec_id == AV_CODEC_ID_HEVC || par->codec_id == AV_CODEC_ID_H264 || par->codec_id == AV_CODEC_ID_AV1;
    if (p010Codec)
        VideoInfo.bitdepth = (par->format == AV_PIX_FMT_YUV420P10 || par->format == AV_PIX_FMT_P010) ? 10 : 8;
    qDebug() << "bit depth:" << VideoInfo.bitdepth;

    // マルチ GPU デコード: 転送の圧縮とタイルの割り振り（開くときの設定。docs/DECODE_CORE.md 8）
    xferAlgo_  = XferCodec::parse(g_AppSettings.decode_xfer_codec);
    xferDelta_ = g_AppSettings.decode_xfer_delta;
    const std::vector<int> tileGpu = assignDecodeTiles(int(streams.size()), avcodec_get_name(par->codec_id));
    VideoInfo.tile_gpu.clear();
    for (int i = 0; i < int(streams.size()); i++)
        if (!open_tile_decoder(i, streams[i], i < int(tileGpu.size()) ? tileGpu[i] : g_openglDeviceID)) return false;

    // 動画情報（フレームの間隔は欠番の多いファイルで avg_frame_rate が下振れするので実測で補正する）
    VideoInfo.fps = getFrameRate(fmt_ctx, vd[0].stream_index);
    const double time_base_d = av_q2d(fmt_ctx->streams[vd[0].stream_index]->time_base);
    VideoInfo.pts_per_frame = 1.0 / (VideoInfo.fps * time_base_d);
    qDebug() << "1フレームのPTS数:" << VideoInfo.pts_per_frame;
    fix_frame_grid(vd[0].stream_index, time_base_d);
    if (!get_last_frame_pts()) { Error_String = "get_last_frame_pts failed"; return false; }

    describe_tile_layout(par->codec_id);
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

// 表示用 GPU の FFmpeg デバイスコンテキスト。FFmpeg を Runtime API と同じ CUDA コンテキスト（primary context）に置く
//   既定（flags=0）だと hwcontext_cuda は cuCtxCreate で別のコンテキストを作り、そこに属するストリームは Runtime API から
//   扱えない（NVDEC の出力コピーの完了をイベントで待てなくなる）。
//   ★ AV_CUDA_USE_PRIMARY_CONTEXT を flags 引数で渡すと環境により -129（ENOTSUP）になるので、dict オプションで渡す。
//   primary_ctx → current_ctx（今カレントの primary context を使わせる）→ 既定 の順に試す。ctxShared = 同じコンテキストか
bool nvgpudecode::create_display_device(bool& ctxShared)
{
    CUDA_OK(cudaFree(nullptr));   // primary context を先に作らせる
    const QByteArray gpuId = QByteArray::number(g_openglDeviceID);
    qDebug() << "GPU No:" << g_openglDeviceID;

    auto create = [&](const char* opt) {
        AVDictionary* o = nullptr;
        if (opt) av_dict_set(&o, opt, "1", 0);
        const int r = av_hwdevice_ctx_create(&hw_device_ctx, AV_HWDEVICE_TYPE_CUDA, gpuId.constData(), o, 0);
        av_dict_free(&o);
        if (r < 0 && hw_device_ctx) av_buffer_unref(&hw_device_ctx);
        return r;
    };
    int ret = create("primary_ctx");
    if (ret < 0) {
        qWarning() << "[nvgpudecode] primary_ctx 失敗:" << ffmpegErrStr(ret);
        ret = create("current_ctx");
    }
    ctxShared = ret >= 0;
    if (ret < 0) {
        // 同期できない（イベントで待てない）ので init_ready_events で警告する
        qWarning() << "[nvgpudecode] current_ctx 失敗:" << ffmpegErrStr(ret);
        ret = create(nullptr);
    }
    if (ret < 0) {
        Error_String = QString("av_hwdevice_ctx_create failed (GPU %1): %2").arg(g_openglDeviceID).arg(ffmpegErrStr(ret));
        return false;
    }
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
        if (!f) { Error_String = "av_frame_alloc failed"; return false; }
    }
    dec.tmp_frame = av_frame_alloc();   // receive_into_slot が使う
    if (!dec.tmp_frame) { Error_String = "av_frame_alloc(tmp) failed"; return false; }

    const AVStream* st = fmt_ctx->streams[streamIndex];
    const char* codec_name = avcodec_get_name(st->codecpar->codec_id);
    const char* decoder_name = selectDecoder(codec_name);
    if (!decoder_name) { Error_String = QString("Unsupported codec: %1").arg(codec_name); return false; }
    dec.decoder = avcodec_find_decoder_by_name(decoder_name);
    if (!dec.decoder) { Error_String = QString("Decoder not found: %1").arg(decoder_name); return false; }
    dec.codec_ctx = avcodec_alloc_context3(dec.decoder);
    if (!dec.codec_ctx) { Error_String = "avcodec_alloc_context3 failed"; return false; }

    // 別 GPU のタイルはその GPU のデバイスコンテキストで開く
    AVBufferRef* devctx = hw_device_ctx;
    if (dec.gpu != g_openglDeviceID) {
        devctx = remote_hw_ctx(dec.gpu);
        if (!devctx) {
            qWarning() << "[nvgpudecode] GPU" << dec.gpu << "で開けないので表示用 GPU でデコードします tile" << i;
            dec.gpu = g_openglDeviceID;
            devctx = hw_device_ctx;
        }
    }
    VideoInfo.tile_gpu.push_back(dec.gpu);
    dec.codec_ctx->hw_device_ctx = av_buffer_ref(devctx);
    if (!dec.codec_ctx->hw_device_ctx) { Error_String = "メモリ不足（av_buffer_ref）"; return false; }
    dec.codec_ctx->pkt_timebase = st->time_base;

    int ret = avcodec_parameters_to_context(dec.codec_ctx, st->codecpar);
    if (ret < 0) { Error_String = QString("avcodec_parameters_to_context failed: %1").arg(ffmpegErrStr(ret)); return false; }

    // ★ 出力サーフェスの数は cuvid の surfaces で明示する（既定 25 枚。リング 8 段 ＋ 余裕）。
    //   extra_hw_frames は使わない: *_cuvid は hwaccel ではなく自前のプールを持つデコーダで、extra_hw_frames を与えると
    //   ulNumDecodeSurfaces との整合が崩れ、シーク（flush + av_seek_frame）の後に "cuvid decode callback error" で落ちる
    AVDictionary* opts = nullptr;
    av_dict_set_int(&opts, "surfaces", ringSize + 20, 0);
    ret = avcodec_open2(dec.codec_ctx, dec.decoder, &opts);
    av_dict_free(&opts);
    if (ret < 0) {
        Error_String = QString("avcodec_open2 failed (%1): %2").arg(decoder_name).arg(ffmpegErrStr(ret));
        return false;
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
    VideoInfo.decode_mode  = vd.size() > 1
        ? QString("Tiled Multi-Stream:stream_x%1(tile:%2×%3)\n").arg(vd.size()).arg(cols).arg(rows)
        : QStringLiteral("Tiled Multi-Stream:stream_x1(tile:1)\n");

    std::map<int, int> per;
    for (int g : VideoInfo.tile_gpu) per[g]++;
    VideoInfo.gpu_nvdecs.clear();
    for (const auto& [g, n] : per) {
        const int e = nvdecEngines(g, codec, VideoInfo.bitdepth);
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
            Error_String = "cudaEventCreate(decode_ready) failed";
            return false;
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
const char*nvgpudecode::selectDecoder(const char* codec_name) {
    const char*codec{};
    if (strcmp(codec_name, "h264") == 0) {
        codec="h264_cuvid";
    } else if (strcmp(codec_name, "hevc") == 0) {
        codec="hevc_cuvid";
    }else if (strcmp(codec_name, "av1") == 0){
        codec="av1_cuvid";
    }else{
        codec=nullptr;
    }
    // ★ nullptr を std::string へ代入してはいけない（未定義動作）。
    //   対応していないコーデックのときは表示名を変えずに返す。
    //   呼び出し側は戻り値の null を見てエラーにする。
    if (codec) VideoInfo.Codec = codec;
    return codec;
}

//映像取得
void nvgpudecode::get_decode_image(){
    if(vd.size()==0){
        return;
    }else if(vd.size()==1){
        get_singledecode_image();
    }else{
        get_multidecode_image();
    }
}


// ==============================================================
// ★ デストラクタ：保留パケットを解放する
// ==============================================================
nvgpudecode::~nvgpudecode()
{
    clear_pending();
    release_remote();
}

// ==============================================================
// マルチ GPU デコード: 別 GPU のタイルの転送（docs/DECODE_CORE.md 8.5）
// ==============================================================
AVBufferRef* nvgpudecode::remote_hw_ctx(int gpu)
{
    auto it = remote_ctx_.find(gpu);
    if (it != remote_ctx_.end()) return it->second;

    AVBufferRef* ctx = nullptr;
    AVDictionary* opts = nullptr;
    av_dict_set(&opts, "primary_ctx", "1", 0);   // Runtime API と同じコンテキスト（イベントで順序を取るため）
    const int ret = av_hwdevice_ctx_create(&ctx, AV_HWDEVICE_TYPE_CUDA,
                                           QString::number(gpu).toUtf8().constData(), opts, 0);
    av_dict_free(&opts);
    if (ret < 0) {
        qWarning() << "[nvgpudecode] GPU" << gpu << "のデバイスコンテキストを作れません:" << ffmpegErrStr(ret);
        return nullptr;
    }
    remote_ctx_[gpu] = ctx;
    return ctx;
}

bool nvgpudecode::init_remote()
{
    if (remote_init_) return true;
    if (!CUDA_OK(cudaSetDevice(g_openglDeviceID))) return false;
    if (cudaStreamCreateWithFlags(&xfer_stream_, cudaStreamNonBlocking) != cudaSuccess) return false;
    bool ok = true;
    auto ck = [&](cudaError_t e) { if (e != cudaSuccess) ok = false; };
    for (int s = 0; s < kStage; s++) {
        ck(cudaEventCreateWithFlags(&local_ev_[s], cudaEventDisableTiming));
        ck(cudaEventCreateWithFlags(&h2d_ev_[s],   cudaEventDisableTiming));
    }
    for (auto& [g, ctx] : remote_ctx_) {
        Q_UNUSED(ctx);
        ck(cudaSetDevice(g));
        RemoteGpu& r = remote_[g];
        for (int s = 0; s < kStage; s++) {   // 時間を測るので DisableTiming なし
            ck(cudaEventCreate(&r.beg[s]));
            ck(cudaEventCreate(&r.end[s]));
        }
    }
    ck(cudaSetDevice(g_openglDeviceID));
    if (!ok) qWarning() << "[nvgpudecode] 転送の準備（ストリーム・イベント）に失敗:" << cudaGetErrorString(cudaGetLastError());
    cudaGetLastError();
    remote_init_ = ok;
    return remote_init_;
}

// 圧縮転送のタイルを詰めたまま GUI に渡せるか（1 行が 16 バイトの倍数・高さ偶数）。
//   渡せるなら差分は GUI の変換カーネル（decode_rows.cuh）が戻すので、転送先リング r_y / r_uv は要らない
bool nvgpudecode::packed_eligible(const AVFrame* f) const
{
    const int bps = VideoInfo.bitdepth > 8 ? 2 : 1;
    return xferAlgo_ != XferCodec::None && (f->width * bps) % 16 == 0 && f->height % 2 == 0;
}

// 転送先リング（詰めたまま渡すときは不要）と、圧縮しない転送の中継（圧縮するときは不要）
bool nvgpudecode::alloc_remote_tile(int i, AVFrame* f)
{
    VideoDecorder& d = vd[i];
    const bool needRing  = !packed_eligible(f) && d.r_y.empty();
    const bool needStage = xferAlgo_ == XferCodec::None && d.h_y.empty();
    if (!needRing && !needStage) return true;
    const int    bps    = VideoInfo.bitdepth > 8 ? 2 : 1;   // P010 は 2 バイト
    const size_t wBytes = size_t(f->width) * bps;
    const int    h      = f->height;

    if (!CUDA_OK(cudaSetDevice(g_openglDeviceID))) return false;
    if (needRing) {
        // 転送先（表示用 GPU。hw_frames と同じ段数）
        d.r_y.assign(ringSize, nullptr);
        d.r_uv.assign(ringSize, nullptr);
        for (int j = 0; j < ringSize; j++) {
            if (cudaMallocPitch((void**)&d.r_y[j],  &d.r_ypitch,  wBytes, h)     != cudaSuccess ||
                cudaMallocPitch((void**)&d.r_uv[j], &d.r_uvpitch, wBytes, h / 2) != cudaSuccess) {
                cudaGetLastError();
                qWarning() << "[nvgpudecode] 転送先の確保に失敗 tile" << i;
                return false;
            }
        }
    }
    if (needStage) {
        // 中継（ページ固定。Portable = どの GPU からも非同期コピーできる）
        d.h_y.assign(kStage, nullptr);
        d.h_uv.assign(kStage, nullptr);
        for (int s = 0; s < kStage; s++) {
            if (cudaHostAlloc((void**)&d.h_y[s],  wBytes * h,       cudaHostAllocPortable) != cudaSuccess ||
                cudaHostAlloc((void**)&d.h_uv[s], wBytes * (h / 2), cudaHostAllocPortable) != cudaSuccess) {
                cudaGetLastError();
                qWarning() << "[nvgpudecode] 中継バッファ（ページ固定メモリ）の確保に失敗 tile" << i;
                return false;
            }
        }
        d.h_rowBytes = wBytes;
        d.h_rows     = h;
        qDebug().noquote() << QString("[nvgpudecode] tile%1: GPU%2 → メインメモリ → GPU%3 で転送（1 枚 %4 MB）")
                                  .arg(i).arg(d.gpu).arg(g_openglDeviceID).arg(wBytes * h * 1.5 / 1e6, 0, 'f', 1);
    }
    return true;
}

// リングの今の枠（ringNo）の前のコマを engine が読み終えるのを、stream の後の作業に待たせる（GPU 側。CPU は待たない）
//   印は engine が変換の後に interop_stream へ記録する（VideoFrame::consumed）。upload しなかったコマ（表示のペースで捨てた）は
//   記録されないので、さらに前の記録（とっくに終わっている）を待つだけになる
void nvgpudecode::wait_slot_consumed(cudaStream_t stream)
{
    if (ringNo < 0 || ringNo >= (int)consumed_ev.size() || !consumed_ev[ringNo]) return;
    int cur = -1;
    if (cudaGetDevice(&cur) != cudaSuccess || cur != g_openglDeviceID) { cudaGetLastError(); return; }   // 印は表示用 GPU のもの
    if (cudaStreamWaitEvent(stream, consumed_ev[ringNo], 0) != cudaSuccess) cudaGetLastError();
}

// xfer_stream_ に積んだ転送の完了を decode_ready にする（GUI はこれだけ待つ）
void nvgpudecode::record_decode_ready()
{
    if (dec_sync_by_event && ringNo < (int)decode_ready_ev.size() && decode_ready_ev[ringNo]
        && cudaEventRecord(decode_ready_ev[ringNo], xfer_stream_) == cudaSuccess) {
        Frame.decode_ready = decode_ready_ev[ringNo];
        // 揃った時刻（can_skip_for_display の見込みに使う）。前にこの段で測った分は先に拾う
        if (!readyStamps_) readyStamps_.reset(new ReadyStamp[ringSize]);
        harvestDataLatency();
        ReadyStamp& st = readyStamps_[ringNo];
        st.readyNs.store(0);
        st.publishNs.store(mono_now_ns());
        if (cudaLaunchHostFunc(xfer_stream_, [](void* p) { static_cast<std::atomic<int64_t>*>(p)->store(mono_now_ns()); },
                               &st.readyNs) != cudaSuccess) {
            cudaGetLastError();
            st.publishNs.store(0);
        }
    } else {
        cudaGetLastError();
        CUDA_OK(cudaStreamSynchronize(xfer_stream_));   // 印を付けられなければ転送の終わりを待ってから渡す
        Frame.decode_ready = nullptr;
    }
}

void nvgpudecode::mark_expand_start()
{
    if (!GpuWorkLog::enabled()) return;
    if (!readyStamps_) readyStamps_.reset(new ReadyStamp[ringSize]);
    harvestDataLatency();   // この段の前の周回の分を先に書く
    ReadyStamp& st = readyStamps_[ringNo];
    if (cudaLaunchHostFunc(xfer_stream_, [](void* p) { static_cast<std::atomic<int64_t>*>(p)->store(mono_now_ns()); },
                           &st.expandStartNs) != cudaSuccess)
        cudaGetLastError();
}

// 詰めたまま渡すコマの解凍（VideoFrame::pending_expand）。engine が upload で変換ストリームに積む。
//   XferCodec は共有で持つ（デコーダが片付けても、このコマが残っていれば解凍できる）。
//   取り込み先はリングの ring 段: デコーダが次にこの段へ取り込む前に、engine がこの段を読み終えた印（consumed。
//   変換の後に記録する = 解凍の後）を GPU 側で待つ（wait_slot_consumed）ので、解凍の前に上書きされない。
//   展開先は 1 面（XferCodec）: 解凍と変換を同じ変換ストリームに積むので、次のコマの解凍は前のコマの変換の後になる
struct RingExpand : PendingExpand {
    std::vector<std::shared_ptr<XferCodec>> codecs;
    int ring = 0;
    bool run(cudaStream_t stream) override
    {
        bool ok = true;
        for (const auto& c : codecs) ok = c->expand(ring, stream) && ok;
        return ok;
    }
};

// 別 GPU のタイルを表示用 GPU のリング（r_y / r_uv の ringNo）へ送る
bool nvgpudecode::transfer_remote(const std::vector<int>& tiles)
{
    Frame.pending_expand.reset();   // 解凍が要るのは圧縮転送で詰めたまま渡すときだけ（transfer_compressed が付け直す）
    if (!init_remote()) { qWarning() << "[nvgpudecode] 転送の準備に失敗"; return false; }
    const int s = stage_;
    stage_ = (stage_ + 1) % kStage;

    // 圧縮転送。失敗したらこのコマは前フレームを再送。準備に失敗したときは xferAlgo_ が None になり、
    //   次のコマから（バッファを確保し直して）下の 2 段コピー
    if (xferAlgo_ != XferCodec::None) return transfer_compressed(tiles, s);

    // 1 段目: その GPU の既定ストリーム（cuvid の出力コピーの後）で → メインメモリ
    std::vector<int> gpus;
    for (int i : tiles) if (std::find(gpus.begin(), gpus.end(), vd[i].gpu) == gpus.end()) gpus.push_back(vd[i].gpu);
    double doneMs = 0, doneBytes = 0;
    bool ok = true;
    for (int g : gpus) {
        RemoteGpu& r = remote_[g];
        if (cudaSetDevice(g) != cudaSuccess) ok = false;   // 前の GPU で失敗していても切り替えは必ず行う
        // 前回この枠の D2H の時間（終わっていれば。待たない）
        if (r.used[s] && cudaEventQuery(r.end[s]) == cudaSuccess) {
            float ms = 0;
            if (cudaEventElapsedTime(&ms, r.beg[s], r.end[s]) == cudaSuccess) { doneMs += ms; doneBytes += r.bytes[s]; }
        }
        cudaGetLastError();   // 上の問い合わせの「まだ」（cudaErrorNotReady）を持ち越さない
        if (h2d_used_[s]) ok = ok && cudaStreamWaitEvent(0, h2d_ev_[s], 0) == cudaSuccess;
        ok = ok && cudaEventRecord(r.beg[s], 0) == cudaSuccess;
        double bytes = 0;
        for (int i : tiles) {
            if (vd[i].gpu != g) continue;
            const VideoDecorder& d = vd[i];
            const AVFrame* f = d.hw_frames[ringNo];
            ok = ok
              && cudaMemcpy2DAsync(d.h_y[s],  d.h_rowBytes, f->data[0], size_t(f->linesize[0]),
                                   d.h_rowBytes, d.h_rows,     cudaMemcpyDeviceToHost, 0) == cudaSuccess
              && cudaMemcpy2DAsync(d.h_uv[s], d.h_rowBytes, f->data[1], size_t(f->linesize[1]),
                                   d.h_rowBytes, d.h_rows / 2, cudaMemcpyDeviceToHost, 0) == cudaSuccess;
            bytes += double(d.h_rowBytes) * d.h_rows * 1.5;
        }
        // 終わりの印は失敗しても記録する（待つ側が止まらないように）
        if (cudaEventRecord(r.end[s], 0) != cudaSuccess) ok = false;
        r.used[s]  = true;
        r.bytes[s] = bytes;
    }
    if (!CUDA_OK(cudaSetDevice(g_openglDeviceID))) ok = false;
    if (doneMs > 0) emit transfer_time_ms(doneMs, doneBytes / (doneMs * 1e6));

    // 2 段目: 表示用 GPU のタイルと D2H の完了を待って → 表示用 GPU
    ok = ok && cudaEventRecord(local_ev_[s], dec_stream) == cudaSuccess
            && cudaStreamWaitEvent(xfer_stream_, local_ev_[s], 0) == cudaSuccess;
    wait_slot_consumed(xfer_stream_);   // 転送先（リングの ringNo 段）の前のコマを engine が読み終えてから書く
    for (int g : gpus) ok = ok && cudaStreamWaitEvent(xfer_stream_, remote_[g].end[s], 0) == cudaSuccess;
    mark_expand_start();
    for (int i : tiles) {
        const VideoDecorder& d = vd[i];
        ok = ok
          && cudaMemcpy2DAsync(d.r_y[ringNo],  d.r_ypitch,  d.h_y[s],  d.h_rowBytes,
                               d.h_rowBytes, d.h_rows,     cudaMemcpyHostToDevice, xfer_stream_) == cudaSuccess
          && cudaMemcpy2DAsync(d.r_uv[ringNo], d.r_uvpitch, d.h_uv[s], d.h_rowBytes,
                               d.h_rowBytes, d.h_rows / 2, cudaMemcpyHostToDevice, xfer_stream_) == cudaSuccess;
    }
    if (cudaEventRecord(h2d_ev_[s], xfer_stream_) != cudaSuccess) ok = false;
    h2d_used_[s] = true;
    if (!ok) {
        qWarning() << "[nvgpudecode] タイルの転送に失敗:" << cudaGetErrorString(cudaGetLastError());
        return false;
    }
    record_decode_ready();
    return true;
}

// 圧縮転送（XferCodec は 1 枚の別 GPU のタイルをまとめて扱う）。順序の取り方は 2 段コピーと同じ
bool nvgpudecode::transfer_compressed(const std::vector<int>& tiles, int s)
{
    std::map<int, std::vector<int>> byGpu;
    for (int i : tiles) byGpu[vd[i].gpu].push_back(i);

    const int bps = VideoInfo.bitdepth > 8 ? 2 : 1;
    // 性能 HUD: 圧縮・送出は GPU ごとに並行なので最大、展開は xfer_stream_ で順に進むので合計
    double cmpMs = 0, sendMs = 0, decMs = 0, raw = 0, comp = 0;
    double fetchMs = 0, decompMs = 0, invMs = 0;
    bool haveStats = false, ok = true;
    for (auto& [g, idx] : byGpu) {
        std::shared_ptr<XferCodec>& c = codecs_[g];
        if (!c) {
            std::vector<int> w, h;
            for (int i : idx) { w.push_back(vd[i].hw_frames[ringNo]->width); h.push_back(vd[i].hw_frames[ringNo]->height); }
            c = std::make_shared<XferCodec>();
            c->setTag("nv12");
            const bool pack = packed_eligible(vd[idx[0]].hw_frames[ringNo]);   // 詰めたまま GUI へ（差分は変換で戻す）
            if (!c->init(g, g_openglDeviceID, xferAlgo_, xferDelta_, bps, w, h, kStage, pack ? ringSize : 0)) {
                qWarning() << "[nvgpudecode] 圧縮転送を使えないので、圧縮しない転送に戻します";
                codecs_.clear();
                CUDA_OK(cudaSetDevice(g_openglDeviceID));
                xferAlgo_ = XferCodec::None;
                return false;
            }
        }
        XferCodec::Stats st;   // この枠の前回の結果（待たない）
        if (c->takeStats(s, st)) {
            cmpMs  = (std::max)(cmpMs, st.compressMs);
            sendMs = (std::max)(sendMs, st.sendMs);
            decMs    += st.expandMs;
            fetchMs  += (std::max)(0.0, st.fetchMs);
            decompMs += (std::max)(0.0, st.decompMs);
            invMs    += (std::max)(0.0, st.invMs);
            raw += st.rawBytes; comp += st.compBytes; haveStats = true;
        }
        // GPU 上の失敗（nvCOMP のチャンク・ヘッダの破損）は数フレーム遅れて分かる。表示なのでログだけ（xfer_codec.h）
        c->deviceError(true);
        std::vector<const AVFrame*> frames;
        for (int i : idx) frames.push_back(vd[i].hw_frames[ringNo]);
        ok = ok && c->compress(s, frames, h2d_used_[s] ? h2d_ev_[s] : nullptr);
    }
    if (!CUDA_OK(cudaSetDevice(g_openglDeviceID))) ok = false;
    if (haveStats && cmpMs + sendMs > 0) {
        // 実効速度 = 元の大きさ ÷ 圧縮と送出の遅い方（2 組を交互に使って重ねているため）
        emit transfer_time_ms(sendMs, raw / ((std::max)(cmpMs, sendMs) * 1e6));
        emit transfer_codec_stats(comp > 0 ? raw / comp : 0.0, cmpMs, decMs);
        emit transfer_expand_parts(fetchMs, decompMs, invMs);
    }

    // 表示用 GPU: 表示用 GPU のタイルと各 GPU の圧縮の完了を待って取り込む（詰めたまま渡すときは解凍しない: RingExpand）
    ok = ok && cudaEventRecord(local_ev_[s], dec_stream) == cudaSuccess
            && cudaStreamWaitEvent(xfer_stream_, local_ev_[s], 0) == cudaSuccess;
    wait_slot_consumed(xfer_stream_);   // 展開先（リングの ringNo 段）の前のコマを engine が読み終えてから書く
    for (auto& [g, idx] : byGpu) ok = ok && cudaStreamWaitEvent(xfer_stream_, codecs_[g]->compressedEvent(s), 0) == cudaSuccess;
    mark_expand_start();
    auto pending = std::make_shared<RingExpand>();
    pending->ring = ringNo;
    for (auto& [g, idx] : byGpu) {
        XferCodec& c = *codecs_[g];
        if (!c.packed()) {
            std::vector<XferCodec::Dst> dst;
            for (int i : idx) dst.push_back({ vd[i].r_y[ringNo], vd[i].r_ypitch, vd[i].r_uv[ringNo], vd[i].r_uvpitch });
            ok = ok && c.decompress(s, ringNo, xfer_stream_, dst);
        } else {
            // 詰めたまま渡す: 取り込みだけ。解凍は engine が upload で変換の直前に行う（出すコマだけ・Present の直後だけ。
            //   ここで送ったコマを全部解凍すると、出さないコマの解凍が描画・画面合成の時間帯に重なり、描画が vblank に遅れる。
            //   docs/DECODE_CORE.md 8.5.3）
            ok = ok && c.fetch(s, ringNo, xfer_stream_);
            pending->codecs.push_back(codecs_[g]);
            // Frame のタイルを展開先（1 面。解凍は upload で変換の直前）に向ける
            for (size_t k = 0; k < idx.size(); k++) {
                const int i = idx[k];
                Frame.d_y[i]         = c.packedPlane(int(2 * k));
                Frame.y_pitch[i]     = c.planeRowBytes(int(2 * k));
                Frame.d_uv[i]        = c.packedPlane(int(2 * k + 1));
                Frame.uv_pitch[i]    = c.planeRowBytes(int(2 * k + 1));
                Frame.tile_packed[i] = 1;
            }
            Frame.packed_delta = xferDelta_ ? 1 : 0;
        }
    }
    if (!CUDA_OK(cudaSetDevice(g_openglDeviceID))) ok = false;
    if (cudaEventRecord(h2d_ev_[s], xfer_stream_) != cudaSuccess) ok = false;   // メインメモリの枠 s は取り込みで空く
    h2d_used_[s] = true;
    if (!ok) {
        qWarning() << "[nvgpudecode] 圧縮転送に失敗:" << cudaGetErrorString(cudaGetLastError());
        return false;
    }
    Frame.pending_expand = pending->codecs.empty() ? nullptr : pending;
    xferDeferred_ = bool(Frame.pending_expand);
    record_decode_ready();
    return true;
}

// 各 GPU で自分のタイルを処理して送る（CUDA_VIEWER_PROC_SPLIT=1。IMG_PROCESS_CORE.md 5.7・5.9）。
//   cuvid の出力（表示用 GPU は dec_stream、別の GPU は既定ストリームに積まれる）をその GPU で変換・処理・圧縮し、
//   表示用 GPU のリングの段 ringSlot の取り込み先へ。engine は版が今のものと同じときだけ、それを解凍して処理後に使う
void nvgpudecode::run_split(int ringSlot)
{
    Frame.split.reset();
    Frame.split_done = nullptr;
    Frame.split_consumed = nullptr;
    static const bool on = qEnvironmentVariableIntValue("CUDA_VIEWER_PROC_SPLIT") >= 1;   // 1 = 使う・2 = 比べる（engine）
    if (!on || !Frame.proc || vd.empty() || (int)vd.size() > VideoFrame::MAX_TILES) return;
    if (!split_ && !splitTried_) {
        splitTried_ = true;
        TileSplitProc::Layout l;
        l.cols = std::max(1, VideoInfo.width_scale);
        l.count = (int)vd.size();
        l.tileW = VideoInfo.width;
        l.tileH = VideoInfo.height;
        l.rgba16 = VideoInfo.bitdepth > 8;
        l.displayDev = g_openglDeviceID;
        l.ringSlots = ringSize;
        for (int i = 0; i < l.count; i++) l.gpu.push_back(tileGpu(i));
        auto s = std::make_unique<TileSplitProc>();
        if (s->init(l)) split_ = std::move(s);
        else qWarning().noquote() << "[split] 各 GPU で処理しない（表示用 GPU で処理する）:" << s->error();
        CUDA_OK(cudaSetDevice(g_openglDeviceID));
    }
    if (!split_) return;
    std::vector<TileSplitProc::TileIn> in(vd.size());
    for (int i = 0; i < (int)vd.size(); i++) {
        const AVFrame* f = vd[i].hw_frames[ringSlot];
        in[i].y  = f->data[0]; in[i].yp  = (size_t)f->linesize[0];
        in[i].uv = f->data[1]; in[i].uvp = (size_t)f->linesize[1];
        in[i].ready = (tileGpu(i) == g_openglDeviceID) ? dec_stream : nullptr;   // 別の GPU の cuvid は既定ストリーム
    }
    TileSplitProc::Result r;
    if (split_->run(in, *Frame.proc, ringSlot, r)) {
        Frame.split = std::move(r.split);
        Frame.split_done = r.done;
        Frame.split_consumed = r.consumed;
    }
    CUDA_OK(cudaSetDevice(g_openglDeviceID));
}

void nvgpudecode::release_remote()
{
    split_.reset();   // 各 GPU の仕事を終えてから放す
    splitTried_ = false;
    codecs_.clear();   // 中で各 GPU を待ってから解放する
    for (auto& [g, r] : remote_) {
        CUDA_OK(cudaSetDevice(g));
        CUDA_OK(cudaDeviceSynchronize());
        for (int s = 0; s < kStage; s++) {
            if (r.beg[s]) cudaEventDestroy(r.beg[s]);
            if (r.end[s]) cudaEventDestroy(r.end[s]);
        }
    }
    remote_.clear();
    CUDA_OK(cudaSetDevice(g_openglDeviceID));
    if (xfer_stream_) { cudaStreamSynchronize(xfer_stream_); cudaStreamDestroy(xfer_stream_); xfer_stream_ = nullptr; }
    for (int s = 0; s < kStage; s++) {
        if (local_ev_[s]) { cudaEventDestroy(local_ev_[s]); local_ev_[s] = nullptr; }
        if (h2d_ev_[s])   { cudaEventDestroy(h2d_ev_[s]);   h2d_ev_[s] = nullptr; }
    }
    remote_init_ = false;
    for (VideoDecorder& d : vd) {
        for (uint8_t* p : d.r_y)  if (p) cudaFree(p);
        for (uint8_t* p : d.r_uv) if (p) cudaFree(p);
        for (uint8_t* p : d.h_y)  if (p) cudaFreeHost(p);
        for (uint8_t* p : d.h_uv) if (p) cudaFreeHost(p);
        d.r_y.clear(); d.r_uv.clear(); d.h_y.clear(); d.h_uv.clear();
    }
    // デコーダ（codec_ctx）も参照を持っているので、ここで外しても先には壊れない
    for (auto& [g, ctx] : remote_ctx_) if (ctx) av_buffer_unref(&ctx);
    remote_ctx_.clear();
}


// ==============================================================
// ★ リングのコマを壊さない受信
//
//   avcodec_receive_frame() は公式に
//     "the function will always call av_frame_unref(frame)
//      before doing anything else"
//   と定められている。EAGAIN / EOF で返るときも渡した AVFrame の
//   中身は先に捨てられるので、hw_frames[ringNo] を直接渡すと
//   投機的な receive が失敗しただけで取得済みのコマが消える。
//   必ずスクラッチへ受け、成功したときだけリングへ移すこと。
// ==============================================================
bool nvgpudecode::receive_into_slot(int i, int64_t* out_pts)
{
    if (i < 0 || i >= (int)vd.size())      return false;
    AVFrame* tmp = vd[i].tmp_frame;
    if (!tmp)                              return false;

    const int r = avcodec_receive_frame(vd[i].codec_ctx, tmp);
    if (r != 0) {                           // ring は触っていない
        if (r != AVERROR(EAGAIN) && r != AVERROR_EOF) warn_ffmpeg("avcodec_receive_frame", r);
        return false;
    }

    AVFrame* dst = vd[i].hw_frames[ringNo];
    // ★ 表示用 GPU のタイル: この枠の前のコマを engine が読み終えるまで、ffmpeg の既定ストリームの後の作業を待たせる
    //   （unref で面が ffmpeg のプールへ戻り、次のデコードの出力コピー（既定ストリーム）で上書きされうる）。
    //   engine の変換は non-blocking のストリームなので、既定ストリームとの暗黙の同期では守られない
    if ((vd[i].gpu < 0 || vd[i].gpu == g_openglDeviceID) && dst->data[0]) wait_slot_consumed(dec_stream);
    av_frame_unref(dst);                    // move_ref は dst が空であることを要求する
    av_frame_move_ref(dst, tmp);

    if (out_pts) *out_pts = dst->best_effort_timestamp;
    return true;
}


// ==============================================================
// ★ 保留パケットの破棄
//   flush / シーク / 終了時に呼ぶ。残したまま flush すると、
//   シーク前のパケットをシーク後のデコーダへ入れてしまう。
// ==============================================================
void nvgpudecode::clear_pending()
{
    readyFifo_.clear();   // 送り出しの深さの待ちは取り直す（シーク・flush をまたがない）
    lastSlot_ = -1;       // 一時停止中の処理し直しは、次に送ったコマから（シーク・flush で段の中身が変わる）
    // ★ シーク/flush をまたいで見送り回数を持ち越さない
    mismatch_skips_ = 0;

    for (auto& q : pending_) {
        while (!q.empty()) {
            AVPacket* p = q.front();
            q.pop_front();
            av_packet_free(&p);
        }
    }
}


// ==============================================================
// ★ ファイルからパケットを 1 本読んで pending_ へ積む
//
//   ★★ ここでデコーダへは入れない。★★
//     デコーダに溜めると *_cuvid の出力サーフェス（自前プール、
//     既定 25 枚）を食い潰してデコードが止まる。
//     圧縮パケットをアプリ側で持つぶんには桁違いに軽い。
//
//   音声パケットはその場で処理して積まない。
//   戻り値 false = EOF
// ==============================================================
bool nvgpudecode::read_into_pending()
{
    if (pending_.size() != vd.size()) pending_.resize(vd.size());

    int ret = read_packet();
    if (ret < 0) {
        av_packet_unref(packet);
        return false;                       // EOF（読めない失敗は read_packet が fail_decode 済み）
    }

    if (packet->stream_index == audio_stream_index) {
        get_decode_audio();
        av_packet_unref(packet);
        return true;
    }

    for (int i = 0; i < (int)vd.size(); i++) {
        if (packet->stream_index != vd[i].stream_index) continue;

        if ((int)pending_[i].size() >= kMaxPending) {
            // ★ ここまで溜まるのは揃えられていない証拠。放っておくと
            //   メモリが伸び続けるので、一番古いものから落とす。
            //   落とした区間は、そのタイルだけ次のキーフレームまで崩れる。
            warn_once_in_a_while(
                QString("[nvgpudecode] tile%1 の保留パケットが上限 %2 に達しました")
                    .arg(i).arg(kMaxPending));
            AVPacket* old = pending_[i].front();
            pending_[i].pop_front();
            av_packet_free(&old);
        }

        AVPacket* clone = av_packet_clone(packet);
        if (clone) pending_[i].push_back(clone);
        else       warn_ffmpeg("av_packet_clone", AVERROR(ENOMEM));   // そのタイルだけ 1 パケット欠ける
        break;
    }

    av_packet_unref(packet);
    return true;
}


// ==============================================================
// ★ pending_[i] から 1 本取り出してデコーダへ入れ、出た絵を受け取る
//
//   ★ 送ったら必ず受け取ること（入出力 1:1）。
//     受け取らずに溜めると cuvid の出力プールが枯渇する。
//   ★ EAGAIN でパケットを捨てないこと。捨てるとそのタイルだけ
//     フレームが欠けて、以降ずっとタイル間がずれる。
//     （これが元々のズレの原因だった）
//
//   戻り値 true = このストリームからフレームが 1 枚出た
// ==============================================================
bool nvgpudecode::pump_stream(int i, std::vector<bool>& got,
                              std::vector<int64_t>& pts, int& got_count)
{
    if (i < 0 || i >= (int)pending_.size() || pending_[i].empty()) return false;

    AVPacket* p = pending_[i].front();

    QElapsedTimer tm;   // 性能 HUD の内訳（prof_）
    tm.start();
    int r = avcodec_send_packet(vd[i].codec_ctx, p);
    prof_.send[tileGpu(i)] += tm.nsecsElapsed() / 1e6;

    if (r == AVERROR(EAGAIN)) {
        // 出力キューが満杯。1 枚受け取って空けてから送り直す。
        // ★ ここで pending_ から取り除かないこと（＝捨てない）
        tm.restart();
        const bool ok = receive_into_slot(i, &pts[i]);
        prof_.recv[tileGpu(i)] += tm.nsecsElapsed() / 1e6;
        if (ok) {
            if (!got[i]) { got[i] = true; got_count++; }
            return true;
        }
        return false;
    }

    // 送れたので保留から外す
    pending_[i].pop_front();
    av_packet_free(&p);

    if (r < 0) {   // 壊れたパケット等。捨てて続ける（次のキーフレームで戻る）。EOF は終端の後の送り込みなので黙る
        if (r != AVERROR_EOF) warn_ffmpeg("avcodec_send_packet", r);
        return false;
    }

    tm.restart();
    const bool ok = receive_into_slot(i, &pts[i]);
    prof_.recv[tileGpu(i)] += tm.nsecsElapsed() / 1e6;
    if (ok) {
        if (!got[i]) { got[i] = true; got_count++; }
        return true;
    }
    return false;                           // まだ出力遅延の途中
}


// ==============================================================
// ★ 警告の連打を防ぐ
//   同じ原因で毎フレーム出すと、肝心のログが流れて読めなくなる。
// ==============================================================
// ★ 呼び出し側は必ず warn_due() で先に判定すること。
//   文字列は呼ばれた時点で組み立てられるので、ここで間引いても
//   QString::arg() の確保は毎フレーム走ってしまう。
//   揃わないフレームが続くときは、まさにその確保が重なる。
bool nvgpudecode::warn_due()
{
    const int d = Frame.FrameNo - last_warn_frame_;
    return (d <= -60 || d >= 60);
}

void nvgpudecode::warn_once_in_a_while(const QString& msg)
{
    if (!warn_due()) return;
    last_warn_frame_ = Frame.FrameNo;
    qWarning().noquote() << msg;
}

// ★ 新しい絵が作れないときは前の Frame を送り直す。
//   in-flight を数えるのを忘れないこと。emit ごとに GUI から
//   receve_decode_flag が返って減算されるので、ここで足さないと
//   カウンタが下振れし、リング追い越しの検出が効かなくなる。
void nvgpudecode::resend_last_frame()
{
    if (Frame.d_y[0] == nullptr) return;
    ++inflight_frames;
    emit send_decode_image(Frame, true, video_reverse_flag);
}

// ==============================================================
// ★ タイル間の pts を揃える（max 基準・順再生のまま）
//
//   一番進んでいるタイルを基準に、「遅れているタイルだけ」を前へ進める。
//   シークはしない。
//
//   進め方は 2 段階:
//     ① デコーダ内部に溜まっている出力をまず引き出す
//        （出力遅延の差ぶんは、これだけで追いつく）
//     ② それでも足りなければ、そのストリームの pending_ から
//        パケットを入れて進める
//
//   ★ 他のタイルには触らない。全員へ一斉に送ると全員が進むので
//     差が縮まらない。読んだパケットは pending_ に積むだけで、
//     デコーダへは入れない（プールを食わない）。
//
//   ★ 揃っている間のコストは int64 の比較 N 回だけで、そのまま return する。
// ==============================================================
bool nvgpudecode::align_tiles_pts(std::vector<int64_t>& pts)
{
    const int N = (int)vd.size();
    if (N <= 1) return true;
    if ((int)pending_.size() != N) pending_.resize(N);

    const int64_t tol = half_frame_pts();   // 許容誤差は半フレーム

    std::vector<bool> dummy_got(N, true);   // ここでは got を進めない
    int dummy_count = N;                    // pump_stream の参照引数を埋めるだけ

    for (int round = 0; round < kAlignMaxRounds; round++) {

        // ---- 基準 = 一番進んでいるタイル（max）----
        int64_t target = AV_NOPTS_VALUE;
        for (int i = 0; i < N; i++) {
            if (pts[i] == AV_NOPTS_VALUE) continue;
            if (target == AV_NOPTS_VALUE || pts[i] > target) target = pts[i];
        }
        if (target == AV_NOPTS_VALUE) return false;   // 1 枚も取れていない

        bool aligned   = true;
        bool advanced  = false;
        bool need_read = false;

        for (int i = 0; i < N; i++) {
            if (pts[i] != AV_NOPTS_VALUE && pts[i] + tol >= target) continue;

            // ① デコーダ内部の出力遅延ぶんを引き出す
            //   ★ 投機的に進めるので receive_into_slot を使うこと。
            //     直接 receive すると失敗時に取得済みのコマが消える。
            while (pts[i] == AV_NOPTS_VALUE || pts[i] + tol < target) {
                if (!receive_into_slot(i, &pts[i])) break;
                advanced = true;
            }

            // ② 足りなければ、このストリームにだけパケットを入れて進める
            int spin = 0;
            while ((pts[i] == AV_NOPTS_VALUE || pts[i] + tol < target) &&
                   !pending_[i].empty() && spin < kLoopGuard) {
                if (pump_stream(i, dummy_got, pts, dummy_count)) advanced = true;
                spin++;
            }

            if (pts[i] == AV_NOPTS_VALUE || pts[i] + tol < target) {
                aligned = false;
                if (pending_[i].empty()) need_read = true;
            }
        }

        if (aligned) return true;

        // 追いつかせる材料が無いなら読み足す（pending_ に積むだけ）
        if (need_read) {
            if (!read_into_pending()) return false;   // EOF
            continue;
        }

        if (!advanced) return false;        // これ以上進めない
    }

    return false;
}


// ==============================================================
// ★ タイル間 pts 不一致の検出
//
//   align_tiles_pts() で揃えているので通常は出ない。
//   出た場合は「同じ表示フレームに別の絵のタイルが混ざっている」ので、
//   絵が割れる。再発を取り逃がさないための保険。
// ==============================================================
bool nvgpudecode::check_tile_pts_mismatch()
{
    const int N = (int)vd.size();
    if (N <= 1) return true;

    const int64_t tol = half_frame_pts();
    const int64_t base = vd[0].hw_frames[ringNo]->best_effort_timestamp;

    for (int i = 1; i < N; i++) {
        const int64_t p = vd[i].hw_frames[ringNo]->best_effort_timestamp;
        const int64_t d = (p > base) ? (p - base) : (base - p);
        if (d > tol) {
            mismatch_total_++;
            // ★ warn_once_in_a_while は間引きが強すぎてこの検出を隠すので使わない
            if (mismatch_total_ <= 10 || (mismatch_total_ % 100) == 0) {
                qWarning().noquote()
                    << QString("[nvgpudecode] TILE PTS MISMATCH tile%1 pts=%2 vs tile0=%3 "
                               "(%4 frames) FrameNo=%5 累計=%6")
                           .arg(i).arg(p).arg(base)
                           .arg((double)(p - base) / VideoInfo.pts_per_frame, 0, 'f', 1)
                           .arg(Frame.FrameNo).arg(mismatch_total_);
            }
            return false;
        }
    }
    return true;
}


// ==============================================================
// 再生の 1 コマ（get_singledecode_image / get_multidecode_image 共通の下ごしらえ）
// ==============================================================
// シーク・逆再生なら flush して目標の手前のキーフレームへ。範囲の端に来たら high_res_seek_frame で反対の端へ行き、
//   そこでコマを送るので false（このコマは済んだ）
bool nvgpudecode::prepare_next_frame()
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
    } else if (Frame.FrameNo + 1 > VideoInfo.end_range_framesNo) {   // 順再生で範囲の終端: 始端へ
        high_res_seek_frame(Frame.FrameNo + 1, false);
        return false;
    }
    return true;
}

// 全デコーダ（映像・音声）を flush し、保留パケットも捨てる（シーク前のパケットをシーク後のデコーダへ入れない）
void nvgpudecode::flush_decoders()
{
    if (audio_ctx) avcodec_flush_buffers(audio_ctx);
    for (auto& dec : vd) avcodec_flush_buffers(dec.codec_ctx);
    clear_pending();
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
bool nvgpudecode::decode_single_packet()
{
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

//映像シングルストリーム
void nvgpudecode::get_singledecode_image() {
    if (!prepare_next_frame()) return;

    // ★ 終端（読めない失敗も）を何回見たか。終端 → 読み直し → 終端 を永久に繰り返さない
    //   （ここは processFrame のミューテックスの中なので、回り続けると GUI まで固まる）
    int eof_rounds = 0;
    while (!thread_stop_flag) {
        const int ret = read_packet();

        // ---------- EOF（読めない失敗も。そのときは read_packet が fail_decode 済みなので抜ける）----------
        if (ret < 0) {
            av_packet_unref(packet);
            if (decode_failed_) return;
            send_eof(0);
            if (receive_into_slot(0)) break;

            // 終端→先頭に戻ってループ（2 回目の終端は範囲の終わりと同じ扱い）
            if (Frame.FrameNo < VideoInfo.end_range_framesNo - 1 && ++eof_rounds < 2) {
                flush_decoders();
                seek_file(vd[0].stream_index, frame_to_pts(Frame.FrameNo + 1), AVSEEK_FLAG_ANY);
                continue;
            }
            emit decode_end();
            high_res_seek_frame(VideoInfo.start_range_framesNo, false);   // ここで 1 コマ送るので、下の送り出しはしない
            return;
        }

        bool got = false;
        if (packet->stream_index == audio_stream_index) get_decode_audio();
        else if (packet->stream_index == vd[0].stream_index) got = decode_single_packet();
        av_packet_unref(packet);
        if (got) break;
    }
    if (thread_stop_flag) return;   // 閉じる途中

    publish_decode_frame();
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

        if (Frame.FrameNo >= VideoInfo.end_range_framesNo) {
            emit decode_end();
            high_res_seek_frame(VideoInfo.start_range_framesNo,false);
            // ★ high_res_seek_frame の中で既に1フレーム emit しているので抜ける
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
    if (!align_tiles_pts(pts)) {
        warn_once_in_a_while(
            QString("[nvgpudecode] タイルの pts がまだ揃っていません FrameNo=%1")
                .arg(Frame.FrameNo));
    }

    publish_decode_frame(&got_frame);
    emit_decode_breakdown(total.nsecsElapsed() / 1e6);
}

// 性能 HUD: デコード（待ち）の内訳を送る（表示用 GPU を先頭に、GPU ごとの送る・受け取る）
void nvgpudecode::emit_decode_breakdown(double totalMs)
{
    QVariantList parts;
    double sum = prof_.read + prof_.xfer + prof_.split;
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
    if (prof_.split > 0) add("split", QStringLiteral("Per-GPU proc"), prof_.split);
    add("other", QStringLiteral("Other"), (std::max)(0.0, totalMs - sum));
    emit decode_breakdown(parts);
}

// ==============================================================
// リングの段 ringNo のタイルを Frame に載せ、各 GPU の処理（run_split）と補正前のタイルの受け渡しを積み、
//   decode_ready・consumed を付ける（publish_decode_frame と、一時停止中に処理し直す refresh_paused_frame）。
//   補正前のタイル（NV12 / P010）は、各 GPU で処理した結果があり、engine が補正前を使わない（比較表示・スポイトを
//   使っていない: ProcParamsHub::needInput）ときは送らない（Frame.no_input。3-4b の 2 回目。IMG_PROCESS_CORE.md 5.9）。
//   送ると表示用 GPU が毎コマ取り込み・変換をし、engine も届くのを待つので、各 GPU で処理する経路が 1 コマずつしか流れなかった
// ==============================================================
nvgpudecode::SlotResult nvgpudecode::stage_slot()
{
    Frame.src_mode   = SRC_NV12_TILE;
    // ★ d_y/d_uv は MAX_TILES 本しかないので、本数もそこで頭打ちにする。
    //   ポインタを詰めるループだけ clamp されていて、本数が抜けていた。
    Frame.tile_count = std::min((int)vd.size(), (int)VideoFrame::MAX_TILES);
    Frame.tile_w     = VideoInfo.width;
    Frame.tile_h     = VideoInfo.height;

    std::vector<int> remoteTiles;   // このコマで別の GPU から送るタイル（transfer_remote）
    for (uint8_t& p : Frame.tile_packed) p = 0;   // 詰めたタイルは transfer_compressed が付け直す
    Frame.packed_delta = 0;
    Frame.pending_expand.reset();
    for (int i = 0; i < (int)vd.size() && i < VideoFrame::MAX_TILES; i++) {
        AVFrame* f = vd[i].hw_frames[ringNo];
        if (vd[i].gpu >= 0 && vd[i].gpu != g_openglDeviceID) {
            // 別の GPU でデコードしたタイル: 表示用 GPU のリングへ送ってから、そちらを渡す
            if (!alloc_remote_tile(i, f)) {
                // 確保は毎コマやり直しても同じ結果なので止める（VRAM・ページ固定メモリの不足）
                fail_decode(QStringLiteral("GPU %1 のタイルの転送先を確保できません（VRAM かメインメモリの不足）").arg(vd[i].gpu));
                return SlotFatal;
            }
            // 詰めたまま渡すときは r_y が無い（transfer_compressed が展開先に向け直す）
            Frame.d_y[i]      = vd[i].r_y.empty()  ? nullptr : vd[i].r_y[ringNo];
            Frame.y_pitch[i]  = vd[i].r_ypitch;
            Frame.d_uv[i]     = vd[i].r_uv.empty() ? nullptr : vd[i].r_uv[ringNo];
            Frame.uv_pitch[i] = vd[i].r_uvpitch;
            remoteTiles.push_back(i);
            continue;
        }
        Frame.d_y[i]      = f->data[0];
        Frame.y_pitch[i]  = (size_t)f->linesize[0];
        Frame.d_uv[i]     = f->data[1];
        Frame.uv_pitch[i] = (size_t)f->linesize[1];
    }
    {
        QElapsedTimer ts;   // 性能 HUD の内訳（各 GPU で処理する仕事を積む）
        ts.start();
        run_split(ringNo);   // 各 GPU で処理する（CUDA_VIEWER_PROC_SPLIT。ふだんは何もしない）
        prof_.split += ts.nsecsElapsed() / 1e6;
    }
    Frame.no_input = Frame.split && !ProcParamsHub::instance().needInput();

    // ==============================================================
    // ★ NVDEC の出力コピー完了を記録する
    //
    //   cuviddec.c の cuvid_output_frame は cuMemcpy2DAsync を積むだけで
    //   cuStreamSynchronize を呼ばずに戻る。したがって Frame.d_y が指す
    //   NV12 面はこの時点でまだ転送中。GUI 側に GPU 側で待たせる。
    //   ★ dec_stream は NULL（既定ストリーム）でも正常。判定は
    //     dec_sync_by_event で行うこと。
    //   補正前を送らないコマ（no_input）は表示用 GPU のタイルの分だけ（engine は読まないが、印は同じ形で付ける）
    // ==============================================================
    if (!remoteTiles.empty() && !Frame.no_input) {
        // 別の GPU のタイルがあるコマ: 転送して decode_ready を記録（transfer_remote）
        QElapsedTimer tx;   // 性能 HUD の内訳（転送の発行）
        tx.start();
        const bool sent = transfer_remote(remoteTiles);
        prof_.xfer += tx.nsecsElapsed() / 1e6;
        if (!sent) return SlotXferFailed;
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
    return SlotOk;
}

// 一時停止中の送り直しの前（decode_thread::processFrame）: 最後のコマを、今の処理の版で各 GPU で処理し直す。
//   補正前を送っていないコマで比較表示・スポイトが ON になったとき、処理がすべて OFF になったとき（engine が補正前を出す）も
//   補正前を送り直す。リングの段は最後のコマのまま（engine は読み終えている = consumed）
void nvgpudecode::refresh_paused_frame()
{
    if (!split_ || lastSlot_ < 0 || !Frame.proc || Frame.d_y[0] == nullptr) return;
    ProcParamsHub& hub = ProcParamsHub::instance();
    const ProcSnapshotPtr cur = hub.current();
    if (!cur) return;
    const bool stale     = cur->version != Frame.proc->version;
    const bool wantInput = Frame.no_input && (hub.needInput() || CUDA_ImageProcess::proc_is_identity(cur->params));
    if (!stale && !wantInput) return;
    const VideoFrame prevFrame = Frame;
    const int saved = ringNo;
    ringNo = lastSlot_;
    Frame.proc = cur;
    const SlotResult sr = stage_slot();
    ringNo = saved;
    if (sr != SlotOk) {
        Frame = prevFrame;   // 送り直しは前のまま（次の送り直しでもう一度試す）
        if (sr == SlotXferFailed) qWarning() << "[nvgpudecode] 一時停止中の処理し直しで転送に失敗（前の絵のまま）";
    }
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

    Frame.proc = ProcParamsHub::instance().current();   // このコマの処理パスの値の版（3-3。IMG_PROCESS_CORE.md 5.6）
    const SlotResult sr = stage_slot();
    if (sr == SlotFatal) return;
    if (sr == SlotXferFailed) {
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
    lastSlot_ = ringNo;   // 一時停止中に処理し直すときの段（refresh_paused_frame）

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
    //   vsync オフ・高速（g_vsync_paced = false）は待たない: 届いたコマを全部描くので表示の GPU の仕事が多く、待つと
    //   デコード側の転送と重なりにくくなって 137 → 122fps に落ちた。締め切りが無いので遅れても速さは落ちない
    if (Frame.decode_ready && g_vsync_paced) {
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

//高精度シーク
void nvgpudecode::high_res_seek_frame(int targetFrameNo,bool heavy_UI_flag)
{
    //0より低い、最大フレーム数より多い数値が来た場合は修正
    if(targetFrameNo<VideoInfo.start_range_framesNo){
        if(video_play_flag){
            targetFrameNo = VideoInfo.end_range_framesNo;
        }else{
            //停止時は始端固定 3、10、30秒送りの場合で範囲外の場合は始端に待機させる
            targetFrameNo = VideoInfo.start_range_framesNo;
        }
    }else if(targetFrameNo>VideoInfo.end_range_framesNo){
        if(video_play_flag){
            targetFrameNo = VideoInfo.start_range_framesNo;
        }else{
            //停止時は終端固定 3、10、30秒送りの場合で範囲外の場合は終端に待機させる
            targetFrameNo = VideoInfo.end_range_framesNo;
        }
    }else if(Frame.FrameNo < 0){
        //0以下の処理
        targetFrameNo = VideoInfo.end_range_framesNo;
    }
    // 重い処理が始まったらUIを止める
    if(heavy_UI_flag){
        //UIはfalse
        emit heavy_process_signal(false);
    }

    if(vd.size()==0){
        return;
    }else if(vd.size()==1){
        high_res_seek_frame_single(targetFrameNo);
    }else{
        high_res_seek_frame_multi(targetFrameNo);
    }

    // 重い処理が終わったらUIを戻す
    if(heavy_UI_flag){
        emit heavy_process_signal(true);
    }
}

//高精度シークシングルストリーム（目標の手前のキーフレームから目標のコマまでデコードする）
void nvgpudecode::high_res_seek_frame_single(int targetFrameNo){
    flush_decoders();
    seek_file(vd[0].stream_index, frame_to_pts(targetFrameNo), AVSEEK_FLAG_BACKWARD);

    // 1 つ手前のコマ（コマ戻し用。最初は目標の 1 つ前）
    int FrameNo = std::max(0, targetFrameNo - 1);
    // ★ 終端に当たってデコーダも空、という状態を何回見たか。目標が実在しない位置だと、読み直し → 終端 を永久に繰り返す
    int eof_rounds = 0;

    while (!thread_stop_flag) {
        // 1 コマ出るまで読む（★ 内側にも停止要求を見せる。1 回のスキャンが長いファイルで閉じるときに待たされない）
        while (!thread_stop_flag) {
            const int ret = read_packet();

            // ---------- EOF（読めない失敗も。read_packet が fail_decode 済み）----------
            if (ret < 0) {
                av_packet_unref(packet);
                send_eof(0);
                if (receive_into_slot(0)) break;

                // ★ デコーダも空。これ以上このファイルから先へは進めない。1 回だけ読み直しを許し、それでも届かなければ諦める
                if (++eof_rounds >= 2) {
                    publish_seek_fallback(targetFrameNo);
                    return;
                }
                // 終端→先頭に戻ってループ
                const int64_t seek_frame = (Frame.FrameNo < VideoInfo.end_range_framesNo - 1) ? Frame.FrameNo + 1 : 0;
                flush_decoders();
                seek_file(vd[0].stream_index, frame_to_pts(seek_frame), AVSEEK_FLAG_ANY);
                continue;
            }

            // ★ 映像以外（音声など）のパケットもここで解放する（シークはキーフレームから目標まで読み続けるので、
            //   取りこぼすとその区間ぶん丸ごと漏れる）
            const bool got = packet->stream_index == vd[0].stream_index && decode_single_packet();
            av_packet_unref(packet);
            if (got) break;
        }

        //1 つ手前のコマを覚えてから、今のコマの番号を出す
        back1FrameNo = FrameNo;
        FrameNo = pts_to_frame(vd[0].hw_frames[ringNo]->best_effort_timestamp);
        if (targetFrameNo <= FrameNo) {
            publish_decode_frame();
            break;
        }
    }
}

//高精度シークマルチストリーム
void nvgpudecode::high_res_seek_frame_multi(int targetFrameNo){
    const int N = (int)vd.size();
    if ((int)pending_.size() != N) pending_.resize(N);

    flush_decoders();
    seek_file(vd[0].stream_index, frame_to_pts(targetFrameNo), AVSEEK_FLAG_BACKWARD);

    // 1 つ手前のコマ（コマ戻し用。最初は目標の 1 つ前）
    int FrameNo = std::max(0, targetFrameNo - 1);

    while(!thread_stop_flag){
        std::vector<bool>    got_frame(N, false);
        std::vector<int64_t> pts(N, AV_NOPTS_VALUE);
        int got_count = 0;
        const bool eof = collect_tile_frames(got_frame, pts, got_count);

        // -------------------------------------------------------------
        // ★ 終端では各デコーダが出力遅延ぶんのコマを抱えている
        //
        //   ファイルを読み切っても、*_cuvid の中には最後の数コマが残って
        //   いる（実測 3 コマ）。1 枚だけ受け取って終わると、そのぶん手前で
        //   止まる（実測: target=433 に対して全タイル 430 で停止）。
        //   ここで各タイルを「目標に届く」か「空になる」まで引き切る。
        //
        //   ★ 外側のループで少しずつ引き出す形にしてはいけない。
        //     リングの段は publish_decode_frame() でしか進まないので、
        //     全タイルが揃わないラウンドが 1 度でも挟まると、先に空へ
        //     なったタイルだけ古い絵が残って pts が食い違う。結果、
        //     1 ラウンドで止めるより手前へ戻る（実測: 2355 -> 2350）。
        //     引き切るのはこの 1 箇所で完結させること。
        //
        //   ★ 取得済みのタイルも対象にしてよい。receive_into_slot() は
        //     失敗時にリングを触らないので、空振りしても壊れない。
        // -------------------------------------------------------------
        //   ★ ここで一度に数コマ進むため、1 コマ戻しの行き先を
        //     「前ラウンドの番号」で済ませられない。タイル 0 が実際に
        //     通過したコマを控えておく（実測: 433 まで引き切ったのに
        //     戻し先が 429 のまま残っていた）。
        bool drain_tracked_back = false;
        if (eof) {
            // ★ 番号の算出は pts_to_frame() に通す。全タイルが同じ
            //   pts_per_frame を通るので、タイル間の関係は崩れない。
            const double ppf = VideoInfo.pts_per_frame;
            for (int i = 0; i < N; i++) {
                send_eof(i);
                for (;;) {
                    // 目標に届いているならそれ以上進めない（行き過ぎ防止）
                    if (got_frame[i] && ppf > 0.0 && pts[i] != AV_NOPTS_VALUE &&
                        pts_to_frame(pts[i]) >= targetFrameNo) break;

                    const int64_t before = pts[i];              // 上書き前の位置
                    if (!receive_into_slot(i, &pts[i])) break;   // デコーダが空
                    if (!got_frame[i]) { got_frame[i] = true; got_count++; }

                    if (i == 0 && before != AV_NOPTS_VALUE && ppf > 0.0) {
                        back1FrameNo = pts_to_frame(before);
                        drain_tracked_back = true;
                    }
                }
            }
        }

        // ★ シーク直後はタイル間のずれが一番出やすい。ここで必ず揃える。
        //   flush 直後なので各デコーダは空から始まっており、通常は揃う。
        align_tiles_pts(pts);

        //フレーム番号記憶
        //   ★ ドレインで実際の 1 つ手前を掴めた場合はそちらを優先する。
        if (!drain_tracked_back) back1FrameNo = FrameNo;
        FrameNo = pts_to_frame(vd[0].hw_frames[ringNo]->best_effort_timestamp);

        //ターゲットフレームの番号かどうか判定
        if(targetFrameNo<=FrameNo){
            publish_decode_frame(&got_frame);
            break;
        }

        if (eof) {
            // ★ 目標へ届かないまま終端。黙って抜けると
            //   「末尾へシークしたのに画が変わらない」になるので、
            //   取れている最後のコマを出す。
            publish_seek_fallback(targetFrameNo);
            break;
        }
    }
}

// =============================================================================
// ★ 届かなかったシークの後始末
//
//   ここへ来るのは end_range_framesNo が実際の最終フレームより後ろを
//   指しているとき。取れている最後のコマを出せば、スライダーは
//   publish_decode_frame() の中で実在する位置へ吸い付く。
//
//   原因（fps / pts_per_frame の取り違え か、ファイル側の尺の不一致）を
//   切り分けられるよう、判断に要る数値を 1 行にまとめて出しておく。
// =============================================================================
void nvgpudecode::publish_seek_fallback(int targetFrameNo)
{
    const int64_t ts   = vd[0].hw_frames[ringNo]->best_effort_timestamp;
    const double  ppf  = VideoInfo.pts_per_frame;
    const int     from = (ppf > 0.0 && ts != AV_NOPTS_VALUE) ? pts_to_frame(ts) : -1;

    // タイル別の到達位置。ここがバラバラなら出力遅延の差、
    // 揃っていればファイル側にそのコマが無い（または届く前に止まっている）。
    QString tiles;
    for (int i = 0; i < (int)vd.size(); i++) {
        const int64_t t = vd[i].hw_frames[ringNo]->best_effort_timestamp;
        tiles += QString(" t%1=%2").arg(i)
                     .arg((ppf > 0.0 && t != AV_NOPTS_VALUE) ? pts_to_frame(t) : -1);
    }

    qWarning().noquote() << QString(
        "[nvgpudecode] 終端へ届きませんでした"
        " target=%1 reached=%2 last_pts=%3"
        " end_range=%4 max=%5 pts_per_frame=%6 fps=%7%8")
        .arg(targetFrameNo).arg(from).arg((qlonglong)ts)
        .arg(VideoInfo.end_range_framesNo).arg(VideoInfo.max_framesNo)
        .arg(ppf).arg(VideoInfo.fps).arg(tiles);

    publish_decode_frame();
}
