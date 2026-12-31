#include "src/videoprocess/nvgpu/nvdec_probe.h"
#include "src/videoprocess/cpu/pixfmt_layout.h"
#include "src/main/apicheck.h"
#include "src/main/__global__.h"

#include <QDebug>
#include <QElapsedTimer>
#include <QLibrary>
#include <algorithm>
#include <cstdint>
#include <cuda_runtime.h>

extern "C" {
#include <libavutil/hwcontext.h>
#include <libavutil/pixdesc.h>
}

const char* nvdecDecoderName(AVCodecID codec)
{
    switch (codec) {
    case AV_CODEC_ID_H264: return "h264_cuvid";
    case AV_CODEC_ID_HEVC: return "hevc_cuvid";
    case AV_CODEC_ID_AV1:  return "av1_cuvid";
    case AV_CODEC_ID_VP9:  return "vp9_cuvid";
    default:               return nullptr;
    }
}

// FFmpeg を Runtime API と同じ CUDA コンテキスト（primary context）に置く
//   既定（flags=0）だと hwcontext_cuda は cuCtxCreate で別のコンテキストを作り、そこに属するストリームは Runtime API から
//   扱えない（NVDEC の出力コピーの完了をイベントで待てなくなる）。
//   ★ AV_CUDA_USE_PRIMARY_CONTEXT を flags 引数で渡すと環境により -129（ENOTSUP）になるので、dict オプションで渡す。
//   primary_ctx → current_ctx（今カレントの primary context を使わせる）→ 既定 の順に試す。
//   ★ primary_ctx は、画面表示が先にコンテキストを作っていると "incompatible flags" で失敗する（よくある）ので、1 つ目だけで諦めない
int nvdecCreateDevice(AVBufferRef** out, int gpu, bool& shared)
{
    CUDA_OK(cudaFree(nullptr));   // primary context を先に作らせる
    auto create = [&](const char* opt) {
        AVDictionary* o = nullptr;
        if (opt) av_dict_set(&o, opt, "1", 0);
        const int r = av_hwdevice_ctx_create(out, AV_HWDEVICE_TYPE_CUDA, QByteArray::number(gpu).constData(), o, 0);
        av_dict_free(&o);
        if (r < 0) av_buffer_unref(out);
        return r;
    };
    int ret = create("primary_ctx");
    if (ret < 0) {
        qWarning() << "[nvdec] primary_ctx 失敗:" << ret << "→ current_ctx で開きます";
        ret = create("current_ctx");
    }
    shared = ret >= 0;
    if (ret < 0) {
        qWarning() << "[nvdec] current_ctx 失敗:" << ret;
        ret = create(nullptr);
    }
    return ret;
}

// nvcuvid はドライバ付属なので実行時に読み込む（Video Codec SDK のヘッダは使わない）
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

// GPU gpu がこの形式を扱えるか。扱えるなら c に上限と基数が入る
bool queryCaps(int gpu, AVCodecID codec, int log2cw, int log2ch, int bitdepth, NvDecCaps& c)
{
    static GetDecoderCapsFn fn = [] {
#ifdef _WIN32
        static QLibrary lib("nvcuvid");
#else
        static QLibrary lib("nvcuvid", 1);
#endif
        return lib.load() ? reinterpret_cast<GetDecoderCapsFn>(lib.resolve("cuvidGetDecoderCaps")) : nullptr;
    }();
    if (!fn) return false;
    c = NvDecCaps{};
    switch (codec) {   // cudaVideoCodec
    case AV_CODEC_ID_H264: c.eCodecType = 4;  break;
    case AV_CODEC_ID_HEVC: c.eCodecType = 8;  break;
    case AV_CODEC_ID_VP9:  c.eCodecType = 10; break;
    case AV_CODEC_ID_AV1:  c.eCodecType = 11; break;
    default: return false;
    }
    if (log2cw == 1 && log2ch == 1)      c.eChromaFormat = 1;   // cudaVideoChromaFormat
    else if (log2cw == 1 && log2ch == 0) c.eChromaFormat = 2;
    else if (log2cw == 0 && log2ch == 0) c.eChromaFormat = 3;
    else return false;
    c.nBitDepthMinus8 = unsigned(std::max(0, bitdepth - 8));

    int prev = 0;
    if (!CUDA_OK(cudaGetDevice(&prev)) || !CUDA_OK(cudaSetDevice(gpu))) return false;
    CUDA_OK(cudaFree(nullptr));   // cuvid はドライバ API の current context を使うので primary context を current に
    const int r = fn(&c);
    CUDA_OK(cudaSetDevice(prev));
    return r == 0 && c.bIsSupported;
}

// 片付けをまとめる（途中で戻っても漏れないように）
struct Trial {
    AVBufferRef*    device = nullptr;
    AVCodecContext* ctx = nullptr;
    AVFrame*        frame = av_frame_alloc();
    AVPacket*       pkt = av_packet_alloc();
    ~Trial()
    {
        av_packet_free(&pkt);
        av_frame_free(&frame);
        avcodec_free_context(&ctx);
        av_buffer_unref(&device);
    }
};

// 最初の 1 コマが出るまで読む。戻り値は失敗の理由（空 = 出た）
QString firstFrame(AVFormatContext* fmt, int stream, Trial& t)
{
    constexpr int kMaxPackets = 120;   // 並べ替え（B フレーム）と cuvid の遅延より十分多く。壊れた先頭で長く待たないように
    for (int n = 0; n < kMaxPackets;) {
        const int r = av_read_frame(fmt, t.pkt);
        if (r < 0) break;
        if (t.pkt->stream_index == stream) {
            n++;
            const int s = avcodec_send_packet(t.ctx, t.pkt);
            if (s < 0 && s != AVERROR(EAGAIN)) { av_packet_unref(t.pkt); return QStringLiteral("デコーダに渡せない"); }
        }
        av_packet_unref(t.pkt);
        const int g = avcodec_receive_frame(t.ctx, t.frame);
        if (g == 0) return QString();
        if (g != AVERROR(EAGAIN)) return QStringLiteral("デコードできない");
    }
    // 短い動画: 残りを出させる
    avcodec_send_packet(t.ctx, nullptr);
    return avcodec_receive_frame(t.ctx, t.frame) == 0 ? QString() : QStringLiteral("コマが出ない");
}
} // namespace

int nvdecEngines(int gpu, AVCodecID codec, int log2cw, int log2ch, int bitdepth)
{
    NvDecCaps c;
    return queryCaps(gpu, codec, log2cw, log2ch, bitdepth, c) ? int(c.nNumNVDECs) : 0;
}

bool nvdecTryStream(AVFormatContext* fmt, int stream, int gpu)
{
    static const bool enabled = qEnvironmentVariable("CUDA_VIEWER_NVDEC_EXT").trimmed() != "0";   // 0 = CPU で開く（絵を比べるとき）
    const AVCodecParameters* par = fmt->streams[stream]->codecpar;
    const AVPixFmtDescriptor* d = av_pix_fmt_desc_get(static_cast<AVPixelFormat>(par->format));
    if (!enabled || (par->codec_id != AV_CODEC_ID_H264 && par->codec_id != AV_CODEC_ID_HEVC)) return false;
    if (!d || (d->flags & AV_PIX_FMT_FLAG_RGB) || d->nb_components < 3) return false;
    // インターレースは CPU（Blackwell の 4:2:2・10bit は MBAFF を扱えない）。奇数の大きさは cuvid が偶数に伸ばすので CPU
    if (par->field_order != AV_FIELD_UNKNOWN && par->field_order != AV_FIELD_PROGRESSIVE) return false;
    if ((par->width | par->height) & 1) return false;
    NvDecCaps c;
    if (!queryCaps(gpu, par->codec_id, d->log2_chroma_w, d->log2_chroma_h, d->comp[0].depth, c)) {
        qDebug().noquote() << QString("[nvdec] GPU%1 の NVDEC は %2 %3 を扱えません").arg(gpu).arg(avcodec_get_name(par->codec_id)).arg(d->name);
        return false;
    }
    if (unsigned(par->width) > c.nMaxWidth || unsigned(par->height) > c.nMaxHeight || par->width < c.nMinWidth || par->height < c.nMinHeight
        || uint64_t(par->width) * uint64_t(par->height) / 256 > c.nMaxMBCount) return false;

    QElapsedTimer tm;
    tm.start();
    const QString what = QString("%1 · %2 · %3x%4").arg(avcodec_get_name(par->codec_id)).arg(d->name).arg(par->width).arg(par->height);
    auto no = [&](const QString& why) {
        qWarning().noquote() << QString("[nvdec] GPU%1 は %2 を扱えるが、FFmpeg で開けません（%3）").arg(gpu).arg(what, why);
        return false;
    };
    struct Back {   // GUI スレッドはいつも表示用 GPU。別の GPU で試したら戻す（t の片付けの後）
        ~Back() { CUDA_OK(cudaSetDevice(g_openglDeviceID)); }
    } back;
    Trial t;
    if (!t.frame || !t.pkt) return no(QStringLiteral("メモリ不足"));
    if (!CUDA_OK(cudaSetDevice(gpu))) return no(QStringLiteral("GPU を選べない"));
    bool shared = false;
    if (const int r = nvdecCreateDevice(&t.device, gpu, shared); r < 0) return no(QString("デバイスを開けない: %1").arg(r));
    const AVCodec* dec = avcodec_find_decoder_by_name(nvdecDecoderName(par->codec_id));
    t.ctx = dec ? avcodec_alloc_context3(dec) : nullptr;
    if (!t.ctx || avcodec_parameters_to_context(t.ctx, par) < 0) return no(QStringLiteral("デコーダが無い"));
    t.ctx->hw_device_ctx = av_buffer_ref(t.device);
    t.ctx->pkt_timebase  = fmt->streams[stream]->time_base;
    AVDictionary* o = nullptr;
    av_dict_set_int(&o, "surfaces", kNvdecSurfaces, 0);
    const int r = avcodec_open2(t.ctx, dec, &o);
    av_dict_free(&o);
    if (r < 0) return no(QString("デコーダを開けない: %1").arg(r));

    if (const QString why = firstFrame(fmt, stream, t); !why.isEmpty()) return no(why);

    // 出てきた面の形: 色差の間引きと大きさが素材と同じで、変換が読めること
    const AVFrame* f = t.frame;
    if (f->format != AV_PIX_FMT_CUDA || !f->hw_frames_ctx) return no(QStringLiteral("GPU の面で出ない"));
    const AVPixelFormat sw = reinterpret_cast<const AVHWFramesContext*>(f->hw_frames_ctx->data)->sw_format;
    const AVPixFmtDescriptor* sd = av_pix_fmt_desc_get(sw);
    PlaneLayout L;
    if (!sd || sd->log2_chroma_w != d->log2_chroma_w || sd->log2_chroma_h != d->log2_chroma_h
        || f->width != par->width || f->height != par->height || !layout_from_nvdec(sw, d->comp[0].depth, f->width, f->height, L))
        return no(QString("出力の形が違う（%1 %2x%3）").arg(sd ? sd->name : "?").arg(f->width).arg(f->height));
    qDebug().noquote() << QString("[nvdec] %1 を GPU%2 の NVDEC で開きます（出力 %3。確認 %4 ms）").arg(what).arg(gpu).arg(sd->name).arg(tm.elapsed());
    return true;
}
