#include "src/videoprocess/seq/seqdecode.h"

#include "src/main/vrampolicy.h"
#include "src/main/__global__.h"
#include "src/videoprocess/seq/cpu_cores.h"
#include "cuda_kernels/split_image.h"   // splitFits（全解像度の画像の置き場に入る大きさか）

#include <QFile>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cuda_runtime.h>
#include <gpuimg/gpuimg_decode.h>
extern "C" {
#include <libavformat/avformat.h>
#include <libavutil/cpu.h>
#include <libavutil/imgutils.h>
#include <libavutil/pixdesc.h>
}

seqdecode::seqdecode(const ImageSequence& seq, const QString& fps, int threads, int pBind, QObject* parent)
    : cpudecode(seq.firstPath(), parent), seq_(seq), fps_(fps.toUtf8()), threads_(std::clamp(threads, 0, 2 * kMaxThreads)),
      pBind_(pBind)
{
    prefetch_.setCoreSplit(pBind_);
    // 動画情報のファイル名は連番の名前（a_####.png）
    VideoInfo.Name = seq_.displayName().toStdString();
}

// 8K の 16bit PNG（ノイズあり）を 285K（24 コア）で: 16 本 44.5fps・CPU 75%、22〜24 本 47.7fps・CPU 95% で
// 画面に出す前に上書きされるコマが増えた（2026-12-21）。全部は使わず 4 個残す
int seqdecode::autoThreads()
{
    const int n = std::clamp(av_cpu_count(), 1, kMaxThreads);
    return std::clamp(std::max(n - 4, n / 2), 1, kMaxThreads);
}

// 指定のとき: P / E に分かれている CPU は P コア p 本 ＋ E コア e 本（1 本目から p 本目を P コアに）。
//   分かれていない CPU は p 本（割り当てない）
void seqdecode::threadsFromSettings(int* threads, int* pBind)
{
    *threads = 0;
    *pBind = -1;
    if (!g_AppSettings.seq_threads_manual) return;
    const CpuCores& cc = cpuCores();
    const int p = std::clamp(g_AppSettings.seq_threads_p, 0, std::clamp(cc.pCount, 1, kMaxThreads));
    const int e = std::clamp(g_AppSettings.seq_threads_e, 0, std::clamp(cc.eCount, 0, kMaxThreads));
    if (cc.hybrid) {
        *threads = std::max(1, p + e);
        *pBind = p + e > 0 ? p : 1;
    } else {
        *threads = std::max(1, p);
    }
}

// ログ用: 作業スレッド n 本の P / E の内訳
static QString coreSplitText(int n, int pBind)
{
    if (pBind < 0) return QString();
    const int p = std::min(n, pBind);
    return QStringLiteral("（P コア %1・E コア %2）").arg(p).arg(n - p);
}

seqdecode::~seqdecode()
{
    prefetch_.close();   // 作業スレッドを止める（デコーダとコマの置き場は cpudecode・decode_thread が後で片付ける）
}

// 最初の画像を 1 枚の画像として image2 で開く。framerate で時間の単位が 1 / フレームレートになる（pts = コマ番号）
int seqdecode::open_input()
{
    firstPath_ = seq_.firstPath().toUtf8();
    AVDictionary* opts = nullptr;
    av_dict_set(&opts, "framerate", fps_.constData(), 0);
    if (seq_.still()) {
        // 1 枚の画像: 形式は中身から決める（png_pipe など。拡張子と中身が違うファイルも開ける）
        const int r = avformat_open_input(&fmt_ctx, firstPath_.constData(), nullptr, &opts);
        av_dict_free(&opts);
        return r;
    }
    av_dict_set(&opts, "pattern_type", "none", 0);   // 名前の % を番号の指定と読まない
    const int ret = avformat_open_input(&fmt_ctx, firstPath_.constData(), av_find_input_format("image2"), &opts);
    av_dict_free(&opts);
    return ret;
}

// GPU で読めそうな画像はヘッダだけ読む（FFmpeg は画素形式を知るために 1 枚を丸ごと CPU でデコードする。image_files.h）
int seqdecode::read_stream_info()
{
    if (qEnvironmentVariable("CUDA_VIEWER_SEQ_GPU").trimmed() != "0" && fmt_ctx->nb_streams == 1
        && readImageHeader(seq_.firstPath(), header_, seq_.layer)) {
        AVCodecParameters* par = fmt_ctx->streams[0]->codecpar;
        AVCodecID id = AV_CODEC_ID_NONE;
        switch (header_.kind) {
        case ImageHeader::Kind::Png:  id = AV_CODEC_ID_PNG;   break;
        case ImageHeader::Kind::Jpeg: id = AV_CODEC_ID_MJPEG; break;
        case ImageHeader::Kind::Tiff: id = AV_CODEC_ID_TIFF;  break;
        case ImageHeader::Kind::Exr:  id = AV_CODEC_ID_EXR;   break;
        case ImageHeader::Kind::Dpx:  id = AV_CODEC_ID_DPX;   break;
        }
        if (par->codec_type == AVMEDIA_TYPE_VIDEO && par->codec_id == id) {   // 連番は拡張子で決まるので、中身と違えば FFmpeg に任せる
            headerOnly_ = true;
            return 0;
        }
    }
    return cpudecode::read_stream_info();
}

// GPU で読めなかった: 省いていた調べものを FFmpeg でして、CPU で開く形に戻す
bool seqdecode::prepare_cpu(AVCodecParameters* par)
{
    const int w = par->width, h = par->height;
    par->width = par->height = 0;
    const int ret = avformat_find_stream_info(fmt_ctx, nullptr);
    if (ret < 0) return fail_open(QStringLiteral("ファイルの情報を読み取れません（%1）").arg(ffmpegErrStr(ret)));
    if (par->width <= 0 || par->height <= 0) {   // FFmpeg では開けない大きさ
        par->width = w; par->height = h;
        return true;                             // sizeByGpuimg_ のまま（呼んだ側が理由を出す）
    }
    if (par->width != w || par->height != h) return fail_open(QStringLiteral("画像の大きさを読み取れません"));
    sizeByGpuimg_ = false;
    set_color_info(par, par->width, par->height);
    if (par->format != AV_PIX_FMT_NONE && !setup_planes(par->format)) return fail_open(Error_String);
    return true;
}

// FFmpeg は (幅 × 8 + 1024) × (高さ + 128) が 2^31 以上の画像を開けない（av_image_check_size2。16384×16384 や 32K の 30720×17280）。
//   そのとき大きさは 0×0 のまま開くので、gpuimg でヘッダを読んで埋める。画素形式は不明のまま（try_open_gpu が決める）
bool seqdecode::fill_missing_size(AVCodecParameters* par)
{
    // 全解像度の画像の置き場は 1 辺 32768 まで（split_image.h）
    auto tooLong = [this](int w, int h) {
        return fail_open(QStringLiteral("%1x%2 の画像は開けません（1 辺 32768 まで）").arg(w).arg(h));
    };
    if (par->width > 0 && par->height > 0)
        return splitFits(par->width, par->height) || tooLong(par->width, par->height);
    if (!headerOnly_ && !readImageHeader(seq_.firstPath(), header_, seq_.layer)) return fail_open(QStringLiteral("画像の大きさを読み取れません"));
    if (!splitFits(header_.width, header_.height)) return tooLong(header_.width, header_.height);
    par->width  = header_.width;
    par->height = header_.height;
    if (header_.kind == ImageHeader::Kind::Jpeg) {   // JPEG（JFIF）は BT.601 のフルレンジ
        par->color_space = AVCOL_SPC_BT470BG;
        par->color_range = AVCOL_RANGE_JPEG;
    }
    sizeByGpuimg_ = true;
    qDebug().noquote() << QString("[seq] ヘッダで調べた: %1x%2 %3").arg(header_.width).arg(header_.height).arg(header_.pixel);
    return true;
}

bool seqdecode::initialized_ffmpeg()
{
    if (!cpudecode::initialized_ffmpeg()) return false;

    AVCodecParameters* par = fmt_ctx->streams[vd[0].stream_index]->codecpar;
    if (const int g = try_open_gpu(par); g != 0) return g > 0;
    // 名前の付いたレイヤーは FFmpeg では開けない（別のレイヤーが出るより、理由を出して止める）
    if (seq_.layer && !seq_.layer->isEmpty())
        return fail_open(QStringLiteral("レイヤー %1 を GPU でデコードできません（%2）").arg(*seq_.layer, gpuWhy_));
    if (headerOnly_ && !prepare_cpu(par)) return false;
    if (sizeByGpuimg_)
        return fail_open(QStringLiteral("%1x%2 の画像は大きすぎて CPU（FFmpeg）では読めません。GPU でもデコードできません（%3）")
                             .arg(par->width).arg(par->height).arg(gpuWhy_));

    // 作業スレッドの数と先読みの枚数: ページ固定メモリの上限に、先読み ＋ リング ＋ 転送中が収まるように
    int64_t frameBytes = par->format != AV_PIX_FMT_NONE
        ? av_image_get_buffer_size(static_cast<AVPixelFormat>(par->format), par->width, par->height, 64) : 0;
    if (frameBytes <= 0) frameBytes = int64_t(par->width) * par->height * 16;   // 分からなければ多め（RGBA の float）
    const int maxFrames = int(PinnedFramePool::budgetBytes() / std::max<int64_t>(frameBytes, 1)) - (ringSize + 3);
    //   作業スレッドはデコード設定の本数（自動 = CPU の数 − 4）まで（以前は 12 と「持てる枚数 / 2」まで。8K の 16bit PNG は
    //   1 コマ 200MB で 10 本しか立たず、1 コマの CPU 時間 ÷ 本数で頭打ちだった。2026-12-20）。先読みは作業スレッドの 2 倍まで（持てる枚数の中で）
    //   1 枚の画像は 1 本で、CPU は全部スライス並列に使う
    const int want    = seq_.still() ? 1 : threads_ > 0 ? threads_ : autoThreads();
    const int workers = std::clamp(want, 1, std::max(1, maxFrames - 2));
    const int window  = seq_.still() ? 1 : std::clamp(workers * 2, workers, std::max(workers, maxFrames));
    const int slice   = std::max(1, (av_cpu_count() + workers - 1) / workers);   // 作業スレッドで CPU を分ける
    QString why;
    if (!prefetch_.open(seq_, par, vd[0].decoder, &pinned_, g_openglDeviceID, workers, window, slice, &why)) return fail_open(why);
    qDebug().noquote() << QString("[seq] 先読み: 作業スレッド %1%5 × スライス並列 %2・先読み %3 コマ（1 コマ %4 MB）")
                              .arg(prefetch_.workers()).arg(prefetch_.sliceThreads()).arg(prefetch_.window()).arg(frameBytes / 1e6, 0, 'f', 0)
                              .arg(coreSplitText(prefetch_.workers(), pBind_));

    log_sequence();
    return true;
}

// gpuimg の出力（インターリーブ）を表す FFmpeg の画素形式（読み方は CPU デコードと同じ表で作る）。無ければ nullptr と理由
//   PNG・DPX・整数の TIFF: 8 / 16bit（16bit は gpuimg がリトルエンディアンにして出す。DPX の 10 / 12bit も 16bit に広げて出す）
//   EXR・浮動小数の TIFF: half / float。JPEG: 8bit の RGB（nvJPEG が YCbCr → RGB にする。JFIF の BT.601 フル）かグレー
static const char* gpuPixelFormat(const gpuimg_decode_info& info, QString* why)
{
    const int ch = int(info.layout);   // 1 グレー / 2 グレー＋アルファ / 3 RGB / 4 RGBA
    static const char* const kNames[4][4] = {
        { "gray",      "ya8",     "rgb24",    "rgba"      },
        { "gray16le",  "ya16le",  "rgb48le",  "rgba64le"  },
        { "grayf16le", "yaf16le", "rgbf16le", "rgbaf16le" },
        { "grayf32le", "yaf32le", "rgbf32le", "rgbaf32le" },
    };
    int row = -1;
    switch (info.sample) {
    case GPUIMG_SAMPLE_UINT8:  row = 0; break;
    case GPUIMG_SAMPLE_UINT16: row = 1; break;
    case GPUIMG_SAMPLE_HALF:   row = 2; break;
    case GPUIMG_SAMPLE_FLOAT:  row = 3; break;
    default: break;                    // 32bit の整数（EXR の uint・TIFF）
    }
    if (row < 0 || ch < 1 || ch > 4) { *why = QStringLiteral("サンプルが 32bit の整数"); return nullptr; }
    return kNames[row][ch - 1];
}

// ログ用: "PNG 8bit"・"EXR ZIP" など
static QString gpuKindText(const gpuimg_decode_info& info)
{
    static const char* const exrComp[] = {"NONE", "RLE", "ZIPS", "ZIP", "PIZ", "PXR24", "B44", "B44A", "DWAA", "DWAB"};
    static const char* const jpegCoding[] = {"baseline", "extended", "progressive", "other"};
    const int c = info.compression;
    switch (info.format) {
    case GPUIMG_FORMAT_EXR:  return QString("EXR %1").arg(c >= 0 && c < 10 ? exrComp[c] : "?");
    case GPUIMG_FORMAT_PNG:  return QString("PNG %1bit").arg(info.sample == GPUIMG_SAMPLE_UINT16 ? 16 : 8);
    case GPUIMG_FORMAT_TIFF: return QString("TIFF %1 %2bit").arg(c == 1 ? "raw" : c == 5 ? "LZW" : c == 32773 ? "PackBits" : "Deflate")
                                                            .arg(info.bytes_per_pixel * 8 / std::max(1, int(info.layout)));
    case GPUIMG_FORMAT_DPX:  return QString("DPX %1bit").arg(c);
    default:                 return QString("JPEG %1").arg(c >= 0 && c < 4 ? jpegCoding[c] : "?");
    }
}

// 2 段（展開だけ先に進める。CPU で展開する PNG）の割り振り。使わない・入らないときは split.gate = 0 のまま false。
//   作業スレッドの数は CPU とホストのメモリで決まり、VRAM は近い gate コマの置き場だけで済む
//   （前は展開の間も 1 本ごとに 作業領域 ＋ 置き場 を押さえていて、16K の 8bit RGBA は 16GB の GPU で 2 本・6.8fps だった。2026-12-23）
bool seqdecode::plan_split(const GpuNeed& n, GpuPlan* p) const
{
    if (seq_.still() || n.scratch == 0 || qgetenv("CUDA_VIEWER_SEQ_SPLIT") == "0") return false;   // 0 = 使わない（比べるとき）
    // 小さい画像は多めに置く（GPU の分の待ちを吸収する）。大きい画像は GPU の分が続けて流れる最小限。
    //   作業領域は 1 行あたり数バイト（gpuimg は出力の上でフィルタを戻す）なので、count は GPU で同時に処理する枚数の意味
    const int gate0  = std::clamp(int(2.0e9 / n.frame), 3, 8);
    const int count0 = std::clamp(int(1.2e9 / std::max(double(n.scratch), 1.0e6)), 2, 4);
    for (int g = gate0; g >= 1; g--) {
        for (int c = std::min(count0, g); c >= 1; c--) {
            if (g > 1 && c < 2) break;             // 同時に 1 枚にするより、置くコマを減らす方がよい
            const int slotCount = g + 1 + kKeepSentSplit;   // 近いコマ ＋ 受け取り中 ＋ 送って GUI が読んでいる分
            if (c * double(n.scratch) + slotCount * n.frame - n.ringBack > n.avail) continue;
            // ホスト: 展開した列（ページ固定）＋ ファイル
            const double host = n.frame * 1.01 + n.file * 1.25;
            const int byHost  = int(double(PinnedFramePool::prefetchBudgetBytes()) / host);
            p->workers = std::min(std::clamp(byHost, 1, threads_ > 0 ? threads_ : autoThreads()), n.maxWorkers);
            p->window  = p->workers + g;
            p->slotCount = slotCount;
            p->keepSent  = kKeepSentSplit;
            p->split.gate = g; p->split.count = c; p->split.bytes = n.scratch;
            return true;
        }
    }
    return false;
}

// 作業スレッド 1 本ごとに 作業領域 ＋ 置き場 を持つ割り振り（2 段でない形式）。入らなければ false
//   多いほど同時に流れて速い（8K の ZIP: 4 本で 1 枚あたり 13.8ms、8 本で 9.6ms）。PNG・TIFF・DPX は本数がメモリで決まる
//   （展開か写しを作業スレッドの CPU でするので CPU の数 − 4 まで）。EXR・JPEG は自動なら 8 本
bool seqdecode::plan_shared(const GpuNeed& n, GpuPlan* p) const
{
    int capW = threads_ > 0 ? threads_ : n.cpuBound ? autoThreads() : 8;
    if (n.cpuBound) capW = std::clamp(capW, 1, std::max(1, int(double(PinnedFramePool::budgetBytes()) / n.hostPerWorker)));
    capW = std::min(capW, n.maxWorkers);
    p->split = SeqPrefetch::Split{};
    p->keepSent = kKeepSent;
    auto fits = [&](int w, int win) {
        const int slotCount = win + 2 + kKeepSent;   // 先読み ＋ 受け取り中 ＋ 送って GUI が読んでいる分
        if (w * n.perWorker + slotCount * n.frame - n.ringBack > n.avail) return false;
        p->workers = w; p->window = win; p->slotCount = slotCount;
        return true;
    };
    if (seq_.still()) {
        // 1 枚の画像: デコードの作業領域を返した後で画面側が確保するので、足さずに大きい方だけ見る
        //   （足していたときは 30720×25000 の 8bit が、使うのは約 9GB なのに 16GB の GPU で開けなかった。2026-12-23）。
        //   画面側は入力と処理後の 2 枚。フィルタの作業用は入れるときに空きを見る（onProcVramShortage）
        if (n.frame + std::max(n.perWorker, n.display / 3.0 * 2.0) - n.ringBack > n.avail + n.display) return false;
        p->workers = p->window = p->slotCount = 1;
        return true;
    }
    for (int w = capW; w >= 1; w--) if (fits(w, w + 2)) return true;
    return fits(1, 2) || fits(1, 1);   // 入りきらない大きさ（32K など）は先読みを減らして 1 本で
}

// GPU（gpuimg）でデコードする: 最初の画像で決める。読めない形式・足りない VRAM なら 0（CPU で開く）
int seqdecode::try_open_gpu(const AVCodecParameters* par)
{
    const bool isExr  = par->codec_id == AV_CODEC_ID_EXR;
    const bool isPng  = par->codec_id == AV_CODEC_ID_PNG;
    const bool isTiff = par->codec_id == AV_CODEC_ID_TIFF;
    const bool isDpx  = par->codec_id == AV_CODEC_ID_DPX;
    gpuWhy_ = QStringLiteral("対応していない形式");
    if (!isExr && !isPng && !isTiff && !isDpx && par->codec_id != AV_CODEC_ID_MJPEG) return 0;
    auto no = [this](const QString& why) {
        gpuWhy_ = why;
        qDebug().noquote() << "[seq] GPU デコード: しない（" + why + "）。CPU（FFmpeg）で読む";
        return 0;
    };
    if (qEnvironmentVariable("CUDA_VIEWER_SEQ_GPU").trimmed() == "0") return no(QStringLiteral("CUDA_VIEWER_SEQ_GPU=0"));

    // ---- 最初の画像を読んで中身を確かめる ----
    QFile f(seq_.firstPath());
    if (!f.open(QIODevice::ReadOnly)) return no(QStringLiteral("最初の画像を開けない"));
    const QByteArray bytes = f.readAll();
    gpuimg_decode_info info{};
    info.struct_size = sizeof(info);
    const QByteArray layerName = seq_.layer.value_or(QString()).toUtf8();
    uint64_t decodeBytes = 0;   // デコードの作業領域（EXR。使わないレイヤーの分も展開する）
    if (gpuimg_probe_layer(bytes.constData(), size_t(bytes.size()), seq_.layer ? layerName.constData() : nullptr, &info, &decodeBytes) != GPUIMG_OK) return no(QString::fromUtf8(gpuimg_last_error_message()));
    if (!info.gpu_supported) return no(QString::fromUtf8(info.reason));
    if (isExr) {   // 画像の大きさは表示の範囲（データはその一部だけのことがある）
        const std::vector<ImageLayer> ls = imageLayers(bytes.constData(), size_t(bytes.size()));
        const int k = pickLayer(ls, seq_.layer, true);
        if (k < 0) return no(QStringLiteral("データが画像の外にはみ出している"));
        layer_ = ls[size_t(k)];
        info.width  = layer_.width;
        info.height = layer_.height;
    }
    layerChannels_ = int(info.layout);
    layerHalf_     = info.sample == GPUIMG_SAMPLE_HALF;
    viewChosen_    = layer_.kind == ImageLayer::Kind::Color;
    VideoInfo.layer_lo = VideoInfo.layer_hi = 0;
    QString why;
    const char* fmtName = gpuPixelFormat(info, &why);
    if (!fmtName) return no(why);
    const AVPixelFormat fmt = av_get_pix_fmt(fmtName);
    if (fmt == AV_PIX_FMT_NONE) return no(QStringLiteral("この FFmpeg に画素形式 %1 が無い").arg(fmtName));
    const size_t rowBytes = size_t(info.width) * size_t(info.bytes_per_pixel);
    if (av_image_get_linesize(fmt, info.width, 0) != int(rowBytes)) return no(QStringLiteral("画素形式 %1 の大きさが合わない").arg(fmtName));
    if (info.width != VideoInfo.width || info.height != VideoInfo.height) return no(QStringLiteral("大きさが FFmpeg の情報と違う"));

    // ---- 要るメモリ（バイト）----
    size_t freeB = 0, totalB = 0;
    if (cudaMemGetInfo(&freeB, &totalB) != cudaSuccess) { cudaGetLastError(); return no(QStringLiteral("GPU の空きを測れない")); }
    GpuNeed n;
    n.frame = double(rowBytes) * info.height;
    n.file  = double(bytes.size());
    // 開いたあとに画面側が取る分（全解像度の画像 2 枚と、その周りの予備で 3 枚分。8bit の SDR は RGBA8、ほかは 1 画素 8 バイト）も先に引く
    //   （8K の 32bit 浮動小数の TIFF で、ここで使い切って画面側の確保が VRAM 不足になった。2026-12-22）
    n.display = 3.0 * double(info.width) * double(info.height) * (info.sample == GPUIMG_SAMPLE_UINT8 && VideoInfo.color.trc == HDR_TRC_NONE && !VideoInfo.color.log ? 4.0 : 8.0);
    n.avail   = double(freeB) - vramKeepBytes(totalB) - 512.0 * 1048576.0 - n.display;
    // 上げる先の面（3 面）を持っていれば放すので、その分は空く（FFmpeg で読めない大きさのときは確保していない）
    n.ringBack = upload_ring_held() ? UploadRing::RING_SIZE * n.frame : 0.0;
    n.cpuBound = isPng || isTiff || isDpx;
    n.hostPerWorker = isPng ? n.frame * 1.05 : isDpx ? n.file * 1.15 : std::max(n.frame, n.file) * 1.15;
    // 作業スレッド 1 本の GPU の作業領域
    //   PNG : 出力の上でフィルタを戻すので小さい
    //   DPX : ファイルの分。TIFF: 展開先 ＋ ファイル
    //   EXR : gpuimg の見積もり（ファイル ＋ 全部のレイヤーの展開先 ＋ PIZ・DWA のハフマンの作業領域）に余裕を足す
    //   JPEG: 2 コマ分 ＋ ファイル
    n.perWorker = isPng  ? 1048576.0
                : isDpx  ? n.file * 1.15
                : isTiff ? n.frame * 1.15 + n.file * 1.15
                : isExr  ? double(decodeBytes) * 1.2 + 32.0 * 1048576.0
                         : 2.0 * n.frame + n.file * 1.25;
    if (gpuimg_decode_scratch_size(bytes.constData(), size_t(bytes.size()), &n.scratch) != GPUIMG_OK) n.scratch = 0;   // CPU の段が無い形式
    bool envOk = false;
    const int envW = qEnvironmentVariableIntValue("CUDA_VIEWER_SEQ_GPU_WORKERS", &envOk);   // 調べるとき: 作業スレッドの上限
    n.maxWorkers = envOk ? std::clamp(envW, 1, 64) : 2 * kMaxThreads;

    GpuPlan plan;
    if (!plan_split(n, &plan) && !plan_shared(n, &plan))
        return no(QStringLiteral("GPU の空きが足りない（空き %1 GB・1 コマ %2 MB）")
                      .arg(freeB / 1073741824.0, 0, 'f', 1).arg(n.frame / 1e6, 0, 'f', 0));

    // ---- 開く ----
    if (!prefetch_.openGpu(seq_, g_openglDeviceID, plan.workers, plan.window, plan.slotCount, rowBytes, info.width, info.height,
                           int(info.layout), int(info.sample), plan.split, &why))
        return no(why);
    keepSent_ = plan.keepSent;
    gpu_ = true;   // setup_planes が書く Decode Mode を GPU の名前に
    if (!setup_planes(fmt)) {
        const QString e = Error_String;
        prefetch_.close();
        gpu_ = false;
        if (sizeByGpuimg_) return no(e);
        if (!setup_planes(par->format)) { fail_open(Error_String); return -1; }   // 元の形式に戻せない（ふつう起きない）
        return no(e);
    }
    release_upload_ring();   // 上げる先の面は使わない（コマ置き場をそのまま送る）
    ringSlot_.assign(size_t(ringSize), -1);
    sentSlots_.clear();
    qDebug().noquote() << QString("[seq] GPU デコード（gpuimg）: %1・%2・作業スレッド %3%8・先読み %4 コマ・コマ置き場 %5 個（1 コマ %6 MB。GPU の空き %7 GB）")
                              .arg(gpuKindText(info)).arg(fmtName).arg(plan.workers).arg(plan.window).arg(plan.slotCount).arg(n.frame / 1e6, 0, 'f', 0)
                              .arg(freeB / 1073741824.0, 0, 'f', 1).arg(coreSplitText(plan.workers, pBind_));
    if (plan.split.gate > 0)
        qDebug().noquote() << QString("[seq] 展開（CPU）と GPU の処理を分ける: GPU に置く先のコマ %1・GPU で同時に %2 枚、GPU のメモリ 約 %3 GB")
                                  .arg(plan.split.gate).arg(plan.split.count)
                                  .arg((plan.slotCount * n.frame + plan.split.count * double(n.scratch)) / 1e9, 0, 'f', 1);
    log_sequence();
    return 1;
}

void seqdecode::log_sequence() const
{
    qDebug().noquote() << QString("[seq] 連番 %1: %2〜%3（%4 コマ・画像 %5 枚%6）フレームレート %7")
                              .arg(seq_.displayName()).arg(seq_.first()).arg(seq_.last()).arg(seq_.frames())
                              .arg(seq_.numbers.size())
                              .arg(seq_.missing() > 0 ? QString("・抜け %1: %2。手前の画像で埋める").arg(seq_.missing()).arg(seq_.missingSummary()) : QString())
                              .arg(QString::fromUtf8(fps_));
}

// コマ番号だけのパケット（中身は作業スレッドが読む。SeqPrefetch）
int seqdecode::read_packet()
{
    if (decode_failed_) return AVERROR_EOF;
    if (next_ >= seq_.frames()) return AVERROR_EOF;
    av_packet_unref(packet);
    packet->stream_index = vd[0].stream_index;
    packet->pts = packet->dts = next_;
    packet->duration = 1;
    packet->flags |= AV_PKT_FLAG_KEY;
    next_++;
    return 0;
}

// コマ番号のコマを作業スレッドから受け取って、リングの今の枠へ
bool seqdecode::send_video_packet()
{
    if (gpu_ && seq_.still() && !sentSlots_.empty()) {   // 1 枚の画像: デコード済みのコマ置き場をもう一度送る
        AVFrame* f = vd[0].hw_frames[ringNo];
        av_frame_unref(f);
        f->pts = f->best_effort_timestamp = packet->pts;
        ringSlot_[size_t(ringNo)] = sentSlots_.back();
        sentSlots_.pop_back();
        return true;
    }
    QString why;
    int slot = -1;
    prefetch_.setRange(VideoInfo.start_range_framesNo, VideoInfo.end_range_framesNo);   // 繰り返し再生: 先頭も先に読む
    const SeqPrefetch::Got g = prefetch_.take(int(packet->pts), vd[0].hw_frames[ringNo], gpu_ ? &slot : nullptr, &why, thread_stop_flag);
    switch (g) {
    case SeqPrefetch::Got::Frame:
        if (gpu_) {   // コマはコマ置き場にある。リングの枠にはコマ番号だけ（シークがコマ番号を見る）
            AVFrame* f = vd[0].hw_frames[ringNo];
            av_frame_unref(f);
            f->pts = f->best_effort_timestamp = packet->pts;
            if (ringSlot_[size_t(ringNo)] >= 0) prefetch_.releaseSlot(ringSlot_[size_t(ringNo)]);   // 送らずに上書き（シークの途中）
            ringSlot_[size_t(ringNo)] = slot;
        }
        return true;
    case SeqPrefetch::Got::Skip:   // 壊れた画像: 飛ばして次へ（最初の数枚だけ知らせる）
        if (skipWarned_++ < 3) qWarning().noquote() << "[seq]" << why;
        return false;
    case SeqPrefetch::Got::Fatal:
        fail_decode(why);
        return false;
    case SeqPrefetch::Got::Stopped:
        return false;
    }
    return false;
}

// GPU の連番: リングの今の枠のコマ置き場をそのまま送る（写さない）。CPU はそのまま
void seqdecode::publish_frame()
{
    if (!gpu_) { cpudecode::publish_frame(); return; }
    const int slot = ringSlot_[size_t(ringNo)];
    if (slot < 0) {   // 取れていないコマ: 前のコマを送り直してハンドシェイクだけ回す（cpudecode::publish_frame と同じ）
        if (Frame.d_plane[0] != nullptr) {
            ++inflight_frames;
            emit send_decode_image(Frame, true, video_reverse_flag);
        }
        return;
    }
    ringSlot_[size_t(ringNo)] = -1;
    const int64_t pts = vd[0].hw_frames[ringNo]->best_effort_timestamp;
    // この置き場を次に使う作業スレッドは、GUI の変換が読み終える印（consumed）を GPU の上で待つ（SeqPrefetch::waitSlotRead）
    Frame.consumed = prefetch_.slotReadEvent(slot);
    if (!viewChosen_) choose_view(prefetch_.slotPtr(slot), prefetch_.slotPitch());
    publish_device_planes(prefetch_.slotPtr(slot), prefetch_.slotPitch(), pts);
    // GUI がまだ受け取っていないコマには印が付いていないので、その分（先行 2 枚まで）と今出ているコマは返さずに持つ
    sentSlots_.push_back(slot);
    while (int(sentSlots_.size()) > keepSent_) {
        prefetch_.releaseSlot(sentSlots_.front());
        sentSlots_.pop_front();
    }
}

// 色でないレイヤーは、そのまま出すと真っ白（深度）や真っ黒（負の法線）になるので、見える範囲へ直す。
//   最初に出すコマで 1 回だけ決める（コマごとに変えると連番でちらつく）
//     法線など（XYZ）  : −1..1 に収まっていれば 0..1 へ。大きければ（位置・動き）一番大きい値に合わせて、0 が灰色になるように
//     UV・1 成分       : 0..1 に収まっていればそのまま。そうでなければ（深度）小さい値が黒・大きい値が白
//   端の 0.5% は外れ値として除く。1e9 以上は「何も無い」所の印（Blender の深度は 1e10）なので数えない
void seqdecode::choose_view(const uint8_t* plane, size_t pitch)
{
    viewChosen_ = true;
    const int w = VideoInfo.width, h = VideoInfo.height;
    const int sb = layerHalf_ ? 2 : 4;
    const size_t rowBytes = size_t(w) * size_t(layerChannels_ * sb);
    const int stepY = std::max(1, h / 512), rows = (h + stepY - 1) / stepY;
    std::vector<uint8_t> buf(rowBytes * size_t(rows));
    if (cudaMemcpy2D(buf.data(), rowBytes, plane, pitch * size_t(stepY), rowBytes, size_t(rows), cudaMemcpyDeviceToHost) != cudaSuccess) {
        cudaGetLastError();
        return;   // 範囲が分からない: 色として出す
    }
    const int stepX = std::max(1, w / 1024);
    std::vector<float> v;
    v.reserve(size_t(rows) * size_t(w / stepX + 1) * size_t(layerChannels_));
    for (int y = 0; y < rows; y++) {
        const uint8_t* r = buf.data() + size_t(y) * rowBytes;
        for (int x = 0; x < w; x += stepX)
            for (int c = 0; c < layerChannels_; c++) {
                const uint8_t* p = r + size_t(x * layerChannels_ + c) * size_t(sb);
                float f;
                if (layerHalf_) { uint16_t u; std::memcpy(&u, p, 2); f = pl_half_to_float(u); }
                else std::memcpy(&f, p, 4);
                if (std::isfinite(f) && std::abs(f) < 1.0e9f) v.push_back(f);
            }
    }
    float lo = 0.0f, hi = 1.0f;
    if (!v.empty()) {
        const auto [mn, mx] = std::minmax_element(v.begin(), v.end());
        const bool vec = layer_.kind == ImageLayer::Kind::Vector;
        const float lim = vec ? -1.01f : -0.01f;
        if (*mn >= lim && *mx <= 1.01f) {
            lo = vec ? -1.0f : 0.0f;
        } else {
            const size_t cut = v.size() / 200;
            std::nth_element(v.begin(), v.begin() + std::ptrdiff_t(cut), v.end());
            lo = v[cut];
            std::nth_element(v.begin(), v.end() - 1 - std::ptrdiff_t(cut), v.end());
            hi = v[v.size() - 1 - cut];
            if (vec) { hi = std::max(std::abs(lo), std::abs(hi)); lo = -hi; }
            if (!(hi > lo)) hi = lo + 1.0f;   // 全部同じ値
        }
    }
    const float mul = 1.0f / (hi - lo);
    set_plane_view(mul, -lo * mul);
    VideoInfo.layer_lo = double(lo);
    VideoInfo.layer_hi = double(hi);
    qDebug().noquote() << QString("[seq] レイヤー %1（%2）: %3 を黒、%4 を白にして出す").arg(layer_.name, layer_.channels).arg(lo).arg(hi);
}

// どのコマもそれだけでデコードできるので、ts（= コマ番号）からそのまま読む
int seqdecode::seek_file(int /*stream_index*/, int64_t ts, int /*flags*/)
{
    next_ = int(std::clamp<int64_t>(ts, 0, seq_.frames() - 1));
    return 0;
}

// 終端は枚数で決まる（パケットを読んで調べない）
bool seqdecode::get_last_frame_pts()
{
    const AVStream* st = fmt_ctx->streams[vd[0].stream_index];
    VideoInfo.width  = st->codecpar->width;
    VideoInfo.height = st->codecpar->height;
    set_last_frame(seq_.frames() - 1, av_q2d(st->time_base));
    return true;
}
