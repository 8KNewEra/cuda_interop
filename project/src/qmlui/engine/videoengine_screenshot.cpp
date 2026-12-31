// ==============================================================
// VideoEngine: 画像保存（全解像度の処理後を PNG / TIFF / BMP / JPEG で保存する。docs/IMG_PROCESS_CORE.md 10 節）
//   1. 保存する GPU を決める: VRAM の空きがいちばん多い GPU（表示用 GPU と、もう動いている GPU が候補）。
//      必要な量（写し先 ＋ 10bit → 8bit の写し先 ＋ 圧縮の作業領域 kEncoderBand × 7 ＋ 残し）が入らなければ保存しない
//   2. 写し先をその GPU に作り、全解像度の処理後を面ごとに写す（cudaMemcpy3DPeerAsync。変換のストリームで積むので、
//      このコマの処理の後・次のコマが処理後を書き換える前に写る。圧縮はしない（1 回きりの転送））
//   3. 10bit 経路で 8bit 保存なら、その GPU で RGBA16 → RGBA8 に丸める（写し先を texture にして同じカーネル）
//   4. 圧縮・書き出しは別スレッドで、その GPU の gpuimg::Encoder。終わったら Encoder・写し先・ストリームを全部放す
//   VR・立体の素材は、見えている画面を保存することもできる（shotAsView。表示用 GPU で描き、2 の代わりにする）
//   透明度のある画像は、背景が市松模様なら PNG / TIFF に透明のまま保存する（shotWithAlpha）。黒・白なら重ねた見た目どおり
//   写し先と作業領域を表示用 GPU に常駐させない（32K 10bit で写し先だけ 4.25 GB。再生中の余裕を食っていた）
// ==============================================================
#include "src/qmlui/engine/videoengine.h"
#include "src/main/vrampolicy.h"
#include "src/qmlui/diag/gpumemlog.h"
#include "src/main/apicheck.h"

#include <QDebug>
#include <QDir>
#include <QFileInfo>
#include <QThread>
#include <QThreadPool>
#include <QRunnable>
#include <gpuimg/gpuimg.hpp>
#include <cuda.h>   // cuDevicePrimaryCtxGetState

namespace {

// 圧縮が 1 回に扱う行の量（gpuimg の band_bytes。GPU のメモリは約 7 倍使う）
constexpr size_t kEncoderBand = size_t(256) << 20;
constexpr double kEncoderBytes = 7.0 * double(kEncoderBand);
// 保存する GPU に残す分
constexpr double kShotKeepBytes = 0.5e9;

// 画像保存の形式（設定 screenshot_*）
gpuimg::EncodeParams makeScreenshotParams(QString& ext)
{
    gpuimg_compression level = GPUIMG_COMPRESSION_FAST;
    if (g_AppSettings.screenshot_mode == "normal")    level = GPUIMG_COMPRESSION_NORMAL;
    else if (g_AppSettings.screenshot_mode == "high") level = GPUIMG_COMPRESSION_HIGH;

    if (g_AppSettings.screenshot_format == "tiff") {
        ext = "tif";
        gpuimg::EncodeParams p(GPUIMG_FORMAT_TIFF);
        if (g_AppSettings.screenshot_tiff_compression == "none") p.tiffUncompressed();
        else                                                       p.tiffDeflate().compressionLevel(level);
        return p;
    }
    if (g_AppSettings.screenshot_format == "bmp") {
        ext = "bmp";
        return gpuimg::EncodeParams(GPUIMG_FORMAT_BMP);
    }
    if (g_AppSettings.screenshot_format == "jpg") {
        ext = "jpg";
        return gpuimg::EncodeParams(GPUIMG_FORMAT_JPEG)
            .jpegQuality(g_AppSettings.screenshot_jpeg_quality)
            .jpegSubsampling(g_AppSettings.screenshot_jpeg_subsampling.toInt());
    }
    ext = "png";
    gpuimg::EncodeParams p(GPUIMG_FORMAT_PNG);
    p.compressionLevel(level);
    return p;
}

// この GPU の primary context がもう動いているか（作らずに状態だけ見る）。
//   動いていない GPU で保存すると primary context をこちらの既定のフラグで作ってしまい、後でその GPU を
//   デコードに使うときに FFmpeg の primary_ctx が "incompatible flags" で失敗する（gpufault.cpp と同じ理由）
bool primaryCtxActive(int d)
{
    CUdevice cu = 0;
    unsigned flags = 0;
    int active = 0;
    return cuInit(0) == CUDA_SUCCESS && cuDeviceGet(&cu, d) == CUDA_SUCCESS
        && cuDevicePrimaryCtxGetState(cu, &flags, &active) == CUDA_SUCCESS && active;
}

// VRAM の空きがいちばん多い GPU（NVML。他のプロセスの分も引いた空き）。候補は表示用 GPU と、もう動いている GPU。
//   空きが取れなければ表示用 GPU
int pickShotDevice(int displayDev, double& freeBytes)
{
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) { cudaGetLastError(); count = 0; }
    int best = -1;
    freeBytes = 0;
    for (int d = 0; d < count; ++d) {
        if (d != displayDev && !primaryCtxActive(d)) continue;
        unsigned long long f = 0, t = 0;
        if (!gpuMemoryInfo(d, f, t)) continue;
        if (best < 0 || double(f) > freeBytes) { best = d; freeBytes = double(f); }
    }
    if (best < 0) { best = displayDev; freeBytes = -1; }   // 空きが分からない: 表示用 GPU で試す
    return best;
}

// 1 回の保存で使う GPU の資源（保存のスレッドが最後に放す）
struct ShotJob {
    int dev = -1;
    cudaStream_t stream = nullptr;
    void*  raw = nullptr;  size_t rawPitch = 0;    // 全解像度の処理後をそのまま（RGBA8 / RGBA16）
    void*  out8 = nullptr; size_t out8Pitch = 0;   // 10bit 経路で 8bit 保存のときの RGBA8
    void*  turned = nullptr; size_t turnedPitch = 0;   // 向きを直した写し（回転・反転しているときだけ）
    cudaTextureObject_t rawTex = 0;                // raw を読む texture（8bit に丸めるカーネル用）
    cudaArray_t view = nullptr;                    // 見えている画面を描く所（RGBA16F。VR・立体）
    cudaSurfaceObject_t viewSurf = 0;

    // 呼ぶ側は dev を選んでおく。資源を放す（GPU の仕事の終わりを待ってから）
    void release()
    {
        if (stream) cudaStreamSynchronize(stream);
        if (rawTex) cudaDestroyTextureObject(rawTex);
        if (viewSurf) cudaDestroySurfaceObject(viewSurf);
        if (view) cudaFreeArray(view);
        if (turned) cudaFree(turned);
        if (out8) cudaFree(out8);
        if (raw)  cudaFree(raw);
        if (stream) cudaStreamDestroy(stream);
        cudaGetLastError();
        *this = ShotJob{};
    }
};

} // namespace

void VideoEngine::waitScreenshotSaved()
{
    while (screenshotSaving.load())
        QThread::msleep(1);
}

bool VideoEngine::shotAsView() const
{
    return vr_.on() && g_AppSettings.screenshot_vr_view && !view_.outPx.isEmpty();
}

bool VideoEngine::drawShotView(cudaArray_t& arr, cudaSurfaceObject_t& surf, void* dst, size_t pitch, const QSize& size)
{
    const cudaChannelFormatDesc half4 = cudaCreateChannelDesc(16, 16, 16, 16, cudaChannelFormatKindFloat);
    if (!CUDA_OK(cudaMallocArray(&arr, &half4, size_t(size.width()), size_t(size.height()), cudaArraySurfaceLoadStore))) return false;
    cudaResourceDesc rd = {};
    rd.resType = cudaResourceTypeArray;
    rd.res.array.array = arr;
    if (!CUDA_OK(cudaCreateSurfaceObject(&surf, &rd))) return false;

    dispgpu::ViewArgs a;
    viewSource(a);
    a.hdrPeaks = scenePeaks();
    a.out  = surf;
    a.outW = size.width();
    a.outH = size.height();
    if (vr_.sphere()) {
        viewSphere(a, size, view_.look);
    } else {
        const QRectF whole(QPointF(0, 0), QSizeF(displaySize()));
        QRectF src = view_.src.intersected(whole);
        if (src.isEmpty()) src = whole;
        a.sx = float(src.x()); a.sy = float(src.y()); a.sw = float(src.width()); a.sh = float(src.height());
    }
    return CUDA_IMG_Proc->display_view(a, rgba16_, hdr_, interop_stream)
        && CUDA_IMG_Proc->display_view_pack(surf, static_cast<uint8_t*>(dst), pitch, size.width(), size.height(), rgba16_, interop_stream);
}

bool VideoEngine::shotKeepsAlpha(const VideoFrame& Frame) const
{
    return screenshot_flag && encode_state == STATE_NOT_ENCODE && !shotAsView()
        && Frame.src_mode == SRC_CPU_PLANES && Frame.plane_layout.hasAlpha()
        && g_AppSettings.alpha_bg == ALPHA_BG_CHECKER
        && g_AppSettings.screenshot_format != "jpg" && g_AppSettings.screenshot_format != "bmp";
}

// 透明のまま保存する。表示用の入力は背景（黒）と重ねてあり、半透明の所の元の色が残っていないので、
//   入力に元の色のまま変換し直し、処理パスをかけ、A を戻して写す。呼んだ側（upload）がこの後でいつもの変換をやり直す
void VideoEngine::shotWithAlpha(const VideoFrame& Frame, const SplitSurf& surf)
{
    screenshot_flag = false;
    updateProcParams();
    bool ok = cpuFrameToSurface(Frame, surf, true);
    if (ok) {
        process();   // かけられなければ処理前を保存する（いつもの保存と同じ。知らせは process が出す）
        if (!procIsInput_)
            ok = CUDA_IMG_Proc->alpha_copy(frames_.in().surf, frames_.proc().surf, width_, height_, rgba16_, interop_stream);
    }
    if (!ok) qWarning() << "[screenshot] 透明のまま変換できないので、不透明で保存する";
    doScreenshot(Frame, ok);
}

void VideoEngine::doScreenshot(const VideoFrame& Frame, bool keepAlpha)
{
    bool idle = false;
    if (!screenshotSaving.compare_exchange_strong(idle, true)) {
        qDebug() << "前のキャプチャを保存中のため今回は見送り";
        return;
    }

    // 保存を開始できなかった経路でも必ず screenshot_finished を出す（理由は screenshotFailed で画面に出す）
    auto abortScreenshot = [this](const QString& why) {
        qWarning().noquote() << "スクリーンショット中止:" << why;
        emit screenshotFailed(QStringLiteral("error"), tr("画像保存エラー"), tr("画像を保存できませんでした。\n\n%1").arg(why));
        screenshotSaving.store(false);
        emit screenshot_finished();
    };
    if (!frames_.valid() || !screenshot_event) {
        abortScreenshot("画像の準備ができていません。");
        return;
    }
    const bool asView = shotAsView();
    if (!asView && !ensureSdr()) {   // HDR 素材: SDR の画像を作れないと、前のコマの画像を保存してしまう
        if (!sdrShortage_.isEmpty()) { abortScreenshot("VRAM が足りません。" + sdrShortage_); return; }
        abortScreenshot("HDR から SDR への変換に失敗しました。");
        return;
    }

    // 保存形式を先に決める。10bit 経路の PNG / TIFF は screenshot_depth が "16" なら 16bit、それ以外は 8bit
    QString ext;
    gpuimg::EncodeParams params = makeScreenshotParams(ext);
    const bool save16 = rgba16_ && (ext == "png" || ext == "tif") && g_AppSettings.screenshot_depth != "8";
    const bool to8 = rgba16_ && !save16;   // 10bit 経路で 8bit に丸めて保存
    const size_t srcBpp = rgba16_ ? 8 : 4;
    const int    turn = asView ? 0 : turn_;   // 見えている向きで保存する（asView は描くときに直す）
    const QSize  rawSize = asView ? view_.outPx : sourceSize();   // 写し先（asView は描く先）
    const QSize  outSize = asView ? rawSize : displaySizeFor(turn_);
    const int    rawW = rawSize.width(), rawH = rawSize.height();
    const size_t outBpp = to8 ? 4 : srcBpp;

    // 1. 保存する GPU（空きがいちばん多い GPU）と必要な量
    int displayDev = 0;
    if (!CUDA_OK(cudaGetDevice(&displayDev))) { abortScreenshot("表示用 GPU を取得できませんでした。"); return; }
    double freeB = 0;
    ShotJob job;
    job.dev = pickShotDevice(displayDev, freeB);
    if (asView && job.dev != displayDev) {   // 画面の絵は表示用 GPU で描く
        job.dev = displayDev;
        unsigned long long f = 0, t = 0;
        freeB = gpuMemoryInfo(displayDev, f, t) ? double(f) : -1;
    }
    const double need = double(rawW) * rawH * double(srcBpp + (asView ? 8 : 0) + (to8 ? 4 : 0) + (turn ? outBpp : 0))
                      + kEncoderBytes + kShotKeepBytes;
    if (freeB >= 0 && need > freeB) {
        const QString nums = QString("必要 %1 GB／空き %2 GB（GPU%3。いちばん空いている GPU）")
                                 .arg(need / kShownGB, 0, 'f', 1).arg(freeB / kShownGB, 0, 'f', 1).arg(job.dev);
        qWarning().noquote() << "スクリーンショット中止: VRAM が足りない（" + nums + "）";
        emit screenshotFailed(QStringLiteral("warning"), tr("VRAM 不足"),
                              tr("VRAM が不足しているため、画像を保存できません。\n\n%1").arg(nums));
        screenshotSaving.store(false);
        emit screenshot_finished();
        return;
    }

    // 2. その GPU に写し先とストリームを作る（作るときだけその GPU を選ぶ。終わったら表示用 GPU に戻す）
    bool ok = CUDA_OK(cudaSetDevice(job.dev))
           && CUDA_OK(cudaStreamCreateWithFlags(&job.stream, cudaStreamNonBlocking))
           && CUDA_OK(cudaMallocPitch(&job.raw, &job.rawPitch, size_t(rawW) * srcBpp, size_t(rawH)))
           && (!to8 || CUDA_OK(cudaMallocPitch(&job.out8, &job.out8Pitch, size_t(rawW) * 4, size_t(rawH))))
           && (!turn || CUDA_OK(cudaMallocPitch(&job.turned, &job.turnedPitch, size_t(outSize.width()) * outBpp, size_t(outSize.height()))));
    if (!ok) {
        job.release();
        CUDA_OK(cudaSetDevice(displayDev));
        abortScreenshot(QString("GPU%1 に保存用のメモリを確保できませんでした（%2）").arg(job.dev).arg(QString::fromUtf8(cudaGetErrorString(cudaGetLastError()))));
        return;
    }
    if (!CUDA_OK(cudaSetDevice(displayDev))) {
        job.release();
        abortScreenshot("表示用 GPU に戻れませんでした。");
        return;
    }

    if (asView) {
        ok = drawShotView(job.view, job.viewSurf, job.raw, job.rawPitch, rawSize);
    } else {
        //   全解像度の処理後（上の行が 0 行目）を面ごとにその位置へ写して 1 枚にする（split_image.h）。
        //   面（CUDA の array）からは要素の数で範囲を指定する
        const FrameStore::Plane& src = sdrPlane();
        const SplitGrid& g = frames_.grid();
        for (int i = 0; i < g.count() && ok; i++) {
            cudaMemcpy3DPeerParms pp = {};
            pp.srcArray  = src.array[i];
            pp.srcDevice = displayDev;
            pp.dstPtr    = make_cudaPitchedPtr(static_cast<uint8_t*>(job.raw) + size_t(g.originY(i)) * job.rawPitch
                                               + size_t(g.originX(i)) * srcBpp,
                                               job.rawPitch, size_t(g.planeW(i)) * srcBpp, size_t(g.planeH(i)));
            pp.dstDevice = job.dev;
            pp.extent    = make_cudaExtent(size_t(g.planeW(i)), size_t(g.planeH(i)), 1);
            ok = CUDA_OK(cudaMemcpy3DPeerAsync(&pp, interop_stream));
        }
    }
    ok = ok && CUDA_OK(cudaEventRecord(screenshot_event, interop_stream))
            && CUDA_OK(cudaStreamWaitEvent(job.stream, screenshot_event, 0));
    if (!asView) markSdrUsed();

    //   背景が市松模様のとき、入力の A にはアルファが入っている（色はもう黒と重ねてある）。保存は不透明にする
    if (ok && !asView && !keepAlpha && !to8 && procIsInput_ && alphaStored_) {
        ok = CUDA_OK(cudaSetDevice(job.dev))
          && CUDA_IMG_Proc->alpha_opaque(static_cast<uint8_t*>(job.raw), job.rawPitch, width_, height_, rgba16_, job.stream);
        if (!CUDA_OK(cudaSetDevice(displayDev))) ok = false;
    }

    // 3. 10bit 経路で 8bit 保存: 写し先を texture にして RGBA16 → RGBA8（screenshot_dither ならディザ）
    if (ok && to8) {
        ok = CUDA_OK(cudaSetDevice(job.dev));
        if (ok) {
            cudaResourceDesc rd = {};
            rd.resType = cudaResourceTypePitch2D;
            rd.res.pitch2D.devPtr = job.raw;
            rd.res.pitch2D.desc = cudaCreateChannelDesc<ushort4>();
            rd.res.pitch2D.width = size_t(rawW);
            rd.res.pitch2D.height = size_t(rawH);
            rd.res.pitch2D.pitchInBytes = job.rawPitch;
            cudaTextureDesc td = {};
            td.addressMode[0] = td.addressMode[1] = cudaAddressModeClamp;
            td.filterMode = cudaFilterModePoint;
            td.readMode = cudaReadModeElementType;
            ok = CUDA_OK(cudaCreateTextureObject(&job.rawTex, &rd, &td, nullptr))
              && CUDA_IMG_Proc->rgba16_to_rgba8_tex(SplitTex(job.rawTex), static_cast<uint8_t*>(job.out8), job.out8Pitch,
                                                    rawW, rawH, g_AppSettings.screenshot_dither != "off", keepAlpha, job.stream);
        }
        if (!CUDA_OK(cudaSetDevice(displayDev))) ok = false;
    }
    //   回転・反転しているとき: 向きを直した写しを作る（圧縮するのはこちら）
    if (ok && turn) {
        ok = CUDA_OK(cudaSetDevice(job.dev))
          && CUDA_IMG_Proc->turn_copy(static_cast<const uint8_t*>(to8 ? job.out8 : job.raw), to8 ? job.out8Pitch : job.rawPitch,
                                      static_cast<uint8_t*>(job.turned), job.turnedPitch, width_, height_, turn, int(outBpp), job.stream);
        if (!CUDA_OK(cudaSetDevice(displayDev))) ok = false;
    }
    if (!ok) {
        const QString why = QString::fromUtf8(cudaGetErrorString(cudaGetLastError()));
        CUDA_OK(cudaSetDevice(job.dev));
        job.release();
        CUDA_OK(cudaSetDevice(displayDev));
        abortScreenshot(QString("画像を GPU%1 へコピーできませんでした（%2）").arg(job.dev).arg(why));
        return;
    }
    qInfo().noquote() << QString("[screenshot] GPU %1 で保存する（必要 約 %2 GB、空き %3 GB）")
                             .arg(job.dev).arg(need / 1e9, 0, 'f', 1).arg(freeB / 1e9, 0, 'f', 1);

    QString saveDir = g_AppSettings.saveScreenshot_folder;
    if (saveDir.isEmpty() || !QDir(saveDir).exists())
        saveDir = QDir::homePath();
    const QString baseName = QFileInfo(g_AppSettings.decode_path).completeBaseName();
    // 同じ名前があれば上書きせず、後ろに _2、_3 … を付ける（名前の形は ImageSequence::isScreenshotName と合わせる）。
    //   保存は 1 枚ずつ（screenshotSaving）なので、確かめてから書くまでに別の保存と重ならない
    const QString shotName = "screenshot_" + baseName + "_No." + QString::number(Frame.FrameNo);
    QString savePath = QDir(saveDir).filePath(shotName + '.' + ext);
    for (int n = 2; QFileInfo::exists(savePath); ++n)
        savePath = QDir(saveDir).filePath(shotName + '_' + QString::number(n) + '.' + ext);

    params.stream(job.stream);   // 写し（と丸め）の終わりを GPU 側で待ってから圧縮（全解像度の画像は上の行から並ぶので反転しない）
    void*  const px    = turn ? job.turned : to8 ? job.out8 : job.raw;
    const size_t pitch = turn ? job.turnedPitch : to8 ? job.out8Pitch : job.rawPitch;
    const gpuimg::Image img = save16 ? gpuimg::Image::rgba16(px, outSize.width(), outSize.height(), pitch)
                                     : gpuimg::Image::rgba8 (px, outSize.width(), outSize.height(), pitch);

    // 4. 圧縮・書き出し（別スレッド。その GPU を選んで Encoder を作り、終わったら全部放す）
    QThreadPool::globalInstance()->start(QRunnable::create(
        [this, job, img, params, savePath]() mutable {
            cudaSetDevice(job.dev);
            QString err;
            try {
                gpuimg::Encoder enc(job.dev, kEncoderBand);
                gpuimg_stats st = enc.save(savePath.toUtf8().constData(), img, params);
                qDebug() << "screenshot saved:" << savePath << st.seconds << "s";
            } catch (const std::exception& e) {
                err = QString::fromUtf8(e.what());
                qWarning() << "screenshot:" << e.what();
            }
            job.release();
            if (!err.isEmpty())
                emit screenshotFailed(QStringLiteral("error"), tr("画像保存エラー"),
                                      tr("画像を保存できませんでした。\n\n%1\n%2").arg(QDir::toNativeSeparators(savePath), err));
            // emit を先に（store(false) の瞬間にデストラクタが進みうる）
            emit screenshot_finished();
            screenshotSaving.store(false);
        }));
}
