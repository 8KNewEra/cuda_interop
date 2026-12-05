#include "src/qmlui/videoengine.h"

#include <QStringList>
#include <QDebug>
#include <QDir>
#include <QFileInfo>
#include <QFile>
#include <QTextStream>
#include <QQuickWindow>
#include <QCoreApplication>
#include <QEvent>
#include "src/qmlui/vblankclock.h"
#include "src/qmlui/presenttimeline.h"
#include "src/qmlui/drawdonewaiter.h"
#include "src/qmlui/draworderfence.h"
#include "src/qmlui/guiactivity.h"
#include "src/qmlui/glreferenceproc.h"
#include "src/main/gpuworklog.h"
#include "src/main/renderdebug.h"
#include "src/main/apicheck.h"
#ifdef Q_OS_WIN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dwmapi.h>      // DwmGetCompositionTimingInfo（表示の計測。実際の vblank）
#endif
#include <QThread>
#include <QThreadPool>
#include <QRunnable>
#include <QOpenGLExtraFunctions>
#include <QVariantList>
#include <stdexcept>
#include <cmath>
#include <algorithm>
#include <utility>
#include <thread>
#include <gpuimg/gpuimg.hpp>
#include <QKeyEvent>
#include <QGuiApplication>
#include <QScreen>

VideoEngine* VideoEngine::s_instance = nullptr;

// ==============================================================
// 構築・初期化
// ==============================================================

VideoEngine::VideoEngine(QObject* parent)
    : QObject(parent)
{
    s_instance = this;
    CUDA_IMG_Proc = new CUDA_ImageProcess();
}

VideoEngine::~VideoEngine()
{
    waitScreenshotSaved();
    screenshotEncoder.reset();

    if (save_encoder) {
        delete save_encoder;
        save_encoder = nullptr;
    }
    // CUDA の仕事を終えてから放す（全解像度の画像・組のテクスチャを読み書きしている）
    if (interop_stream) cudaStreamSynchronize(interop_stream);

    const bool current = makeCurrent();
    perf_.destroy(current ? this : nullptr);   // GL のクエリと CUDA のイベント
    glRef_.reset();                            // GL 版の処理パス（GL の名前はコンテキストが current のときだけ消せる）

    // surface は unregister より先に破棄する
    dispSurfRetire_.destroy();

    // 組（表・処理済み・裏・空き。描画はもう止まっている。QML を先に破棄している）
    std::vector<Slot> all;
    all.push_back(front_);
    all.push_back(back_);
    all.push_back(releasedFront_);
    for (const ReadyFrame& r : ready_) all.push_back(r.slot);
    for (const SpareSlot& sp : spare_) all.push_back(sp.slot);
    for (Slot& o : all) {
        if (o.res)      { cudaGraphicsUnregisterResource(o.res); o.res = nullptr; }
    }
    releaseFrameStore();
    if (d_hist_) { cudaFree(d_hist_); d_hist_ = nullptr; }
    for (HistRead& h : histReads_) {
        if (h.done) { cudaEventDestroy(h.done); h.done = nullptr; }
        if (h.host) { cudaFreeHost(h.host); h.host = nullptr; }
    }

    if (interop_stream) { cudaStreamDestroy(interop_stream); interop_stream = nullptr; }
    detachDrawOrder();
    if (pickEvent_) { cudaEventDestroy(pickEvent_); pickEvent_ = nullptr; }
    if (h_pick_)    { cudaFreeHost(h_pick_);        h_pick_ = nullptr; }
    if (encode_gl_event)  { cudaEventDestroy(encode_gl_event);  encode_gl_event = nullptr; }
    if (screenshot_event) { cudaEventDestroy(screenshot_event); screenshot_event = nullptr; }
    for (HostStamp& h : hostStamps_) {
        for (cudaEvent_t& e : h.histEv) if (e) { cudaEventDestroy(e); e = nullptr; }
        for (cudaEvent_t& e : h.procEv) if (e) { cudaEventDestroy(e); e = nullptr; }
    }
    for (int i = 0; i < kMaxFramesInFlight; i++) {
        if (frameDone[i]) { cudaEventDestroy(frameDone[i]); frameDone[i] = nullptr; }
        frameDoneValid[i] = false;
    }
    if (screenshotStream) { cudaStreamSynchronize(screenshotStream); cudaStreamDestroy(screenshotStream); screenshotStream = nullptr; }

    if (d_cudaScreenshot) { cudaFree(d_cudaScreenshot); d_cudaScreenshot = nullptr; }

    if (drawDoneWaiter_) drawDoneWaiter_->stop();   // 待っているフェンスを消してから（共有のコンテキストが先に消えないように）
    if (current) {
        {
            QMutexLocker lock(&fenceMutex_);
            if (drawWaitFence_)    { glDeleteSync(drawWaitFence_);    drawWaitFence_ = nullptr; }
            if (frameFence_)       { glDeleteSync(frameFence_);       frameFence_ = nullptr; }
            if (displayDoneFence_) { glDeleteSync(displayDoneFence_); displayDoneFence_ = nullptr; }
            if (backFreeFence_)    { glDeleteSync(backFreeFence_);    backFreeFence_ = nullptr; }
        }
        for (const ReadyFrame& r : ready_) if (r.fence) glDeleteSync(r.fence);
        for (const SpareSlot& sp : spare_) if (sp.freeFence) glDeleteSync(sp.freeFence);
        ready_.clear();
        spare_.clear();
        deleteDeadFences();
        for (const Slot& o : all) if (o.tex) glDeleteTextures(1, &o.tex);
        for (const RetiredGl& r : retiredGl_) if (r.tex) glDeleteTextures(1, &r.tex);
        retiredGl_.clear();
        doneCurrent();
    }

    delete CUDA_IMG_Proc;
    CUDA_IMG_Proc = nullptr;

    if (s_instance == this) s_instance = nullptr;
}

bool VideoEngine::makeCurrent()
{
    if (!ctx_ || !surface_) return false;
    if (QOpenGLContext::currentContext() == ctx_) return true;
    return ctx_->makeCurrent(surface_);
}

void VideoEngine::doneCurrent()
{
    if (ctx_ && QOpenGLContext::currentContext() == ctx_)
        ctx_->doneCurrent();
}

bool VideoEngine::initialize()
{
    if (initialize_completed_flag) return true;

    // Qt Quick と同じフォーマットで作り、グローバル共有コンテキストと共有する（組のテクスチャをシーングラフから直接貼るため）
    ctx_ = new QOpenGLContext(this);
    ctx_->setFormat(QSurfaceFormat::defaultFormat());
    ctx_->setShareContext(QOpenGLContext::globalShareContext());
    if (!ctx_->create()) {
        qWarning() << "[VideoEngine] QOpenGLContext::create failed";
        return false;
    }
    if (!QOpenGLContext::globalShareContext() ||
        !QOpenGLContext::areSharing(ctx_, QOpenGLContext::globalShareContext())) {
        qWarning() << "[VideoEngine] グローバル共有コンテキストと共有できていません"
                      "（AA_ShareOpenGLContexts を QApplication より前に設定すること）";
    }

    surface_ = new QOffscreenSurface(nullptr, this);
    surface_->setFormat(ctx_->format());
    surface_->create();

    if (!makeCurrent()) {
        qWarning() << "[VideoEngine] makeCurrent failed";
        return false;
    }
    if (!initializeOpenGLFunctions()) {
        qWarning() << "[VideoEngine] OpenGL 4.5 の関数を取得できません。format ="
                   << ctx_->format();
        return false;
    }
    RENDER_LOG << "[VideoEngine] GL context:" << ctx_->format();

    // GPU 情報（ini と突き合わせ）と OpenGL を描いている CUDA デバイスの特定
    queryCudaGPUs();
    getCudaDeviceIDFromOpenGL();

    // 最初は blocking。consumed 付きのコマが来たら non-blocking へ（setInteropNonBlocking）
    if (!CUDA_OK(cudaStreamCreateWithPriority(&interop_stream, cudaStreamDefault, displayStreamPriority()))
        || !CUDA_OK(cudaEventCreateWithFlags(&encode_gl_event, cudaEventDisableTiming))
        || !CUDA_OK(cudaEventCreateWithFlags(&screenshot_event, cudaEventDisableTiming))
        || !CUDA_OK(cudaMalloc(&d_hist_, std::max(sizeof(HistData), sizeof(HistData10))))) {
        qWarning() << "[VideoEngine] CUDA のストリーム・イベント・ヒストグラムの集計先を作れません";
        return false;
    }

    dispSurfRetire_.init(CudaObjRetireRing::SURFACE);

    // 処理パスを CUDA / GL のどちらでかけるか（docs/IMG_PROCESS_CORE.md 5.5）。GL 版は比べるときだけ作る
    {
        const QString v = qEnvironmentVariable("CUDA_VIEWER_FRAMES").trimmed().toLower();
        if      (v == "gl")     framesOn_ = FramesOn::Gl;
        else if (v == "d3duav") framesOn_ = FramesOn::D3d11Uav;
        else if (v == "cuda")   framesOn_ = FramesOn::Cuda;
        else {
            if (!v.isEmpty() && v != "d3d") qWarning() << "[VideoEngine] CUDA_VIEWER_FRAMES の値が分からない（d3d / gl / d3duav / cuda）:" << v;
            framesOn_ = FramesOn::D3d11;
        }
    }
    procBackend_ = procBackendFromEnv();
    if (procBackend_ != ProcBackend::Cuda) {
        glRef_ = std::make_unique<GlReferenceProc>();
        if (!glRef_->init()) {
            qWarning() << "[VideoEngine] GL 版の処理パスを使えないので CUDA 版だけで処理する";
            glRef_.reset();
            procBackend_ = ProcBackend::Cuda;
        }
    }
    updateDisplayCap();

    for (int i = 0; i < kMaxFramesInFlight; i++) {
        if (!CUDA_OK(cudaEventCreateWithFlags(&frameDone[i], cudaEventDisableTiming))) {
            qWarning() << "[VideoEngine] CUDA のイベントを作れません";
            return false;
        }
        frameDoneValid[i] = false;
    }
    if (!CUDA_OK(cudaStreamCreate(&screenshotStream))) screenshotStream = nullptr;   // 作れなければ画像保存だけ使えない

    doneCurrent();

    // 出してよい時刻を待つコマの保険（vblank の拍が来ないとき、時刻の少し後に sync へ拾わせる）
    releaseTimer_ = new QTimer(this);
    releaseTimer_->setSingleShot(true);
    releaseTimer_->setTimerType(Qt::PreciseTimer);
    connect(releaseTimer_, &QTimer::timeout, this, [this] { GuiActivity::Scope gui("releaseTimer"); if (frameDue()) kickPresent(); });
    // この vblank の描画が GPU で終わるのを見直す（notePresentIssued）
    drawDoneTimer_ = new QTimer(this);
    drawDoneTimer_->setSingleShot(true);
    drawDoneTimer_->setTimerType(Qt::PreciseTimer);
    drawDoneTimer_->setInterval(1);
    connect(drawDoneTimer_, &QTimer::timeout, this, [this] { pollDrawDone(); });
    // 描画の終わりを待つ専用のスレッド（作れなければ上のタイマーで見る）
    drawDoneWaiter_ = new DrawDoneWaiter(this);
    if (drawDoneWaiter_->start(ctx_))
        connect(drawDoneWaiter_, &DrawDoneWaiter::done, this, &VideoEngine::onDrawDone, Qt::QueuedConnection);
    fpsTimer.start();
    initialize_completed_flag = true;
    emit initialized();
    return true;
}

void VideoEngine::queryCudaGPUs()
{
    std::vector<GPUInfo> savedGPUInfo = g_GPUInfo;
    std::vector<GPUInfo> currentGPUInfo;

    int count = 0;
    if (!CUDA_OK(cudaGetDeviceCount(&count))) count = 0;
    for (int i = 0; i < count; i++) {
        cudaDeviceProp prop;
        if (!CUDA_OK(cudaGetDeviceProperties(&prop, i))) continue;

        GPUInfo info;
        info.deviceID = i;
        info.deviceName = QString::fromUtf8(prop.name);
        info.CC_major = prop.major;
        info.CC_minor = prop.minor;
        info.Max_Memory_Usage = (int)(prop.totalGlobalMem / (1024 * 1024));
        CUDA_OK(cudaDeviceGetAttribute(&info.pciDomain, cudaDevAttrPciDomainId, i));
        CUDA_OK(cudaDeviceGetAttribute(&info.pciBus, cudaDevAttrPciBusId, i));
        CUDA_OK(cudaDeviceGetAttribute(&info.pciDevice, cudaDevAttrPciDeviceId, i));
        info.tile_weight = 10;
        info.openglEnable = false;
        currentGPUInfo.push_back(info);
    }

    auto same = [](const GPUInfo& a, const GPUInfo& b) {
        return a.pciDomain == b.pciDomain && a.pciBus == b.pciBus && a.pciDevice == b.pciDevice &&
               a.deviceName == b.deviceName && a.CC_major == b.CC_major && a.CC_minor == b.CC_minor &&
               a.Max_Memory_Usage == b.Max_Memory_Usage;
    };

    bool allMatch = (savedGPUInfo.size() == currentGPUInfo.size());
    if (allMatch) {
        for (const auto& cur : currentGPUInfo) {
            bool found = false;
            for (const auto& saved : savedGPUInfo) {
                if (same(saved, cur)) { found = true; break; }
            }
            if (!found) { allMatch = false; break; }
        }
    }

    g_GPUInfo.clear();
    for (auto& cur : currentGPUInfo) {
        if (allMatch) {
            for (const auto& saved : savedGPUInfo) {
                if (same(saved, cur)) {
                    cur.tile_weight = saved.tile_weight;
                    cur.decode_weight = saved.decode_weight;   // マルチ GPU デコードの重み
                    cur.openglEnable = saved.openglEnable;
                    break;
                }
            }
        } else {
            cur.tile_weight = 10;
            cur.decode_weight = -1;   // 構成が変わったらデコードは表示用 GPU だけに戻す
            cur.openglEnable = false;
        }
        g_GPUInfo.push_back(cur);
    }
    qDebug() << (allMatch ? "[GPU MATCH] All GPUs matched -> restored tile_weight"
                          : "[GPU MISMATCH] Partial match -> reset ALL tile_weight=10");
}

void VideoEngine::getCudaDeviceIDFromOpenGL()
{
    unsigned int count = 0;
    int devices[8] = {};
    cudaError_t err = cudaGLGetDevices(&count, devices, 8, cudaGLDeviceListCurrentFrame);
    if (err != cudaSuccess) {
        qWarning() << "cudaGLGetDevices failed:" << cudaGetErrorString(err);
        return;
    }
    if (count == 0 || devices[0] < 0) {
        qWarning() << "No CUDA device associated with OpenGL context.";
        return;
    }

    const int oglDev = devices[0];
    cudaDeviceProp prop;
    if (!CUDA_OK(cudaGetDeviceProperties(&prop, oglDev))) return;
    GPUInfo ogl;
    ogl.deviceName = QString::fromUtf8(prop.name);
    ogl.CC_major = prop.major;
    ogl.CC_minor = prop.minor;
    ogl.Max_Memory_Usage = (int)(prop.totalGlobalMem / (1024 * 1024));
    CUDA_OK(cudaDeviceGetAttribute(&ogl.pciDomain, cudaDevAttrPciDomainId, oglDev));
    CUDA_OK(cudaDeviceGetAttribute(&ogl.pciBus, cudaDevAttrPciBusId, oglDev));
    CUDA_OK(cudaDeviceGetAttribute(&ogl.pciDevice, cudaDevAttrPciDeviceId, oglDev));

    auto same = [](const GPUInfo& a, const GPUInfo& b) {
        return a.pciDomain == b.pciDomain && a.pciBus == b.pciBus && a.pciDevice == b.pciDevice &&
               a.deviceName == b.deviceName && a.CC_major == b.CC_major && a.CC_minor == b.CC_minor &&
               a.Max_Memory_Usage == b.Max_Memory_Usage;
    };

    // 前回 ini で openglEnable=true だった GPU と比べ、変わっていれば重みを初期化
    bool hasSaved = false, oglChanged = false;
    for (const auto& gpu : g_GPUInfo) {
        if (gpu.openglEnable) { hasSaved = true; oglChanged = !same(gpu, ogl); break; }
    }

    for (auto& gpu : g_GPUInfo) gpu.openglEnable = false;

    bool found = false;
    for (auto& gpu : g_GPUInfo) {
        if (same(gpu, ogl)) {
            found = true;
            gpu.openglEnable = true;
            g_openglDeviceID = gpu.deviceID;
            if (hasSaved && oglChanged) {
                qDebug() << "[INFO] OpenGL GPU changed -> Reset ALL tile_weight = 10";
                for (auto& g : g_GPUInfo) g.tile_weight = 10;
            }
            CUDA_OK(cudaSetDevice(g_openglDeviceID));
            qDebug() << "Matched OpenGL GPU: deviceID =" << gpu.deviceID << gpu.deviceName;
            break;
        }
    }
    if (!found) {
        qWarning() << "[ERROR] OpenGL GPU match not found in g_GPUInfo:" << ogl.deviceName;
    }
}

// ==============================================================
// コマの入力（upload: 届いたコマを入力の面へ展開・変換する）
// ==============================================================

// 表示の CUDA ストリームの優先度（最高）。表示用 GPU はデコーダの作業で埋まっているので、空いた SM から先に表示の作業を入れる
int VideoEngine::displayStreamPriority()
{
    if (displayPrioInit_) return displayPrio_;
    displayPrioInit_ = true;
    int least = 0, greatest = 0;
    const bool off = qEnvironmentVariable("CUDA_VIEWER_DISPLAY_PRIO").trimmed() == "0";
    if (!off && cudaDeviceGetStreamPriorityRange(&least, &greatest) == cudaSuccess) displayPrio_ = greatest;
    else displayPrio_ = 0;
    RENDER_LOG << QString("[VideoEngine] 表示のストリームの優先度: %1（範囲 %2..%3%4）")
                          .arg(displayPrio_).arg(least).arg(greatest).arg(off ? "、CUDA_VIEWER_DISPLAY_PRIO=0 で既定" : "");
    return displayPrio_;
}

// 変換のストリームを blocking / non-blocking に切り替える。non-blocking なら先のコマのデコードを待たない
//   （その代わりデコーダは consumed を待つ。RENDER_CORE.md 7.1）
void VideoEngine::setInteropNonBlocking(bool nb)
{
    if (nb == interopNonBlocking_ && interop_stream) return;
    if (interop_stream) { cudaStreamSynchronize(interop_stream); cudaStreamDestroy(interop_stream); interop_stream = nullptr; }
    if (!CUDA_OK(cudaStreamCreateWithPriority(&interop_stream, nb ? cudaStreamNonBlocking : cudaStreamDefault, displayStreamPriority()))) {
        // 作れなければ既定のストリームで続ける（既定ストリームと同期するので blocking と同じく安全）
        interop_stream = nullptr;
        nb = false;
    }
    interopNonBlocking_ = nb;
    RENDER_LOG << QString("[VideoEngine] 変換のストリーム: %1")
                          .arg(nb ? "non-blocking（デコード完了をイベントで待ち、枠の使い回しはデコーダが待つ）"
                                  : "blocking（CUDA の既定ストリームと同期する。保険）");
}

void VideoEngine::upload(const VideoFrame& Frame)
{
    GuiActivity::Scope gui("upload");
    if (!initialize_completed_flag) return;
    if (!makeCurrent()) return;

    // 変換のストリーム: デコーダが枠の使い回しを待つコマ（consumed 付き）なら non-blocking、そうでなければ blocking
    setInteropNonBlocking(Frame.consumed != nullptr);

    // 解像度・処理経路（10bit 以上の素材は RGBA16、それ以外は RGBA8）の変更に対応する
    const int want_w = VideoInfo.width  * VideoInfo.width_scale;
    const int want_h = VideoInfo.height * VideoInfo.height_scale;
    const bool want16 = wantsRgba16(Frame);
    if (want_w != width_ || want_h != height_ || want16 != rgba16_ || forceInputReinit_) {
        forceInputReinit_ = false;   // ファイルの後始末の後は同じ大きさでも作り直す（どのファイルも同じ手順で始める）
        if (want16 != rgba16_)
            RENDER_LOG << "[VideoEngine] 処理経路:" << (want16 ? "10bit（RGBA16）" : "8bit（RGBA8）");
        rgba16_ = want16;
        width_  = want_w;
        height_ = want_h;
        initFrameStore(want_w, want_h);
        initCudaScreenshot(want_w, want_h);
        frame_valid_ = false;
        ringDecided_ = false;
        // 作り直した画像にこのコマをそのまま書いて描く（捨てると一時停止中に画面が空になる）
    }
    if (!frames_.valid()) return;   // 確保できなかった（理由は FrameStore が出す）

    // 組の数はファイルを開いて最初のコマで決める（デコーダの枠などを確保した後の空きメモリで。videoengine_ring.cpp）
    if (!ringDecided_) {
        rebuildRing();
    }

    FrameNo = Frame.FrameNo;

    if (Frame.src_mode == SRC_NV12_TILE) {
        if (Frame.tile_count <= 0 || !Frame.d_y[0]) {
            qWarning() << "入力データがNULLです(NV12 tile)";
            return;
        }
    } else if (Frame.src_mode == SRC_YUV_PLANE) {
        if (Frame.plane_format == YUVFMT_NONE || !Frame.d_plane[0]) {
            qWarning() << "入力データがNULLです(YUV plane) fmt=" << Frame.plane_format;
            return;
        }
    } else {
        qWarning() << "[VideoEngine] src_mode が未設定です:" << Frame.src_mode;
        return;
    }

    // 性能 HUD: ここから upload の終わりまでを 1 フレームとして測る（OFF なら何もしない）
    perf_.frameBegin(this);
    pendingUploadNs_ = mono_now_ns();   // 表示の計測: upload → 画面に出るまで
    const qint64 pendingStartNs = pendingUploadNs_;

    // in-flight クランプ（K フレーム前の GPU 処理が終わるまで投入しない）
    const int fdIdx = frameDoneNo;
    if (frameDoneValid[fdIdx]) {
        const qint64 tw = mono_now_ns();
        CUDA_OK(cudaEventSynchronize(frameDone[fdIdx]));
        upWaitMs_ = (mono_now_ns() - tw) / 1e6;   // 計測（CSV の up_wait_ms）: 2 つ前のコマの GPU 処理を待った時間
    } else {
        upWaitMs_ = 0;
    }

    upMapMs_ = 0;   // 計測（CSV の up_map_ms）: 入力は CUDA の array なので map は無い
    lastUploadNs_ = pendingStartNs;
    {
        const cudaSurfaceObject_t surf = frames_.in().surf;   // 全解像度の入力（作ったまま持っている）

        // NVDEC の出力コピー完了を GPU 側で待つ。待てなければ CPU で揃うのを待つ（揃う前のタイルを読まない）
        if (Frame.decode_ready && !CUDA_OK(cudaStreamWaitEvent(interop_stream, Frame.decode_ready, 0)))
            CUDA_OK(cudaEventSynchronize(Frame.decode_ready));
        // 最後に積んだ描画が GPU で終わるのを待ってから、このコマの解凍・変換・処理を積む（DrawOrderFence。RENDER_CORE.md 1.3）
        if (drawOrderSem_) {
            cudaExternalSemaphoreWaitParams wp = {};
            wp.params.fence.value = drawOrder_->lastSignaled();
            if (!CUDA_OK(cudaWaitExternalSemaphoresAsync(&drawOrderSem_, &wp, 1, interop_stream))) {
                qWarning() << "[VideoEngine] 描画の順番を GPU で待てないので、CPU で待つ経路に切り替える";
                detachDrawOrder();
            }
        }
        // 計測（CSV の data_ready_ms / conv_done_ms）: コマのデータが揃った時刻を CPU のコールバックで記録する
        HostStamp* hs = &hostStamps_[(++uploadSeq_) % kHostStamps];
        hs->seq.store(uploadSeq_); hs->readyNs.store(-1); hs->expandNs.store(-1); hs->convNs.store(-1);
        hs->procCpuNs = -1;
        hs->procTimed = false;
        hs->histTimed = false;
        curUploadSeq_ = uploadSeq_;
        CUDA_OK(cudaLaunchHostFunc(interop_stream, [](void* p) { static_cast<HostStamp*>(p)->readyNs.store(mono_now_ns()); }, hs));
        // 圧縮転送で詰めたまま届いた別 GPU のタイルを、出すコマだけここで解凍する（DECODE_CORE.md 8.5.3）
        if (Frame.pending_expand) {
            if (!Frame.pending_expand->run(interop_stream))
                qWarning() << "[VideoEngine] 詰めたタイルの解凍に失敗 FrameNo =" << Frame.FrameNo;
            CUDA_OK(cudaLaunchHostFunc(interop_stream, [](void* p) { static_cast<HostStamp*>(p)->expandNs.store(mono_now_ns()); }, hs));
        }

        perf_.convertBegin(interop_stream);   // 変換カーネルの時間（デコード完了待ちの後から測る）
        const bool converted = Frame.src_mode == SRC_NV12_TILE ? (rgba16_ ? p010ToSurface(Frame, surf) : mergeToSurface(Frame, surf))
                                                               : yuvToSurface(Frame, surf);
        static int convFails = 0;   // 理由は launch_check が出す。ここは何コマ目かだけ（最初の 5 回）
        if (!converted && ++convFails <= 5) qWarning() << "[VideoEngine] 変換に失敗 FrameNo =" << Frame.FrameNo;
        perf_.convertEnd(interop_stream);
        // デコーダへ「このコマのタイルを読み終えた」（リングの枠を使い回してよい）。
        //   印を付けられなければ読み終えるまで待つ（印が古いままだと、デコーダが読み終える前の枠を使い回す）
        if (Frame.consumed && !CUDA_OK(cudaEventRecord(Frame.consumed, interop_stream)))
            CUDA_OK(cudaStreamSynchronize(interop_stream));
        CUDA_OK(cudaLaunchHostFunc(interop_stream, [](void* p) { static_cast<HostStamp*>(p)->convNs.store(mono_now_ns()); }, hs));
        // 処理の時間を測る起点（終わりは FBO_Rendering の procEv[1]）
        for (cudaEvent_t& e : hs->procEv)
            if (!e && !CUDA_OK(cudaEventCreate(&e))) e = nullptr;
        if (hs->procEv[0] && hs->procEv[1]) CUDA_OK(cudaEventRecord(hs->procEv[0], interop_stream));
    }

    frameDoneValid[fdIdx] = CUDA_OK(cudaEventRecord(frameDone[fdIdx], interop_stream));   // 付けられなければ次は待たない
    frameDoneNo = (fdIdx + 1) % kMaxFramesInFlight;

    {
        const qint64 tf = mono_now_ns();
        FBO_Rendering(Frame);
        // FBO_Rendering の中で処理済みのコマに移した後なので、そこへ書き足す（計測。CSV の up_fbo_ms / up_total_ms）
        if (!ready_.empty() && ready_.back().slot.shown.uploadNs == pendingStartNs) {
            ShownFrame& sh = ready_.back().slot.shown;
            sh.upFboMs   = (mono_now_ns() - tf) / 1e6;
            sh.upTotalMs = (mono_now_ns() - pendingStartNs) / 1e6;
        }
    }
    perf_.frameEnd();
    // upload にかかった CPU の時間（表示のペースが「今から間に合う vblank」を見積もる）
    {
        const double ms = (mono_now_ns() - pendingStartNs) / 1e6;
        if (ms > 0 && ms < 100) uploadCpuEmaMs_ += (ms - uploadCpuEmaMs_) * 0.1;
    }

    fpsCount++;
    if (fpsTimer.elapsed() >= 1000) {
        fps = fpsCount * 1000.0 / fpsTimer.elapsed();
        fpsCount = 0;
        fpsTimer.restart();
    }
}

// 全解像度の入力・処理後（FrameStore）を今の大きさ・形式で作る。前のものを読み書きしている仕事を終えてから放す
void VideoEngine::initFrameStore(int width, int height)
{
    if (interop_stream) CUDA_OK(cudaStreamSynchronize(interop_stream));
    releaseFrameStore();
    procIsInput_ = true;
    bool ok = false;
    const char* where = "";
    switch (framesOn_) {
    case FramesOn::Gl:
        ok = makeFramesOnGl(width, height);
        where = "GL のテクスチャ: CUDA_VIEWER_FRAMES=gl";
        break;
    case FramesOn::D3d11:
    case FramesOn::D3d11Uav: {
        const bool uav = framesOn_ == FramesOn::D3d11Uav;
        int dev = 0;
        QString err;
        ok = CUDA_OK(cudaGetDevice(&dev)) && d3dPlanes_.create(dev, width, height, rgba16_, uav, &err)
             && frames_.adopt(d3dPlanes_.array(0), d3dPlanes_.array(1), width, height, rgba16_);
        if (!ok) {
            qWarning().noquote() << "[VideoEngine] 全解像度の画像を D3D11 のテクスチャに置けない:" << err;
            releaseFrameStore();
        }
        where = uav ? "D3D11 のテクスチャ（UNORDERED_ACCESS）: CUDA_VIEWER_FRAMES=d3duav"
                    : "D3D11 のテクスチャ（RENDER_TARGET）";
        break;
    }
    case FramesOn::Cuda:
        ok = frames_.ensure(width, height, rgba16_);
        where = "cudaMallocArray: CUDA_VIEWER_FRAMES=cuda";
        break;
    }
    if (ok)   // 置き場で速さが変わるので常に出す
        qInfo().noquote() << QString("[VideoEngine] 全解像度の画像: %1x%2 %3 × 2 = %4 GB（%5）")
                              .arg(width).arg(height).arg(rgba16_ ? "RGBA16" : "RGBA8").arg(frames_.bytes() / 1e9, 0, 'f', 2)
                              .arg(QString::fromUtf8(where));
}

// GL のテクスチャを 2 枚作り（旧版の入力テクスチャと同じ作り方）、CUDA に登録して map したままにする（framesOn_ の理由は videoengine.h）。
//   GL からは触らないので map したままでよい（放すとき releaseFrameStore が unmap する）。engine の文脈が current で
bool VideoEngine::makeFramesOnGl(int width, int height)
{
    while (glGetError() != GL_NO_ERROR) {}
    cudaArray_t arr[2] = {};
    for (int i = 0; i < 2; ++i) {
        glGenTextures(1, &framesGlTex_[i]);
        glBindTexture(GL_TEXTURE_2D, framesGlTex_[i]);
        glTexImage2D(GL_TEXTURE_2D, 0, rgba16_ ? GL_RGBA16 : GL_RGBA8, width, height, 0, GL_RGBA,
                     rgba16_ ? GL_UNSIGNED_SHORT : GL_UNSIGNED_BYTE, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glBindTexture(GL_TEXTURE_2D, 0);
        if (glGetError() == GL_OUT_OF_MEMORY) {
            qWarning() << "[VideoEngine] 全解像度の画像（GL のテクスチャ）を作れない（表示用 GPU のメモリ不足）";
            releaseFrameStore();
            return false;
        }
        if (!CUDA_OK(cudaGraphicsGLRegisterImage(&framesGlRes_[i], framesGlTex_[i], GL_TEXTURE_2D,
                                                 cudaGraphicsRegisterFlagsSurfaceLoadStore))
            || !(framesGlMapped_[i] = CUDA_OK(cudaGraphicsMapResources(1, &framesGlRes_[i], interop_stream)))
            || !CUDA_OK(cudaGraphicsSubResourceGetMappedArray(&arr[i], framesGlRes_[i], 0, 0))) {
            releaseFrameStore();
            return false;
        }
    }
    if (!frames_.adopt(arr[0], arr[1], width, height, rgba16_)) {
        releaseFrameStore();
        return false;
    }
    return true;
}

// 全解像度の画像を放す。呼ぶ側は、読み書きしているストリームの仕事を終えておく（GL のテクスチャは文脈が current のときだけ消せる）
void VideoEngine::releaseFrameStore()
{
    frames_.release();
    d3dPlanes_.release();
    for (int i = 0; i < 2; ++i) {
        if (framesGlMapped_[i]) { CUDA_OK(cudaGraphicsUnmapResources(1, &framesGlRes_[i], interop_stream)); framesGlMapped_[i] = false; }
        if (framesGlRes_[i])    { CUDA_OK(cudaGraphicsUnregisterResource(framesGlRes_[i])); framesGlRes_[i] = nullptr; }
        if (framesGlTex_[i] && QOpenGLContext::currentContext()) glDeleteTextures(1, &framesGlTex_[i]);
        framesGlTex_[i] = 0;
    }
}

// NVDEC のタイルを行ごとのカーネル（decode_rows.cuh）に渡す形にする。行ごとに使えるか・詰めたタイルがあるかも返す
static P010Tiles decodeRowsTiles(const VideoFrame& Frame, int cols, bool& aligned, bool& packed)
{
    P010Tiles t = {};
    t.count = Frame.tile_count;
    t.cols  = std::max(1, cols);   // 横のタイル数（2×1 / 2×2 / 4×2）
    t.srcW  = Frame.tile_w;
    t.srcH  = Frame.tile_h;
    t.delta = Frame.packed_delta;
    aligned = true;
    packed  = false;
    auto a16 = [](const void* p, size_t pitch) { return (reinterpret_cast<uintptr_t>(p) & 15) == 0 && pitch % 16 == 0; };
    for (int i = 0; i < t.count && i < VideoFrame::MAX_TILES; i++) {
        t.y  [i] = Frame.d_y[i];
        t.uv [i] = Frame.d_uv[i];
        t.yp [i] = Frame.y_pitch[i];
        t.uvp[i] = Frame.uv_pitch[i];
        t.packed[i] = Frame.tile_packed[i];
        packed  = packed  || Frame.tile_packed[i];
        aligned = aligned && a16(t.y[i], t.yp[i]) && a16(t.uv[i], t.uvp[i]);
    }
    return t;
}

// 8bit 経路: NVDEC の NV12 タイル → RGBA8（10bit は p010ToSurface）
bool VideoEngine::mergeToSurface(const VideoFrame& Frame, cudaSurfaceObject_t surf)
{
    const int outW = width_;
    const int outH = height_;
    const int srcW = Frame.tile_w;
    const int srcH = Frame.tile_h;

    if (Frame.tile_count == 1 || Frame.tile_count == 2 || Frame.tile_count == 4 || Frame.tile_count == 8) {
        bool aligned = false, packed = false;
        const P010Tiles t = decodeRowsTiles(Frame, VideoInfo.width_scale, aligned, packed);
        if (aligned)
            return CUDA_IMG_Proc->decode_rows_nv12_to_rgba8(surf, t, outW, outH, interop_stream);
        if (packed) {
            qWarning() << "[VideoEngine] 詰めたタイルの先頭・pitch が 16 の倍数ではありません";
            return false;
        }
    }

    uint8_t* y [VideoFrame::MAX_TILES];
    uint8_t* uv[VideoFrame::MAX_TILES];
    size_t   yp[VideoFrame::MAX_TILES];
    size_t   up[VideoFrame::MAX_TILES];
    for (int i = 0; i < VideoFrame::MAX_TILES; i++) {
        y [i] = Frame.d_y[i];
        uv[i] = Frame.d_uv[i];
        yp[i] = Frame.y_pitch[i];
        up[i] = Frame.uv_pitch[i];
    }

    switch (Frame.tile_count) {
    case 1:
        return CUDA_IMG_Proc->NV12_to_RGBA_8bit_surf(surf, y[0], yp[0], uv[0], up[0], outW, outH, interop_stream);
    case 2:
        return CUDA_IMG_Proc->nv12x2_to_rgba_merge_surf(
            surf,
            y[0], yp[0], uv[0], up[0],
            y[1], yp[1], uv[1], up[1],
            outW, outH, srcW, srcH, interop_stream);
    case 4:
        return CUDA_IMG_Proc->nv12x4_to_rgba_merge_surf(
            surf,
            y[0], yp[0], uv[0], up[0],
            y[1], yp[1], uv[1], up[1],
            y[2], yp[2], uv[2], up[2],
            y[3], yp[3], uv[3], up[3],
            outW, outH, srcW, srcH, interop_stream);
    case 8:
        return CUDA_IMG_Proc->nv12x8_to_rgba_merge_surf(
            surf,
            y[0], yp[0], uv[0], up[0],
            y[1], yp[1], uv[1], up[1],
            y[2], yp[2], uv[2], up[2],
            y[3], yp[3], uv[3], up[3],
            y[4], yp[4], uv[4], up[4],
            y[5], yp[5], uv[5], up[5],
            y[6], yp[6], uv[6], up[6],
            y[7], yp[7], uv[7], up[7],
            outW, outH, srcW, srcH, interop_stream);
    default:
        qWarning() << "[VideoEngine] unsupported tile count:" << Frame.tile_count;
        return false;
    }
}

// この素材を 10bit 経路（RGBA16）で処理するか（NVDEC: bitdepth が 9 以上。CPU デコード: 10bit のプレーン）
bool VideoEngine::wantsRgba16(const VideoFrame& Frame) const
{
    if (Frame.src_mode == SRC_NV12_TILE) return VideoInfo.bitdepth > 8;
    if (Frame.src_mode == SRC_YUV_PLANE)
        return Frame.plane_format == YUVFMT_YUV420P_10 || Frame.plane_format == YUVFMT_YUV422P_10
            || Frame.plane_format == YUVFMT_GBRP_10;
    return false;
}

// 10bit 経路: NVDEC の P010 タイル → RGBA16（タイル数によらず 1 本のカーネル）
bool VideoEngine::p010ToSurface(const VideoFrame& Frame, cudaSurfaceObject_t surf)
{
    const int n = Frame.tile_count;
    if (n != 1 && n != 2 && n != 4 && n != 8) {
        qWarning() << "[VideoEngine] unsupported tile count:" << n;
        return false;
    }
    bool aligned = false, packed = false;
    const P010Tiles t = decodeRowsTiles(Frame, VideoInfo.width_scale, aligned, packed);
    // 本線は行ごとのカーネル。先頭・pitch が 16 の倍数でないときだけ旧版（通常は通らない）
    if (aligned)
        return CUDA_IMG_Proc->decode_rows_p010_to_rgba16(surf, t, width_, height_, interop_stream);
    if (packed) {
        qWarning() << "[VideoEngine] 詰めたタイルの先頭・pitch が 16 の倍数ではありません";
        return false;
    }
    return CUDA_IMG_Proc->p010_tiles_to_rgba16_surf(surf, t, width_, height_, interop_stream);
}

bool VideoEngine::yuvToSurface(const VideoFrame& Frame, cudaSurfaceObject_t surf)
{
    const int W = width_;
    const int H = height_;

    uint8_t* p [3];
    size_t   pp[3];
    for (int i = 0; i < 3; i++) {
        p [i] = Frame.d_plane[i];
        pp[i] = Frame.plane_pitch[i];
    }

    // 10bit 経路（RGBA16）: 10bit のプレーンだけがここに来る（wantsRgba16）
    if (rgba16_) {
        switch (Frame.plane_format) {
        case YUVFMT_YUV420P_10:
            return CUDA_IMG_Proc->yuv420p10_to_rgba16_surf(surf, p[0], pp[0], p[1], pp[1], p[2], pp[2], W, H,
                                                           Frame.plane_is_be, interop_stream);
        case YUVFMT_YUV422P_10:
            return CUDA_IMG_Proc->yuv422p10_to_rgba16_surf(surf, p[0], pp[0], p[1], pp[1], p[2], pp[2], W, H,
                                                           Frame.plane_is_be, interop_stream);
        case YUVFMT_GBRP_10:
            // data[0]=G, data[1]=B, data[2]=R → カーネルは r, g, b の順
            return CUDA_IMG_Proc->gbrp10_to_rgba16_surf(surf, p[2], pp[2], p[0], pp[0], p[1], pp[1], W, H, interop_stream);
        default:
            qWarning() << "[VideoEngine] unsupported plane format (10bit):" << Frame.plane_format;
            return false;
        }
    }

    switch (Frame.plane_format) {
    case YUVFMT_YUV420P_8:
        return CUDA_IMG_Proc->yuv420p_to_RGBA_8bit_surf(surf, p[0], pp[0], p[1], pp[1], p[2], pp[2], W, H, interop_stream);
    case YUVFMT_YUV420P_10:
        return CUDA_IMG_Proc->yuv420p_to_RGBA_10bit_surf(surf, p[0], pp[0], p[1], pp[1], p[2], pp[2], W, H,
                                                         Frame.plane_is_be, interop_stream);
    case YUVFMT_YUV422P_8:
        return CUDA_IMG_Proc->yuv422p_to_RGBA_8bit_surf(surf, p[0], pp[0], p[1], pp[1], p[2], pp[2], W, H, interop_stream);
    case YUVFMT_YUV422P_10:
        return CUDA_IMG_Proc->yuv422p_to_RGBA_10bit_surf(surf, p[0], pp[0], p[1], pp[1], p[2], pp[2], W, H,
                                                         Frame.plane_is_be, interop_stream);
    case YUVFMT_UYVY422_8:
        return CUDA_IMG_Proc->uyvy422_to_RGBA_8bit_surf(surf, p[0], pp[0], W, H, interop_stream);
    case YUVFMT_GBRP_10:
        // data[0]=G, data[1]=B, data[2]=R → カーネルは r, g, b の順
        return CUDA_IMG_Proc->rgb_to_RGBA_10bit_surf(surf,
                                                     p[2], pp[2],
                                                     p[0], pp[0],
                                                     p[1], pp[1],
                                                     W, H, interop_stream);
    default:
        qWarning() << "[VideoEngine] unsupported plane format:" << Frame.plane_format;
        return false;
    }
}

// ==============================================================
// 処理（FBO_Rendering: 画像処理をして裏の組に書く。名前は旧版の名残。今は FBO を使わない）
// ==============================================================

void VideoEngine::FBO_Rendering(const VideoFrame& Frame)
{
    // エンコードから通常モード移行の場合はスキップ
    if ((prev_encode_state == STATE_ENCODING) && encode_state == STATE_NOT_ENCODE) {
        prev_encode_state = encode_state;
        return;
    }
    prev_encode_state = encode_state;

    // このコマを出してよい時刻（表示のペース。1 回の描画で使い捨て）
    const qint64 releaseAt = nextReleaseNs_;
    const quint64 releaseGen = nextReleaseGen_;
    nextReleaseNs_ = 0;
    nextReleaseGen_ = 0;

    collectRetiredGl();
    // 書く組を用意する（裏 → 空き → 作る → 一番古い処理済みを上書き。videoengine_ring.cpp）
    if (!acquireBack()) return;
    // 描画がこの組（前の表）を読み終えてから上書きする（GPU 側で待つ。この後の map が CUDA をその後にする）
    waitBackFree();

    // 計測（CSV の proc_*）: このコマの処理を積み始めた時刻（upload したコマだけ）
    HostStamp* hs = curUploadSeq_ > 0 ? &hostStamps_[curUploadSeq_ % kHostStamps] : nullptr;
    if (hs) hs->procCpuNs = mono_now_ns();

    // 処理パスの値（CUDA・GL 共用）: 設定・係数が変わったら作り直す。ON/OFF は毎コマ読む（パスの並びは設定どおり）
    const bool paramsChanged = filter_change_flag || kernel_change_flag;
    if (paramsChanged) procParams_.update(g_AppSettings, gaussKernel_, avgKernel_);
    procParams_.readSwitches(g_AppSettings);
    if (paramsChanged && glRef_) glRef_->setParams(procParams_);   // GL 版の uniform（比べるときだけ）
    filter_change_flag = false;
    kernel_change_flag = false;

    // ---- 処理パス: 全解像度の入力 → 処理後（CUDA。GL 版で比べるときは GL も。docs/IMG_PROCESS_CORE.md 5.5）----
    process();
    CUDA_IMG_Proc->proc_collect_compare();

    if (screenshot_flag) {
        screenshot_flag = false;
        doScreenshot(Frame);
    }

    if (encode_state == STATE_ENCODING) {
        encodeFrame(Frame);
        return;
    }
    if (encode_state != STATE_NOT_ENCODE) return;

    // ---- 表示モード ----
    // ヒストグラム（全解像度の処理後から。結果は裏の組のピン留めメモリへ。統計は表に入ってから: frontHistogram）
    back_.histSeq = 0;
    if (g_AppSettings.histgram_flag) {
        histogramToBack();
    } else if (hist_valid_) {
        hist_valid_ = false;
        emit histogramChanged();
    }

    // 表示用の縮小と表示ツール（比較・チャンネル・ゼブラ・タイル境界）: 処理後 → 裏の組のテクスチャ。
    //   全解像度の処理後は変えないので、ヒストグラム・画像保存・エンコードには入らない
    renderDisplay();

    // スポイト: このフレームの画素のコピーを積む（要求があるときだけ。待たない）
    if (pickX_ >= 0) pickIssue(Frame.FrameNo);

    // 計測: このコマの GPU の処理（処理パス・ヒストグラム・表示）の終わりの印（読むのは画面に出たとき。onFrameShown）
    if (hs && hs->procEv[0] && hs->procEv[1]) hs->procTimed = CUDA_OK(cudaEventRecord(hs->procEv[1], interop_stream));

    frame_valid_ = true;
    frame_serial_++;
    rendered_.serial   = frame_serial_;
    rendered_.frameNo  = Frame.FrameNo;
    rendered_.uploadNs = pendingUploadNs_ >= 0 ? pendingUploadNs_ : mono_now_ns();
    rendered_.releaseOffNs = heartbeat_ ? drawReleaseOffNs_ : -1;
    rendered_.cycleEpoch   = cycleEpoch_;
    rendered_.workEpoch    = workEpoch_;   // 拍の外（ペースなし・一時停止）は 1 コマに要る時間に数えない
    pendingUploadNs_   = -1;
    rendered_.tickNs        = Frame.t_tick_ns;
    rendered_.decodeBeginNs = Frame.t_decode_begin_ns;
    rendered_.emitNs        = Frame.t_emit_ns;
    rendered_.upSeq         = curUploadSeq_;   // upload の時だけ（rerender は 0）
    curUploadSeq_           = 0;
    rendered_.recvNs        = Frame.t_recv_ns;
    rendered_.paced         = Frame.paced;
    rendered_.wakePlanNs    = Frame.t_wake_plan_ns;
    rendered_.wakeNs        = Frame.t_wake_ns;
    rendered_.pendWaits     = Frame.pend_waits;
    rendered_.dropped       = Frame.paced_dropped;
    rendered_.releaseNs     = releaseAt;
    rendered_.releaseGen    = releaseGen;
    rendered_.upWaitMs      = upWaitMs_;
    rendered_.upMapMs       = upMapMs_;
    rendered_.upFboMs       = -1;
    rendered_.upTotalMs     = -1;
    upWaitMs_ = upMapMs_ = -1;
    // 処理済みへ（出してよい sync 以降の sync で表に入る。sync の回数で数えるときは時刻では止めない = 時刻は CSV・保険のタイマーだけ）
    commitBack(rendered_, releaseGen > 0 ? 0 : releaseAt, releaseGen);
    emit frameReady();

    // 保険: 拍が来ないとき（時計が止まった）のために、出す vblank の 1 つ前の vblank の 1/4 周期後にタイマーでも拾う。
    // 拾うのは表に入るコマがあるとき（frameDue）だけ
    if (releaseTimer_) {
        const qint64 now = mono_now_ns();
        if (releaseAt > 0) {
            qint64 vb = 0; double per = 0;
            const qint64 kickAt = releaseAt + (vblankGrid(vb, per) ? qint64(per * 0.75) : 12000000);
            releaseTimer_->start(std::max(0, int((kickAt - now + 500000) / 1000000)));
        } else {
            releaseTimer_->stop();
        }
    }
}

// 処理パス: 全解像度の入力 → 処理後。ON のパスが無ければ処理後を作らず入力をそのまま使う（procIsInput_）
//   CUDA_VIEWER_PROC = gl は GL 版で処理後を作り、compare は CUDA 版で作ってから GL 版との差を数える
bool VideoEngine::process()
{
    if (procBackend_ == ProcBackend::Gl && glRef_) {
        procIsInput_ = false;
        if (processWithGl(false)) return true;
        static int glFails = 0;   // 失敗したコマは CUDA でかける（画面を空にしない）。理由は CUDA_OK が出す
        if (++glFails <= 5) qWarning() << "[VideoEngine] GL 版の処理パスに失敗。このコマは CUDA でかける";
    }
    bool ok = true;
    if (CUDA_ImageProcess::proc_is_identity(procParams_)) {
        procIsInput_ = true;
    } else {
        procIsInput_ = false;
        perf_.filterCudaBegin(interop_stream);
        ok = CUDA_IMG_Proc->proc_run(frames_.in().image(), frames_.proc().image(), width_, height_, rgba16_, procParams_,
                                     interop_stream);
        perf_.filterCudaEnd(interop_stream);
        if (!ok) {
            static int fails = 0;   // 処理後は書きかけなので、このコマは処理前を出す。理由は CUDA_OK / launch_check が出す
            if (++fails <= 5) qWarning() << "[VideoEngine] CUDA の処理パスに失敗。このコマは処理前を出す";
            procIsInput_ = true;
        }
    }
    if (procBackend_ == ProcBackend::Compare && glRef_) processWithGl(true);
    return ok;
}

// GL 版の処理パス（GlReferenceProc）。入力を GL へ写してシェーダでかけ、結果を CUDA で読む:
//   compareOnly = false: 全解像度の処理後へ写す（GL の向きなので上下を戻す）
//   compareOnly = true : 処理後（CUDA 版）との差を数える（結果は proc_collect_compare がログへ）
bool VideoEngine::processWithGl(bool compareOnly)
{
    if (!glRef_->upload(frames_.in().array, width_, height_, rgba16_, interop_stream)) return false;
    glRef_->process(procParams_, perf_);
    procgpu::Image ref;
    if (!glRef_->mapResult(interop_stream, ref)) return false;
    const bool ok = compareOnly
        ? CUDA_IMG_Proc->proc_compare(ref, procPlane().image(), width_, height_, rgba16_, procParams_, interop_stream)
        : CUDA_IMG_Proc->proc_copy(ref, frames_.proc().image(), width_, height_, rgba16_, interop_stream);
    glRef_->unmapResult(interop_stream);
    return ok;
}

// CUDA_VIEWER_PROC = cuda（既定）/ gl / compare
VideoEngine::ProcBackend VideoEngine::procBackendFromEnv()
{
    const QString v = qEnvironmentVariable("CUDA_VIEWER_PROC").trimmed().toLower();
    ProcBackend b = ProcBackend::Cuda;
    if (v == "gl") b = ProcBackend::Gl;
    else if (v == "compare") b = ProcBackend::Compare;
    else if (!v.isEmpty() && v != "cuda") qWarning() << "[VideoEngine] CUDA_VIEWER_PROC の値が分からない（cuda / gl / compare）:" << v;
    qInfo().noquote() << "[VideoEngine] 処理パス:"
                      << (b == ProcBackend::Cuda ? "CUDA" : b == ProcBackend::Compare ? "CUDA（GL 版と比べる）" : "GL");
    return b;
}

void VideoEngine::rerender(const VideoFrame& Frame)
{
    // 裏の組がまだ無い（入れ替えた直後の空の組）ときは FBO_Rendering が作る
    if (!initialize_completed_flag || width_ <= 0 || height_ <= 0 || !frames_.valid()) return;
    if (!makeCurrent()) return;
    FBO_Rendering(Frame);
}

void VideoEngine::reset()
{
    frame_valid_ = false;
    hist_valid_  = false;
    frame_serial_++;
    h_hist_stats = HistStats{};           // 前のファイルの統計を持ち越さない
    hist_labels_.clear();
    shownHist_.clear();
    shownHistBins_ = 0;
    shownHistKey_ = 0;
    view_ = renderedView_ = ViewRequest{};   // 次のファイルの最初のコマは全体を収める（VideoItem が次の sync で範囲を渡し直す）
    // 表示の計測も次のファイルへ持ち越さない
    rendered_ = presented_ = ShownFrame{};
    readyLat_.clear();   // 別のファイル・解像度: GPU の処理の重さを測り直す
    gpuWork_.clear();
    renderGpu_.clear();
    readySpan_.clear();
    restartFrameCycle();
    lateFrames_ = 0;
    if (timeline_) timeline_->resetChain();
    dropAllReady();             // 処理済みのコマは出さない
    ringDecided_   = false;     // 組の数は次のファイルの最初のコマで決め直す
    nextReleaseNs_ = 0;
    nextReleaseGen_ = 0;
    frontReset_.store(true);    // 表は次の sync で消す（front_ を書くのは sync だけ）
    if (releaseTimer_) releaseTimer_->stop();
    pendingUploadNs_  = -1;
    lastPresentNs_    = -1;
    lastPresentFrame_ = -1;
    overwrittenSince_ = 0;
    prevTickNs_       = 0;
    prevVblankIdx_    = -1;
    prevVblankNs_     = 0;
    emit frameReady();
    emit histogramChanged();
}

GLsync VideoEngine::makeFrameFence()
{
    GLsync s = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    // 張った側で flush しないと、他のコンテキストで待つ側が永久に待つことがある
    glFlush();
    return s;
}

// 裏に書く前（engine のコンテキスト）: 今の裏を描画が読み終えるのを GPU 側で待つ（CPU は待たない）
void VideoEngine::waitBackFree()
{
    QMutexLocker lock(&fenceMutex_);
    if (backFreeFence_) {
        glWaitSync(backFreeFence_, 0, GL_TIMEOUT_IGNORED);
        glDeleteSync(backFreeFence_);
        backFreeFence_ = nullptr;
    }
}

// 描画の sync（VideoItem / HistogramItem::updatePaintNode）から呼ぶ
void VideoEngine::waitFrameFence()
{
    QOpenGLContext* cur = QOpenGLContext::currentContext();
    if (!cur || cur == ctx_) return;

    QMutexLocker lock(&fenceMutex_);
    if (frameFence_ && !frameFenceWaited_) {
        cur->extraFunctions()->glWaitSync(frameFence_, 0, GL_TIMEOUT_IGNORED);
        frameFenceWaited_ = true;
    }
}

// ==============================================================
// 拍と描画（vblank の拍で描く・描画の順番。docs/RENDER_CORE.md 1）
// 表へ入れる（syncFront）と組の輪は videoengine_ring.cpp
// ==============================================================

void VideoEngine::setPresentWindow(QQuickWindow* w)
{
    if (presentWindow_) presentWindow_->removeEventFilter(this);
    presentWindow_ = w;
    if (w) w->installEventFilter(this);
    // vblank の拍（自前の表示のときだけ使う。onVblankTick が見る）
    if (w) VblankClock::instance().setTick(this, [this](qint64 ns, int n, qint64 post) { onVblankTick(ns, n, post); });
    else   VblankClock::instance().setTick(nullptr, {});
}

bool VideoEngine::eventFilter(QObject* obj, QEvent* ev)
{
    // 診断: Ctrl+Shift+M でログに印（RENDER_DEBUG=1 のとき。記録と突き合わせる）
    if (RenderDebug::enabled() && obj == presentWindow_ && ev->type() == QEvent::KeyPress) {
        const auto* ke = static_cast<QKeyEvent*>(ev);
        if (ke->key() == Qt::Key_M && (ke->modifiers() & Qt::ControlModifier) && (ke->modifiers() & Qt::ShiftModifier)) {
            RENDER_LOG << "[mark] 印";
            return true;
        }
    }
    if (obj == presentWindow_ && ev->type() == QEvent::UpdateRequest && heartbeat_ && !inKick_) {
        deferredUpdate_ = true;            // 次の拍で描く
        return true;
    }
    return QObject::eventFilter(obj, ev);
}

// 拍で描くか（表示のペースの最中だけ）。拍の間の UI の変更は印だけ付け、次の拍でまとめて描く（RENDER_CORE.md 1.2）
void VideoEngine::setHeartbeat(bool on)
{
    if (heartbeat_ == on) return;
    heartbeat_ = on;
    if (timeline_) timeline_->resetChain();   // 表示のペースの外と中で、予定の数え方が続かない
    if (!on && deferredUpdate_ && presentWindow_) {
        deferredUpdate_ = false;
        presentWindow_->requestUpdate();   // 止めていた UI の更新を描く
    }
}

// vblank の拍（VblankClock のスレッドから届く）。sync の回数を vblank の回数で数え、描くのは要る vblank だけ
void VideoEngine::onVblankTick(qint64 vblankNs, int vblanks, qint64 postNs)
{
    lastSyncNs_.store(vblankNs);
    lastTickRecvNs_ = mono_now_ns();
    lastTickPostNs_ = postNs;
    syncGen_.fetch_add(quint64(std::max(1, vblanks)));
    if (!heartbeat_) return;   // 表示のペースの外: 描くのは今までどおり（frameReady・UI の requestUpdate）
    // 前の拍の描画が Present まで行かなかった（待機ハンドルの合図を待っていた等）: 待たせたままにしない
    if (std::exchange(awaitingPresent_, false)) {
        if (drawDoneTimer_) drawDoneTimer_->stop();
        drawDoneWaitFence_ = nullptr;
        emit vblankDrawIssued();
    }
    ticksSinceDraw_ += std::max(1, vblanks);
    // UI だけの更新は、次にコマを出す vblank の描画にまとめる（RENDER_CORE.md 1.2）。
    // plannedEvery_ より長く描いていなければ UI だけでも描く。コマが控えているときは UI だけでは描かない
    const bool uiDue = deferredUpdate_ && ticksSinceDraw_ >= plannedEvery_.load() && ready_.empty();
    if (frameDue() || uiDue) {
        awaitingPresent_ = true;
        ++drawWaitToken_;   // 前の拍の描画の知らせ（onDrawDone）はもう使わない
        drawKickNs_ = mono_now_ns();
        kickPresent();   // 書く組が空いていればその場で描いて Present する（notePresentIssued）
    } else {
        // この vblank は描かない: すぐ次のコマを積んでよい（1 コマに要る時間には最後に描いた拍の値を使う）
        emit vblankDrawIssued();
    }
}

// 次の描画で表に入るコマがあるか（syncFront が選ぶ条件と同じ）。偽なら描かない
//   （表の変わらない Present は待ち行列をふさぎ、次のコマが 1 vblank 遅れる。RENDER_CORE.md 1.2）
bool VideoEngine::frameDue()
{
    const quint64 gen = syncGen_.load();
    const qint64 now = mono_now_ns();
    int eligible = -1;
    for (int i = 0; i < int(ready_.size()); ++i) {
        const ReadyFrame& r = ready_[size_t(i)];
        if (r.releaseAtGen > 0 && gen < r.releaseAtGen) break;
        if (r.releaseAtNs > 0 && now < r.releaseAtNs) break;
        eligible = i;
    }
    if (eligible < 0) return false;
    if (!g_vsync_paced) return true;   // vsync オフは処理の終わりを待たずに入れる（syncFront と同じ）
    QOpenGLContext* cur = QOpenGLContext::currentContext();
    if (!cur && !makeCurrent()) return true;   // 確かめられない: 描いてみる（syncFront が見る）
    cur = QOpenGLContext::currentContext();
    for (int i = eligible; i >= 0; --i) {
        const GLsync f = ready_[size_t(i)].fence;
        if (!f) return true;
        const GLenum st = cur->extraFunctions()->glClientWaitSync(f, 0, 0);
        if (st == GL_ALREADY_SIGNALED || st == GL_CONDITION_SATISFIED) return true;
    }
    return false;
}

// その場で sync まで進める。UpdateRequest を直接送る（update だけだと Windows は約 5ms 後になる）
void VideoEngine::kickPresent()
{
    if (ready_.empty() && !heartbeat_) return;
    emit presentRequested();   // 映像とヒストグラムの item が update()（同期の接続）
    if (presentWindow_) {
        inKick_ = true;
        deferredUpdate_ = false;   // この sync で UI の変更もまとめて描く
        const qint64 t0 = mono_now_ns();
        ++kicks_;
        ticksSinceDraw_ = 0;
        QEvent ev(QEvent::UpdateRequest);
        QCoreApplication::sendEvent(presentWindow_, &ev);
        // 計測（CSV の kick_max_ms / kick_sum_ms）: sync を頼んで GUI スレッドが止まった時間
        const double ms = (mono_now_ns() - t0) / 1e6;
        kickSumMs_ += ms;
        if (ms > kickMaxMs_) kickMaxMs_ = ms;
        inKick_ = false;
    }
}

// この vblank の描画を Present した。次のコマの処理は、この描画の後に積む（RENDER_CORE.md 1.3）
void VideoEngine::notePresentIssued()
{
    if (!awaitingPresent_) return;
    if (drawOrderSem_) {
        // 順番は GPU が守る（次のコマの CUDA の仕事はこの描画の合図を待つ。upload）: 積んだらすぐ次のコマを積んでよい
        releaseAfterDraw();
        return;
    }
    if (drawDoneWaiter_ && drawDoneWaiter_->running()) {
        GLsync w = nullptr;
        {
            QMutexLocker lock(&fenceMutex_);
            w = std::exchange(drawWaitFence_, nullptr);
        }
        if (w) { drawDoneWaiter_->watch(w, drawWaitToken_); return; }   // 通ったら onDrawDone
        // フェンスが無い（この拍の描画で張れなかった）: 下のタイマーで見る
    }
    {
        QMutexLocker lock(&fenceMutex_);
        drawDoneWaitFence_ = displayDoneFence_;   // この描画の終わり（noteAfterRendering）
    }
    pollDrawDone();
}

// 描画の合図（DrawOrderFence。D3D12 の共有フェンス）を CUDA に読み込む。GUI スレッド（表示用 GPU がカレントの CUDA）
void VideoEngine::attachDrawOrder(DrawOrderFence* fence)
{
    detachDrawOrder();
    if (!fence || !fence->valid() || !fence->sharedHandle()) return;
    cudaExternalSemaphoreHandleDesc d = {};
    d.type = cudaExternalSemaphoreHandleTypeD3D12Fence;
    d.handle.win32.handle = fence->sharedHandle();
    cudaExternalSemaphore_t sem = nullptr;
    const cudaError_t e = cudaImportExternalSemaphore(&sem, &d);
    if (e != cudaSuccess) {
        qWarning() << "[VideoEngine] 描画の順番を GPU で決められない（CUDA にフェンスを読み込めない:" << cudaGetErrorString(e)
                   << "）。CPU が描画の終わりを待つ";
        cudaGetLastError();
        return;
    }
    drawOrder_ = fence;
    drawOrderSem_ = sem;
    RENDER_LOG << "[VideoEngine] 描画の順番: GPU で決める（描画の後の合図を次のコマの CUDA が待つ。D3D12 の共有フェンス）";
}

void VideoEngine::detachDrawOrder()
{
    if (!drawOrderSem_) { drawOrder_ = nullptr; return; }
    if (interop_stream) cudaStreamSynchronize(interop_stream);   // 待っている仕事が終わってから
    cudaDestroyExternalSemaphore(drawOrderSem_);
    drawOrderSem_ = nullptr;
    drawOrder_ = nullptr;
}

// この vblank の描画が GPU で終わったら vblankDrawIssued。まだなら 1ms 後に見直す（GUI スレッドは待たない）
void VideoEngine::pollDrawDone()
{
    if (!awaitingPresent_) return;
    bool done = true;
    {
        QMutexLocker lock(&fenceMutex_);
        const GLsync f = drawDoneWaitFence_;
        if (f && f == displayDoneFence_) {
            QOpenGLContext* cur = QOpenGLContext::currentContext();
            if (!cur && makeCurrent()) cur = QOpenGLContext::currentContext();
            if (cur) {
                const GLenum st = cur->extraFunctions()->glClientWaitSync(f, 0, 0);
                done = st == GL_ALREADY_SIGNALED || st == GL_CONDITION_SATISFIED || st == GL_WAIT_FAILED;
            }
        }
    }
    if (!done) { drawDoneTimer_->start(); return; }
    drawDoneTimer_->stop();
    drawDoneWaitFence_ = nullptr;
    releaseAfterDraw();
}

// 描画の終わりを待つスレッドから: この拍の描画が GPU で終わった。古い拍の分（次の拍が先に来て出し済み）は捨てる
void VideoEngine::onDrawDone(quint64 token, qint64 doneNs)
{
    (void)doneNs;
    if (token != drawWaitToken_ || !awaitingPresent_) return;
    if (drawDoneTimer_) drawDoneTimer_->stop();
    drawDoneWaitFence_ = nullptr;
    releaseAfterDraw();
}

// この拍の描画の後: 次のコマを積んでよい。描画を頼んでからここまでを記録する（frameCycleMs の前半。RENDER_CORE.md 3.1）
void VideoEngine::releaseAfterDraw()
{
    drawReleaseOffNs_ = drawKickNs_ > 0 ? std::max<qint64>(0, mono_now_ns() - drawKickNs_) : -1;
    awaitingPresent_ = false;
    emit vblankDrawIssued();   // 先に次のコマの upload（PlayerController::tryPresent）
    emit drawIssued();         // その後に UI の定期更新
}

// ==============================================================
// 描画の前後（PresentHost から呼ぶ）と GPU の時間の計測
// ==============================================================

// QQuickWindow::beforeRendering（PresentHost の描画。sync の後、描画の前）から呼ぶ
void VideoEngine::noteBeforeRendering(QQuickWindow* w)
{
    QOpenGLContext* cur = QOpenGLContext::currentContext();
    if (!cur || cur == ctx_) return;
    const qint64 now = mono_now_ns();
    if (renderStampInit() && now - rsCalibNs_ > 1000000000LL) {   // GPU の時計と mono_now_ns の差（1 秒ごと）
        GLint64 g = 0;
        cur->extraFunctions()->glGetInteger64v(GL_TIMESTAMP, &g);
        rsCalibNs_  = mono_now_ns();
        rsOffsetNs_ = rsCalibNs_ - qint64(g);
    }
    if (rsQs_) cur->extraFunctions()->glDeleteQueries(1, &rsQs_);
    if (renderStampsOn_.load()) {   // 描画の始まり（ここまでにためたコマンドも先に GL へ出す）
        if (w) w->beginExternalCommands();
        rsQs_ = renderStamp();
        if (w) w->endExternalCommands();
    } else {
        rsQs_ = 0;
    }
    rsCpuBeginNs_ = now;
}

// afterRendering（Present の前）: このフレームの描画を全部含むフェンスを置く（表から外した組に書く前に待つ）。
//   Qt 6 の RHI は描画をためているので、beginExternalCommands で GL へ出させてから置く（RENDER_CORE.md 1.4）
void VideoEngine::noteAfterRendering(QQuickWindow* w)
{
    afterRenderNs_.store(mono_now_ns());
    QOpenGLContext* cur = QOpenGLContext::currentContext();
    if (!cur || cur == ctx_) return;
    if (w) w->beginExternalCommands();   // ためていたこのフレームの描画を GL へ出す
    QOpenGLExtraFunctions* f = cur->extraFunctions();
    if (rsQe_) { f->glDeleteQueries(1, &rsQe_); rsQe_ = 0; }
    if (renderStampsOn_.load()) rsQe_ = renderStamp();   // 計測（CSV の rnd_*）: 描画の終わり
    GLsync s = f->glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    // 拍で頼んだ描画: 描画の終わりを待つスレッドに渡すフェンスも張る（displayDoneFence_ は次の描画で消すので渡せない）
    GLsync w2 = (heartbeat_ && awaitingPresent_ && !drawOrderSem_ && drawDoneWaiter_ && drawDoneWaiter_->running())
                    ? f->glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0) : nullptr;
    f->glFlush();
    {
        QMutexLocker lock(&fenceMutex_);
        if (displayDoneFence_) f->glDeleteSync(displayDoneFence_);
        displayDoneFence_ = s;
        if (w2) {
            if (drawWaitFence_) f->glDeleteSync(drawWaitFence_);   // Present まで行かなかった描画の分
            drawWaitFence_ = w2;
        }
    }
    if (w) w->endExternalCommands();
}

// 表へ入れる（syncFront）は videoengine_ring.cpp

// 描画の GL のタイムスタンプ（計測。CSV の rnd_*）。クエリはコンテキスト間で共有されないので描画で作って読む
namespace {
using PfnQueryCounter        = void (QOPENGLF_APIENTRYP)(GLuint, GLenum);
using PfnGetQueryObjectui64v = void (QOPENGLF_APIENTRYP)(GLuint, GLenum, GLuint64*);
}
bool VideoEngine::renderStampInit()
{
    if (rsInit_) return rsQueryCounter_ != nullptr;
    rsInit_ = true;
    QOpenGLContext* cur = QOpenGLContext::currentContext();
    if (!cur) return false;
    rsQueryCounter_ = cur->getProcAddress("glQueryCounter");
    rsGetQueryUi64_ = cur->getProcAddress("glGetQueryObjectui64v");
    if (!rsQueryCounter_ || !rsGetQueryUi64_) { rsQueryCounter_ = rsGetQueryUi64_ = nullptr; return false; }
    return true;
}

GLuint VideoEngine::renderStamp()
{
    if (!renderStampInit()) return 0;
    QOpenGLExtraFunctions* f = QOpenGLContext::currentContext()->extraFunctions();
    GLuint q = 0;
    f->glGenQueries(1, &q);
    reinterpret_cast<PfnQueryCounter>(rsQueryCounter_)(q, GL_TIMESTAMP);
    return q;
}

// 描画のクエリを読む（まだなら -1）。読んだら消す
qint64 VideoEngine::renderStampRead(GLuint q, bool wait)
{
    if (!q || !rsGetQueryUi64_) return -1;
    QOpenGLExtraFunctions* f = QOpenGLContext::currentContext()->extraFunctions();
    GLuint avail = wait ? 1 : 0;   // wait: GL_QUERY_RESULT が出るまで待つ
    if (!wait) f->glGetQueryObjectuiv(q, GL_QUERY_RESULT_AVAILABLE, &avail);
    qint64 r = -1;
    if (avail) {
        GLuint64 t = 0;
        reinterpret_cast<PfnGetQueryObjectui64v>(rsGetQueryUi64_)(q, GL_QUERY_RESULT, &t);
        r = qint64(t) + rsOffsetNs_;
    }
    f->glDeleteQueries(1, &q);
    return r;
}

// engine の処理の GPU の時刻（計測）を読む（変換のストリームの CPU コールバックの時刻。upload したコマだけ）
//   処理の始め = 変換の終わり、終わり = 処理パス・ヒストグラム・表示の終わり。ヒストグラムは CUDA のイベントの間
VideoEngine::ProcGpu VideoEngine::takeProcGpu(quint64 upSeq)
{
    ProcGpu r;
    if (upSeq == 0) return r;
    HostStamp& h = hostStamps_[upSeq % kHostStamps];
    if (h.seq.load() != upSeq) return r;   // 古すぎて上書きされた
    r.cpuStartNs = h.procCpuNs;
    r.gpuStartNs = h.convNs.load();
    if (r.gpuStartNs > 0 && h.procTimed && cudaEventQuery(h.procEv[1]) == cudaSuccess) {
        float ms = 0;
        if (cudaEventElapsedTime(&ms, h.procEv[0], h.procEv[1]) == cudaSuccess) r.gpuEndNs = r.gpuStartNs + qint64(double(ms) * 1e6);
    }
    if (h.histTimed && h.histEv[0] && h.histEv[1] && cudaEventQuery(h.histEv[1]) == cudaSuccess) {
        float ms = 0;
        if (cudaEventElapsedTime(&ms, h.histEv[0], h.histEv[1]) == cudaSuccess) r.histGpuMs = ms;
    }
    return r;
}

// ==============================================================
// 画面に出たコマ（合図 → recordShownFrame → onFrameShown）
// ==============================================================

// Present が画面に入った（待機ハンドルの合図。PresentHost）: 表にあったコマを控える
void VideoEngine::onPresentShown(unsigned presentId, PresentTimeline* timeline)
{
    timeline_ = timeline;
    shownPresentId_ = presentId;
    recordShownFrame();
}

bool VideoEngine::hasDisplayFeedback() const
{
    return timeline_ && timeline_->hasStats();
}

// Present した絵が画面に入った（onPresentShown から。GUI スレッド・PresentHost の文脈がカレント）
void VideoEngine::recordShownFrame()
{
    renderGen_.fetch_add(1);
    if (releasing_) {   // ファイルの後始末: 描画が進んだので続ける（engine の文脈で）
        ++releaseRenders_;
        QMetaObject::invokeMethod(this, [this] { continueRelease(); }, Qt::QueuedConnection);
    }

    // 計測は GUI スレッドで（front_ を書くのは sync だけなので、ここで読んでよい）
    const qint64 now   = mono_now_ns();
    const qint64 after = afterRenderNs_.exchange(0);
    const ShownFrame shown = front_.valid ? front_.shown : ShownFrame{};
    const quint64 gen  = syncGen_.load();   // 画面に入った時点の sync の回数
    const unsigned presentId = std::exchange(shownPresentId_, 0u);   // 自前の表示のときだけ（onPresentShown）
    // 計測: この描画が GPU で始まった・終わった時刻（画面に入った後なのでたいてい読める。読めなければ -1）
    RenderGpu rg;
    rg.cpuBeginNs = rsCpuBeginNs_;
    rg.gpuStartNs = renderStampRead(rsQs_); rsQs_ = 0;
    rg.gpuEndNs   = renderStampRead(rsQe_); rsQe_ = 0;
    QMetaObject::invokeMethod(this, [this, now, after, shown, gen, rg, presentId] {
        onFrameShown(now, after, shown, gen, rg, presentId);
    }, Qt::QueuedConnection);
}

// 取りこぼし（予定の vblank に出なかった）を原因で分ける（RENDER_CORE.md 8.2）:
//   3 = 処理（予定の sync に間に合わない）、1 = 表示側（表に入った後に vblank を逃した）、
//   2 = GUI（画面に入った知らせを受けるのが半周期以上遅れた）、0 = なし
int VideoEngine::classifyMiss(double intervalMs, const ShownFrame& painted)
{
    qint64 vb = 0; double per = 0;
    if (!vblankGrid(vb, per)) return 0;
    const bool procLate = painted.releaseGen > 0 && painted.entryGen > painted.releaseGen && painted.heldNotReady;
    bool dispLate = false;
    if (hasDisplayFeedback()) {
        if (lateFrames_ > 0) { --lateFrames_; dispLate = true; }
    } else {
        dispLate = intervalMs > 0 && intervalMs * 1e6 > per * (plannedEvery_.load() + 0.5);
    }
    if (procLate) return 3;
    if (!dispLate) return 0;
    return swapToGuiMaxMs_ * 1e6 > per * 0.5 ? 2 : 1;
}

void VideoEngine::setSteadyPlayback(bool on)
{
    steady_ = on;
    if (!on) {
        // 一時停止・シーク・逆再生の間は起点を捨てる（再開直後の長い間隔を数えない）
        lastPresentNs_    = -1;
        lastPresentFrame_ = -1;
        overwrittenSince_ = 0;
        prevTickNs_       = 0;
        prevVblankIdx_    = -1;
        prevVblankNs_     = 0;
        lateFrames_       = 0;
        if (timeline_) timeline_->resetChain();   // 再開後のコマと、止める前のコマの vblank を比べない
        perf_.resetTiming();
    }
}

void VideoEngine::onFrameShown(qint64 now, qint64 afterRender, const ShownFrame& painted, quint64 syncGenAtSwap,
                                 const RenderGpu& rg, unsigned presentId)
{
    GuiActivity::Scope gui("frameShown");
    {   // 計測（CSV の swap_to_gui_max_ms）: Present が画面に入った合図から、この通知を処理し始めるまで（GUI の混み具合）
        const double lag = (mono_now_ns() - now) / 1e6;
        if (lag > swapToGuiMaxMs_) swapToGuiMaxMs_ = lag;
    }
    Q_UNUSED(syncGenAtSwap);

    // swap の回数と時間は同じフレームの描き直しも数える（二重に描いていないか、swap が止まっていないか）
    const double swapMs = afterRender > 0 ? (now - afterRender) / 1e6 : -1.0;
    ++swapsSincePresent_;
    if (swapMs > swapMaxMsSince_) swapMaxMsSince_ = swapMs;

    // 新しいコマを初めて運んだ present を登録し、画面に出たと分かったコマが予定の vblank に出たかを見る
    const bool newFrame = painted.serial != 0 && painted.serial != presented_.serial;
    if (timeline_) {
        if (newFrame) timeline_->addFrame(steady_ && painted.releaseGen > 0 ? presentId : 0, painted.entryGen);
        lateFrames_ += timeline_->resolve();
    }
    // 1 回の描画の GPU の時間（vblank ごとに掛かる。表示の間隔を決める: renderGpuMs）
    if (rg.gpuStartNs > 0 && rg.gpuEndNs > rg.gpuStartNs) renderGpu_.add(std::min((rg.gpuEndNs - rg.gpuStartNs) / 1e6, 100.0));
    // 同じフレームの描き直し（UI だけの更新・ズーム・出す時刻待ち）は表示として数えない
    if (!newFrame) return;
    // このコマの GPU の処理が終わった時刻（計測。ログを取っていなくても毎回読む: readyLatencyMs）
    const ProcGpu procH = takeProcGpu(painted.upSeq);
    if (GpuWorkLog::enabled()) {   // 診断: このコマの変換と処理（どちらも CUDA のコールバックの時刻）が走った時間
        if (painted.upSeq > 0) {
            const HostStamp& h = hostStamps_[painted.upSeq % kHostStamps];
            if (h.seq.load() == painted.upSeq) {
                const qint64 rd = h.readyNs.load(), ex = h.expandNs.load(), cv = h.convNs.load();
                if (ex > 0) GpuWorkLog::add("decompress", qint64(painted.upSeq), rd, ex);
                GpuWorkLog::add("convert", qint64(painted.upSeq), ex > 0 ? ex : rd, cv);
            }
        }
        GpuWorkLog::add("process", qint64(painted.serial), procH.gpuStartNs, procH.gpuEndNs);
    }
    // 処理に要る時間（upload の始めから GPU の処理の終わり。順番待ちを含む）: readyLatencyMs（最大）と readySpanMs（p99）
    if (procH.gpuEndNs > 0 && painted.uploadNs > 0) {
        const double ms = std::clamp((procH.gpuEndNs - painted.uploadNs) / 1e6, 0.0, 200.0);
        readyLat_.add(ms);
        // 表示のペースで出したコマ（releaseGen あり）だけ数える（ペースを使わないコマはデータ待ちを含むため）
        const bool counted = steady_ && lastPresentNs_ >= 0 && painted.workEpoch == workEpoch_ && painted.releaseGen > 0;
        if (counted) {
            readySpan_.add(ms);
            if (painted.releaseOffNs >= 0 && painted.cycleEpoch == cycleEpoch_) frameCycle_.add(std::min(painted.releaseOffNs / 1e6 + ms, 200.0));
        }
    }
    // 1 コマの GPU の仕事 = 変換 ＋ 処理（処理パス・ヒストグラム・表示）。待ち時間は含まない（gpuWorkMs）
    if (procH.gpuEndNs > 0 && procH.gpuStartNs > 0 && painted.upSeq > 0) {
        const HostStamp& h = hostStamps_[painted.upSeq % kHostStamps];
        double convMs = 0;
        if (h.seq.load() == painted.upSeq) {
            const qint64 rd = h.readyNs.load(), cv = h.convNs.load();
            if (rd > 0 && cv > rd) convMs = (cv - rd) / 1e6;
        }
        const double ms = convMs + (procH.gpuEndNs - procH.gpuStartNs) / 1e6;
        if (ms > 0 && painted.workEpoch == workEpoch_) gpuWork_.add(std::min(ms, 200.0));
    }
    const double intervalMs = lastPresentNs_ >= 0 ? (now - lastPresentNs_) / 1e6 : -1.0;
    const double uploadIvMs = (lastPresentNs_ >= 0 && presented_.uploadNs >= 0 && painted.uploadNs >= 0)
                              ? (painted.uploadNs - presented_.uploadNs) / 1e6 : -1.0;
    const double latencyMs  = painted.uploadNs >= 0 ? (now - painted.uploadNs) / 1e6 : -1.0;
    const int    step       = lastPresentFrame_ >= 0 ? painted.frameNo - lastPresentFrame_ : 1;
    const int    overwritten = overwrittenSince_;

    if (steady_) perf_.addPresent(intervalMs, latencyMs, step, overwritten);

    // 取りこぼしの分類（表示の間隔とデコードの上限が使う。CSV の miss）。予定の間隔は presentEveryVblanks
    const int missCls = classifyMiss(intervalMs, painted);
    const double presSwapMax = swapMaxMsSince_, presGuiLag = swapToGuiMaxMs_;

    // 診断の CSV（RENDER_DEBUG=1。最初の表示で開く）
    if (!presentLogTried_) {
        presentLogTried_ = true;
        if (RenderDebug::enabled()) {
            const QString path = RenderDebug::csvPath("render_frames.csv");
            presentLogFile_ = std::make_unique<QFile>(path);
            if (presentLogFile_->open(QIODevice::WriteOnly | QIODevice::Truncate | QIODevice::Text)) {
                presentLog_ = std::make_unique<QTextStream>(presentLogFile_.get());
                *presentLog_ << "t_ms,frame_no,step,present_interval_ms,upload_interval_ms,upload_to_present_ms,overwritten,steady,"
                                "tick_interval_ms,tick_to_begin_ms,decode_ms,emit_to_recv_ms,recv_to_upload_ms,"
                                "vblank_idx,vblank_step,swap_phase,refresh_ms,paced,"
                                "swaps,swap_ms,swap_max_ms,sync_late_ms,pend_waits,dropped,vb_src,"
                                "up_wait_ms,up_map_ms,up_fbo_ms,up_total_ms,kick_max_ms,kick_sum_ms,swap_to_gui_max_ms,"
                                "miss,target_fps,cap_fps,over,"
                                "proc_q_ms,proc_gpu_ms,proc_end_to_sync_ms,proc_end_to_v_ms,rnd_q_ms,rnd_gpu_ms,rnd_end_to_v_ms,"
                                "data_ready_ms,conv_done_ms,ready_to_v_ms,interop_nb,"
                                "hist_gpu_ms,disp_prio,not_ready,ready_lat_ms,gpu_work_ms,ready_span_ms,feedback,free_to_up_ms\n";
                renderStampsOn_.store(true);
                qDebug().noquote() << "[RenderDebug] コマごとの記録:" << path;
            } else {
                qWarning() << "[RenderDebug] コマごとの記録を開けません:" << path;
                presentLogFile_.reset();
            }
        }
    }
    if (presentLog_) {
        // 受け渡しの内訳（ms。どれかの時刻が無ければ -1）
        auto span = [](qint64 a, qint64 b) { return (a > 0 && b > 0) ? (b - a) / 1e6 : -1.0; };
        const ShownFrame& f = painted;
        const double tickIv   = span(prevTickNs_, f.tickNs);
        const double tickBeg  = span(f.tickNs, f.decodeBeginNs);
        const double decodeMs = span(f.decodeBeginNs, f.emitNs);
        const double emitRecv = span(f.emitNs, f.recvNs);
        const double recvUp   = span(f.recvNs, f.uploadNs);

        // 実際の vblank（DWM）: swap の後の最初の vblank の番号と、swap が周期のどこで起きたか（0..1）
        qint64 vbIdx = -1; long long vbStep = -1; double phase = -1, refreshMs = -1;
        {
            qint64 vbNs = 0; double perNs = 0;
            if (vblankGrid(vbNs, perNs)) {
                const double k  = double(now - vbNs) / perNs;          // 最後の vblank から何周期後に swap したか
                const double kf = std::floor(k);
                phase     = k - kf;
                const qint64 nextVb = vbNs + qint64((kf + 1) * perNs);  // swap の後の最初の vblank
                // 番号は時刻の差から数える（DWM の cRefresh は qpcVBlank と食い違うことがあり使わない）
                if (prevVblankIdx_ >= 0 && prevVblankNs_ > 0) {
                    vbStep = std::llround(double(nextVb - prevVblankNs_) / perNs);
                    vbIdx  = prevVblankIdx_ + vbStep;
                } else {
                    vbIdx = 0;
                }
                prevVblankNs_ = nextVb;
                refreshMs     = perNs / 1e6;
            }
        }
        auto num = [](double v) { return QString::number(v, 'f', 3); };
        // GPU の時刻（計測）: 狙った vblank V = 出してよい時刻 ＋ 1 周期 ＋ 0.5ms。差が正なら余裕、負なら遅れ
        auto gpuSpan = [](qint64 a, qint64 b) { return (a > 0 && b > 0) ? (b - a) / 1e6 : -9999.0; };
        const ProcGpu& proc = procH;
        // コマのデータが揃った時刻・変換が終わった時刻（CPU のコールバック。upload したコマだけ）
        qint64 hsReady = -1, hsConv = -1;
        if (f.upSeq > 0) {
            const HostStamp& h = hostStamps_[f.upSeq % kHostStamps];
            if (h.seq.load() == f.upSeq) { hsReady = h.readyNs.load(); hsConv = h.convNs.load(); }
        }
        qint64 targetV = -1;
        {
            qint64 vb2 = 0; double per2 = 0;
            if (f.releaseNs > 0 && vblankGrid(vb2, per2)) targetV = f.releaseNs + qint64(per2 * 1.5);   // 出してよい時刻は V − 1.5 周期
        }
        *presentLog_ << num(now / 1e6) << ',' << f.frameNo << ',' << step << ','
                     << num(intervalMs) << ',' << num(uploadIvMs) << ','
                     << num(latencyMs) << ',' << overwritten << ',' << (steady_ ? 1 : 0) << ','
                     << num(tickIv) << ',' << num(tickBeg) << ',' << num(decodeMs) << ','
                     << num(emitRecv) << ',' << num(recvUp) << ','
                     << vbIdx << ',' << vbStep << ',' << QString::number(phase, 'f', 4) << ',' << num(refreshMs) << ','
                     << f.paced << ','
                     << swapsSincePresent_ << ',' << num(swapMs) << ',' << num(swapMaxMsSince_) << ','
                     << num(f.releaseNs > 0 && f.syncNs > 0 ? (f.syncNs - f.releaseNs) / 1e6 : -1.0) << ','
                     << f.pendWaits << ',' << f.dropped << ',' << lastGridSrc_ << ','
                     << num(f.upWaitMs) << ',' << num(f.upMapMs) << ',' << num(f.upFboMs) << ',' << num(f.upTotalMs) << ','
                     << num(kickMaxMs_) << ',' << num(kickSumMs_) << ',' << num(swapToGuiMaxMs_) << ','
                     << missCls << ',' << num(diagTargetFps_) << ',' << num(diagCapFps_) << ',' << (diagOver_ ? 1 : 0) << ','
                     << num(gpuSpan(proc.cpuStartNs, proc.gpuStartNs)) << ',' << num(gpuSpan(proc.gpuStartNs, proc.gpuEndNs)) << ','
                     << num(gpuSpan(proc.gpuEndNs, f.syncNs)) << ',' << num(gpuSpan(proc.gpuEndNs, targetV)) << ','
                     << num(gpuSpan(rg.cpuBeginNs, rg.gpuStartNs)) << ',' << num(gpuSpan(rg.gpuStartNs, rg.gpuEndNs)) << ','
                     << num(gpuSpan(rg.gpuEndNs, targetV)) << ','
                     << num(gpuSpan(f.emitNs, hsReady)) << ',' << num(gpuSpan(hsReady, hsConv)) << ','
                     << num(gpuSpan(hsReady, targetV)) << ',' << (interopNonBlocking_ ? 1 : 0) << ','
                     << num(proc.histGpuMs) << ','
                     << displayPrio_ << ',' << notReadyHolds_.exchange(0) << ',' << num(readyLatencyMs()) << ',' << num(gpuWorkMs()) << ','
                     << num(readySpanMs()) << ',' << (hasDisplayFeedback() ? 1 : 0) << ','
                     << num(span(presented_.syncNs, f.uploadNs)) << '\n';   // 裏が空いてから upload を始めるまで（GUI スレッドの待ち）
        if (++presentLogLines_ % 120 == 0) presentLog_->flush();
        prevTickNs_    = f.tickNs;
        prevVblankIdx_ = vbIdx;
    }

    swapsSincePresent_ = 0;
    kickMaxMs_ = kickSumMs_ = 0;
    swapToGuiMaxMs_ = 0;
    swapMaxMsSince_    = -1;
    emit framePresented(now, missCls, presSwapMax, presGuiLag);   // 受け手は Queued で受けること（描画の途中で QML を動かさない）
    presented_        = painted;
    lastPresentNs_    = now;
    lastPresentFrame_ = painted.frameNo;
    overwrittenSince_ = 0;
}

// 実際の vblank の格子（DwmGetCompositionTimingInfo の qpcVBlank と周期。周期が 3〜50ms から外れる値は捨てる）
bool VideoEngine::vblankGrid(qint64& vbNs, double& perNs) const
{
    // ウィンドウがあるモニターの vblank（VblankClock）。メインと違うリフレッシュのモニターでも正しい
    if (VblankClock::instance().grid(vbNs, perNs)) {
        lastGridSrc_ = 1; logGridChange(1, perNs);
        return true;
    }
    lastGridSrc_ = -1;
#ifdef Q_OS_WIN
    static const LARGE_INTEGER freq = [] { LARGE_INTEGER f; QueryPerformanceFrequency(&f); return f; }();
    if (freq.QuadPart <= 0) return false;
    DWM_TIMING_INFO ti{};
    ti.cbSize = sizeof(ti);
    if (FAILED(DwmGetCompositionTimingInfo(nullptr, &ti)) || ti.qpcRefreshPeriod == 0 || ti.qpcVBlank == 0) return false;
    const long long fq = freq.QuadPart;
    const ULONGLONG q  = ti.qpcVBlank;   // MSVC の steady_clock（mono_now_ns）と同じ換算
    vbNs  = qint64((long long)(q / fq) * 1000000000LL + (long long)(q % fq) * 1000000000LL / fq);
    perNs = double(ti.qpcRefreshPeriod) * 1e9 / double(fq);
    const bool ok = perNs >= 3e6 && perNs <= 50e6;
    if (ok) lastGridSrc_ = 0;
    logGridChange(ok ? 0 : -1, ok ? perNs : 0);
    return ok;
#else
    Q_UNUSED(vbNs); Q_UNUSED(perNs);
    return false;
#endif
}

// vblank の格子の出どころか周期が変わったらログに出す（モニターの移動・リフレッシュの変更・VblankClock が測れなくなった）
void VideoEngine::logGridChange(int src, double perNs) const
{
    if (src == loggedGridSrc_ && (perNs <= 0 || std::abs(perNs - loggedGridPer_) < loggedGridPer_ * 0.02)) return;
    loggedGridSrc_ = src;
    loggedGridPer_ = perNs;
    RENDER_LOG << QString("[VideoEngine] vblank の時刻: %1、周期 %2ms（%3Hz）")
                          .arg(src == 1 ? "ウィンドウのモニター（VblankClock）" : src == 0 ? "DWM（メインのモニター）" : "取れない")
                          .arg(perNs / 1e6, 0, 'f', 3).arg(perNs > 0 ? 1e9 / perNs : 0.0, 0, 'f', 2);
}

// ==============================================================
// 前のコマ・前のファイルの GL の片付け（2 回描いた後に消す）
// ==============================================================

// 描画が貼っているかもしれないテクスチャは、表から外れて描画を 2 回過ぎてから消す（RENDER_CORE.md 6.3）
void VideoEngine::retireGl(GLuint tex, GLuint fb, qint64 bytes)
{
    if (fb) glDeleteFramebuffers(1, &fb);   // FBO はコンテキスト間で共有されない（描画は使わない）
    if (tex) {
        retiredGl_.push_back({tex, 0, renderGen_.load(), bytes});
        retiredBytes_ += bytes;   // 組の数を決めるとき、空きメモリに足して数える（decideRingSize）
    }
}

void VideoEngine::collectRetiredGl()
{
    if (retiredGl_.empty()) return;
    const quint64 gen = renderGen_.load();
    std::vector<unsigned> del;
    qint64 delBytes = 0;
    for (size_t i = 0; i < retiredGl_.size();) {
        const GLuint t = retiredGl_[i].tex;
        const bool inFront = t == front_.tex;
        if (!inFront && gen >= retiredGl_[i].gen + 2) {
            del.push_back(t);
            delBytes += retiredGl_[i].bytes;
            retiredGl_[i] = retiredGl_.back();
            retiredGl_.pop_back();
        } else {
            ++i;
        }
    }
    if (del.empty()) return;
    // 組は表示の大きさなので、この文脈でそのまま消す
    const qint64 t0 = mono_now_ns();
    glDeleteTextures(GLsizei(del.size()), del.data());
    retiredBytes_ -= delBytes;
    if (releasing_) {
        releaseFreedBytes_ += delBytes;
        releaseDeleteMs_ += (mono_now_ns() - t0) / 1e6;
    }
}

// ==============================================================
// フィルタの設定
// ==============================================================

void VideoEngine::setFilterKernel(bool gaussian, int size, const std::vector<float>& coeffs)
{
    FilterTaps& d = gaussian ? gaussKernel_ : avgKernel_;
    const int n = std::clamp(size | 1, 1, 9);
    if ((int)coeffs.size() < n * n) return;
    d.size = n;
    std::fill(std::begin(d.k), std::end(d.k), 0.0f);
    std::copy(coeffs.begin(), coeffs.begin() + n * n, d.k);
    kernel_change_flag = true;
}

// ==============================================================
// スポイト（描いたコマごとに 1 画素を CUDA の非同期コピーで読む。CPU は待たない）
// ==============================================================

void VideoEngine::pickCollect()
{
    if (!pickPending_ || !pickEvent_) return;
    if (cudaEventQuery(pickEvent_) != cudaSuccess) return;   // まだ（待たない）
    pickPending_ = false;
    if (pickX_ < 0) return;                                   // 途中で停止された
    QVariantMap m;
    m["frame"] = pickReqFrame_;
    m["x"] = pickReqX_;  m["y"] = pickReqY_;
    if (pickReqRgba16_) {
        // 10bit 経路: RGBA16 を 10bit（0..1023）に直して返す
        const uint16_t* p = reinterpret_cast<const uint16_t*>(h_pick_);
        auto to10 = [](uint16_t v) { return int((v * 1023u + 32767u) / 65535u); };
        m["r"]  = to10(p[0]); m["g"]  = to10(p[1]); m["b"]  = to10(p[2]);
        m["r0"] = to10(p[4]); m["g0"] = to10(p[5]); m["b0"] = to10(p[6]);
        m["bits"] = 10;
    } else {
        m["r"]  = h_pick_[0]; m["g"]  = h_pick_[1]; m["b"]  = h_pick_[2];
        m["r0"] = h_pick_[4]; m["g0"] = h_pick_[5]; m["b0"] = h_pick_[6];
        m["bits"] = 8;
    }
    pickResult_ = m;
    emit pickUpdated();     // 表示もフレームごとに更新する
}

void VideoEngine::pickIssue(int frameNo)
{
    pickCollect();
    const int x = pickX_, y = pickY_;
    if (pickPending_ || x < 0 || y < 0 || x >= width_ || y >= height_ || !frames_.valid()) return;

    if (!h_pick_) {
        if (!CUDA_OK(cudaHostAlloc((void**)&h_pick_, 16, cudaHostAllocDefault))) { h_pick_ = nullptr; return; }
        if (!CUDA_OK(cudaEventCreateWithFlags(&pickEvent_, cudaEventDisableTiming))) {
            cudaFreeHost(h_pick_);
            h_pick_ = nullptr;
            pickEvent_ = nullptr;
            return;
        }
    }

    // 補正後（処理後）と補正前（入力）。どちらも上の行が 0 行目。1 画素は RGBA8 で 4、RGBA16 で 8 バイト
    const size_t bpp = rgba16_ ? 8 : 4;
    // どれかが失敗したら今回は拾わない（印が古いまま読むと前の値になる）
    const bool ok = CUDA_OK(cudaMemcpy2DFromArrayAsync(h_pick_ + 0,   bpp, procPlane().array, size_t(x) * bpp, size_t(y), bpp, 1,
                                                       cudaMemcpyDeviceToHost, interop_stream))
                 && CUDA_OK(cudaMemcpy2DFromArrayAsync(h_pick_ + bpp, bpp, frames_.in().array, size_t(x) * bpp, size_t(y), bpp, 1,
                                                       cudaMemcpyDeviceToHost, interop_stream))
                 && CUDA_OK(cudaEventRecord(pickEvent_, interop_stream));
    pickReqRgba16_ = rgba16_;
    pickPending_  = ok;
    pickReqX_     = x;
    pickReqY_     = y;
    pickReqFrame_ = frameNo;
}

QVariantMap VideoEngine::pickResult()
{
    pickCollect();
    return pickX_ < 0 ? QVariantMap() : pickResult_;
}

// ==============================================================
// 画像保存
// ==============================================================

// 画像保存の形式（GLWidget の同名関数と同じ）
static gpuimg::EncodeParams makeScreenshotParams(QString& ext)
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

// 画像保存用のバッファ（全解像度。保存の圧縮はこれを読む）
void VideoEngine::initCudaScreenshot(int width, int height)
{
    waitScreenshotSaved();

    if (d_cudaScreenshot) { cudaFree(d_cudaScreenshot); d_cudaScreenshot = nullptr; }

    // 1 画素 4 バイト（RGBA8）。10bit 経路は PNG / TIFF を 16bit で保存するので 8 バイト（RGBA16）
    cudaError_t err = cudaMallocPitch(&d_cudaScreenshot, &d_cudaScreenshotPitch, width * (rgba16_ ? 8 : 4), height);
    if (err != cudaSuccess) {
        qWarning() << "cudaMallocPitch error:" << cudaGetErrorString(err);
        d_cudaScreenshot = nullptr;
        d_cudaScreenshotPitch = 0;
    }

    if (screenshotStream) {
        cudaStreamSynchronize(screenshotStream);
        cudaStreamDestroy(screenshotStream);
        screenshotStream = nullptr;
    }
    err = cudaStreamCreateWithFlags(&screenshotStream, cudaStreamNonBlocking);
    if (err != cudaSuccess) {
        qWarning() << "cudaStreamCreateWithFlags error:" << cudaGetErrorString(err);
        screenshotStream = nullptr;
    }
}

void VideoEngine::waitScreenshotSaved()
{
    while (screenshotSaving.load())
        QThread::msleep(1);
}

void VideoEngine::doScreenshot(const VideoFrame& Frame)
{
    bool idle = false;
    if (!screenshotSaving.compare_exchange_strong(idle, true)) {
        qDebug() << "前のキャプチャを保存中のため今回は見送り";
        return;
    }

    // 保存を開始できなかった経路でも必ず screenshot_finished を出す
    auto abortScreenshot = [this](const char* why) {
        qWarning() << "スクリーンショット中止:" << why;
        screenshotSaving.store(false);
        emit screenshot_finished();
    };

    if (!screenshotEncoder) {
        try {
            screenshotEncoder = std::make_unique<gpuimg::Encoder>();
        } catch (const std::exception& e) {
            qWarning() << "gpuimg::Encoder 作成失敗:" << e.what();
        }
    }

    if (!d_cudaScreenshot || !frames_.valid() || !screenshotStream || !screenshotEncoder || !screenshot_event) {
        abortScreenshot("未初期化");
        return;
    }

    // 保存形式を先に決める。10bit 経路の PNG / TIFF は screenshot_depth が "16" なら 16bit、それ以外は 8bit
    QString ext;
    gpuimg::EncodeParams params = makeScreenshotParams(ext);
    const bool save16 = rgba16_ && (ext == "png" || ext == "tif") && g_AppSettings.screenshot_depth != "8";

    // 全解像度の処理後（上の行が 0 行目）を保存用のバッファへ写す。写すのは変換のストリーム（このコマの処理の後、
    //   次のコマが処理後を書き換える前）。圧縮は保存のストリームで、写し終えた印を待ってから
    const FrameStore::Plane& src = procPlane();
    bool ok = false;
    if (!rgba16_ || save16) {
        // そのままコピー（8bit 経路は RGBA8、10bit 経路の PNG / TIFF は RGBA16）
        ok = CUDA_OK(cudaMemcpy2DFromArrayAsync(d_cudaScreenshot, d_cudaScreenshotPitch, src.array, 0, 0,
                                                static_cast<size_t>(width_) * (save16 ? 8 : 4), height_,
                                                cudaMemcpyDeviceToDevice, interop_stream));
    } else {
        // 10bit 経路で 8bit 保存: RGBA16 を RGBA8 に丸める（screenshot_dither ならディザ）
        ok = CUDA_IMG_Proc->rgba16_to_rgba8_tex(src.tex, static_cast<uint8_t*>(d_cudaScreenshot),
                                                d_cudaScreenshotPitch, width_, height_,
                                                g_AppSettings.screenshot_dither != "off", interop_stream);
    }
    ok = ok && CUDA_OK(cudaEventRecord(screenshot_event, interop_stream))
            && CUDA_OK(cudaStreamWaitEvent(screenshotStream, screenshot_event, 0));
    if (!ok) {
        abortScreenshot(cudaGetErrorString(cudaGetLastError()));
        return;
    }

    QString saveDir = g_AppSettings.saveScreenshot_folder;
    if (saveDir.isEmpty() || !QDir(saveDir).exists())
        saveDir = QDir::homePath();
    const QString baseName = QFileInfo(g_AppSettings.decode_path).completeBaseName();

    params.stream(screenshotStream);  // 上のコピー完了を GPU 側で待ってから圧縮（全解像度の画像は上の行から並ぶので反転しない）
    const QString savePath = QDir(saveDir).filePath(
        QString("screenshot_%1_No.%2.%3").arg(baseName).arg(Frame.FrameNo).arg(ext));

    // pitch は cudaMallocPitch が返した値を使う
    const gpuimg::Image img = save16
        ? gpuimg::Image::rgba16(d_cudaScreenshot, width_, height_, d_cudaScreenshotPitch)
        : gpuimg::Image::rgba8 (d_cudaScreenshot, width_, height_, d_cudaScreenshotPitch);
    gpuimg::Encoder* enc = screenshotEncoder.get();

    QThreadPool::globalInstance()->start(QRunnable::create(
        [this, enc, img, params, savePath]() {
            try {
                gpuimg_stats st = enc->save(savePath.toUtf8().constData(), img, params);
                qDebug() << "screenshot saved:" << savePath << st.seconds << "s";
            } catch (const std::exception& e) {
                qWarning() << "screenshot:" << e.what();
            }
            // emit を先に（store(false) の瞬間にデストラクタが進みうる）
            emit screenshot_finished();
            screenshotSaving.store(false);
        }));
}

// ==============================================================
// エンコード
// ==============================================================

void VideoEngine::encode_mode(int flag)
{
    encode_state = flag;

    if (flag == STATE_ENCODING && save_encoder == nullptr) {
        // save_encode のコンストラクタは VRAM 不足などで例外を投げる
        try {
            // 全解像度の処理後の形式（10bit 経路は RGBA16、上の行が 0 行目）。10bit（P010）で出すかは save_encode が設定から決める
            save_encoder = new save_encode(height_, width_, rgba16_, /*srcTopDown=*/true);
        }
        catch (const std::exception& e) {
            save_encoder = nullptr;
            encode_state = STATE_NOT_ENCODE;
            const QString msg = QString::fromUtf8(e.what());
            qWarning() << "[VideoEngine] save_encode init failed:" << msg;
            emit encode_error(QStringLiteral("開始できません: %1").arg(msg));
        }
        catch (...) {
            save_encoder = nullptr;
            encode_state = STATE_NOT_ENCODE;
            qWarning() << "[VideoEngine] save_encode init failed (unknown exception)";
            emit encode_error(QStringLiteral("開始できません: 不明なエラー"));
        }
    }
}

// 全解像度の処理後をエンコーダへ渡す（texture object は FrameStore が作ったまま持っている）
void VideoEngine::encodeFrame(const VideoFrame& Frame)
{
    if (!frames_.valid()) {
        abortEncode("全解像度の画像の受け渡し", cudaErrorInvalidValue);
        return;
    }
    // このコマの処理の後の印をエンコーダのストリームへ渡す（付けられなければ処理の前を読むので中断する）
    const cudaError_t err = cudaEventRecord(encode_gl_event, interop_stream);
    if (err != cudaSuccess) {
        qWarning() << "cudaEventRecord error:" << cudaGetErrorString(err);
        abortEncode("全解像度の画像の受け渡し（処理の終わりの印）", err);
        return;
    }

    bool finished = false;
    cudaEvent_t convertDone = nullptr;
    // 途中で失敗（ディスクの空き不足・エンコーダのエラー等）していたら、そこで終える
    if (save_encoder != nullptr && !save_encoder->failed() && encode_FrameCount <= (MaxFrame - MinFrame)) {
        save_encoder->encode(Frame, procPlane().tex, encode_gl_event, &convertDone);
        encode_FrameCount++;
    } else {
        finished = true;
    }

    // 変換が読み終えるまで、次のコマの変換・処理（同じ全解像度の画像に書く）を待たせる。
    //   GPU で待てなければ CPU で変換の終わりを待つ
    if (convertDone && !CUDA_OK(cudaStreamWaitEvent(interop_stream, convertDone, 0)))
        CUDA_OK(cudaEventSynchronize(convertDone));

    if (finished) finishEncode();
}

// 終わりの通知はエンコーダを閉じたときの 1 回だけ（エラーの後に「完了」で上書きしないため）
void VideoEngine::finishEncode()
{
    if (!save_encoder) return;
    // close で吐き切りと trailer まで済ませ、結果を見る（空き不足は trailer でも出る）
    const bool ok = save_encoder->close();
    const QString failMsg = ok ? QString() : save_encoder->failMessage();
    delete save_encoder;
    save_encoder = nullptr;
    encode_FrameCount = 0;
    if (ok) emit encode_finished();
    else    emit encode_error(QStringLiteral("中断: %1（ファイルは不完全）").arg(failMsg));
}

void VideoEngine::abortEncode(const char* what, cudaError_t err)
{
    if (!save_encoder) return;   // エンコードしていない（表示だけ）なら今までどおり
    cudaGetLastError();
    save_encoder->abort(QStringLiteral("%1に失敗（%2）").arg(QString::fromUtf8(what), QString::fromUtf8(cudaGetErrorString(err))));
    finishEncode();
}
