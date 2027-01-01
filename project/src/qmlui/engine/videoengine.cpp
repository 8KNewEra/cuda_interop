#include "src/qmlui/engine/videoengine.h"
#include "src/qmlui/diag/gpumemlog.h"

#include <QStringList>
#include <QDebug>
#include <QDir>
#include <QFileInfo>
#include <QFile>
#include <QTextStream>
#include <QQuickWindow>
#include <QCoreApplication>
#include <QEvent>
#include "src/qmlui/present/vblankclock.h"
#include "src/qmlui/present/presenttimeline.h"
#include "src/qmlui/present/d3d11framesync.h"
#include "src/qmlui/diag/guiactivity.h"
#include "src/main/gpuworklog.h"
#include "src/main/renderdebug.h"
#include "src/main/apicheck.h"
#include "cuda_kernels/hdr_color.h"
#include "src/main/vrampolicy.h"
#include <QFloat16>
#ifdef Q_OS_WIN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dwmapi.h>      // DwmGetCompositionTimingInfo（表示の計測。実際の vblank）
#include <dxgi1_2.h>     // 表示用の GPU（メインのモニターのアダプタ）
#endif
#include <cstring>
#include <QThread>
#include <QThreadPool>
#include <QRunnable>
#include <QVariantList>
#include <stdexcept>
#include <cmath>
#include <algorithm>
#include <utility>
#include <thread>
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

    if (save_encoder) {
        delete save_encoder;
        save_encoder = nullptr;
    }
    // CUDA の仕事を終えてから放す（全解像度の画像・組のテクスチャを読み書きしている）
    if (interop_stream) cudaStreamSynchronize(interop_stream);

    perf_.destroy();   // 計測の CUDA のイベント

    // 組（ふつうは PresentHost が detachDisplay で先に消している）
    destroyAllSlots();
    releaseFrameStore();
    releaseScopes();   // ヒストグラムと波形

    if (interop_stream) { cudaStreamDestroy(interop_stream); interop_stream = nullptr; }
    sync_ = nullptr;
    if (pickEvent_) { cudaEventDestroy(pickEvent_); pickEvent_ = nullptr; }
    if (sdrEvent_) { cudaEventDestroy(sdrEvent_); sdrEvent_ = nullptr; }
    if (h_pick_)    { cudaFreeHost(h_pick_);        h_pick_ = nullptr; }
    if (encode_ready_event)  { cudaEventDestroy(encode_ready_event);  encode_ready_event = nullptr; }
    if (screenshot_event) { cudaEventDestroy(screenshot_event); screenshot_event = nullptr; }
    for (HostStamp& h : hostStamps_) {
        for (cudaEvent_t& e : h.histEv) if (e) { cudaEventDestroy(e); e = nullptr; }
        for (cudaEvent_t& e : h.procEv) if (e) { cudaEventDestroy(e); e = nullptr; }
    }
    for (int i = 0; i < kMaxFramesInFlight; i++) {
        if (frameDone[i]) { cudaEventDestroy(frameDone[i]); frameDone[i] = nullptr; }
        frameDoneValid[i] = false;
    }
    delete CUDA_IMG_Proc;
    CUDA_IMG_Proc = nullptr;

    if (s_instance == this) s_instance = nullptr;
}

bool VideoEngine::initialize()
{
    if (initialize_completed_flag) return true;

    // GPU 情報（ini と突き合わせ）と、表示用の GPU（メインのモニターの GPU）の CUDA のデバイス
    queryCudaGPUs();
    selectDisplayGpu();

    // 最初は blocking。consumed 付きのコマが来たら non-blocking へ（setInteropNonBlocking）
    if (!CUDA_OK(cudaStreamCreateWithPriority(&interop_stream, cudaStreamDefault, displayStreamPriority()))
        || !CUDA_OK(cudaEventCreateWithFlags(&encode_ready_event, cudaEventDisableTiming))
        || !CUDA_OK(cudaEventCreateWithFlags(&screenshot_event, cudaEventDisableTiming))
        || !CUDA_OK(cudaMalloc(&d_hist_, std::max(sizeof(HistData), sizeof(HistData10))))) {
        qWarning() << "[VideoEngine] CUDA のストリーム・イベント・ヒストグラムの集計先を作れません";
        return false;
    }

    // 全解像度の画像の置き場（videoengine.h の framesOn_。d3d 以外は速さを比べる用）
    {
        const QString v = qEnvironmentVariable("CUDA_VIEWER_FRAMES").trimmed().toLower();
        if      (v == "d3duav") framesOn_ = FramesOn::D3d11Uav;
        else if (v == "cuda")   framesOn_ = FramesOn::Cuda;
        else {
            if (!v.isEmpty() && v != "d3d") qWarning() << "[VideoEngine] CUDA_VIEWER_FRAMES の値が分からない（d3d / d3duav / cuda）:" << v;
            framesOn_ = FramesOn::D3d11;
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

    // 出してよい時刻を待つコマの保険（vblank の拍が来ないとき、時刻の少し後に sync へ拾わせる）
    releaseTimer_ = new QTimer(this);
    releaseTimer_->setSingleShot(true);
    releaseTimer_->setTimerType(Qt::PreciseTimer);
    connect(releaseTimer_, &QTimer::timeout, this, [this] { GuiActivity::Scope gui("releaseTimer"); if (frameDue()) kickPresent(); });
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

// 表示用の GPU: メインのモニターをつないでいる DXGI のアダプタと同じ LUID の CUDA のデバイス。
//   swapchain・Qt Quick もこのアダプタで作る（displayAdapterLuid）。組のテクスチャと順番のフェンスを共有するので、
//   CUDA・D3D11 のどちらも同じ GPU でなければならない。メインのモニターが NVIDIA 以外の GPU（ノートの内蔵 GPU など）に
//   つながっているときは CUDA のデバイス 0 にする（画面への合成は Windows が GPU 間で写す）。
//   ini の openglEnable（名前は以前の OpenGL の GPU のまま）を、この GPU に付け替える
void VideoEngine::selectDisplayGpu()
{
    int count = 0;
    if (!CUDA_OK(cudaGetDeviceCount(&count)) || count <= 0) {
        qWarning() << "[VideoEngine] CUDA のデバイスが無い";
        return;
    }
    auto cudaDevOfLuid = [count](const LUID& luid) {
        for (int i = 0; i < count; ++i) {
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, i) == cudaSuccess && std::memcmp(prop.luid, &luid, sizeof(LUID)) == 0) return i;
        }
        return -1;
    };

    // メインのモニターの GPU
    int dev = -1;
    QString how;
    IDXGIFactory1* factory = nullptr;
    if (SUCCEEDED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory)))) {
        const HMONITOR primary = MonitorFromPoint(POINT{0, 0}, MONITOR_DEFAULTTOPRIMARY);
        for (UINT a = 0; dev < 0; ++a) {
            IDXGIAdapter1* adapter = nullptr;
            if (factory->EnumAdapters1(a, &adapter) == DXGI_ERROR_NOT_FOUND) break;
            bool hasPrimary = false;
            for (UINT o = 0; !hasPrimary; ++o) {
                IDXGIOutput* out = nullptr;
                if (adapter->EnumOutputs(o, &out) == DXGI_ERROR_NOT_FOUND) break;
                DXGI_OUTPUT_DESC od{};
                hasPrimary = SUCCEEDED(out->GetDesc(&od)) && od.Monitor == primary;
                out->Release();
            }
            DXGI_ADAPTER_DESC1 ad{};
            if (hasPrimary && SUCCEEDED(adapter->GetDesc1(&ad))) {
                dev = cudaDevOfLuid(ad.AdapterLuid);
                how = dev >= 0 ? QStringLiteral("メインのモニターの GPU")
                               : QString("メインのモニターの GPU（%1）は CUDA で使えないので CUDA のデバイス 0")
                                     .arg(QString::fromWCharArray(ad.Description));
            }
            adapter->Release();
        }
        factory->Release();
    }
    if (dev < 0) {
        dev = 0;
        if (how.isEmpty()) how = QStringLiteral("メインのモニターの GPU が分からないので CUDA のデバイス 0");
    }

    cudaDeviceProp prop{};
    if (!CUDA_OK(cudaGetDeviceProperties(&prop, dev))) return;
    std::memcpy(&displayLuid_, prop.luid, sizeof(displayLuid_));

    // 前回 ini で openglEnable だった GPU と違えば、タイルの重みを初期化する
    GPUInfo* chosen = nullptr;
    for (auto& gpu : g_GPUInfo) if (gpu.deviceID == dev) chosen = &gpu;
    bool hasSaved = false, changed = false;
    for (const auto& gpu : g_GPUInfo) {
        if (gpu.openglEnable) { hasSaved = true; changed = &gpu != chosen; break; }
    }
    for (auto& gpu : g_GPUInfo) gpu.openglEnable = false;
    if (chosen) chosen->openglEnable = true;
    if (hasSaved && changed) {
        qDebug() << "[INFO] 表示用の GPU が変わった -> Reset ALL tile_weight = 10";
        for (auto& g : g_GPUInfo) g.tile_weight = 10;
    }
    g_openglDeviceID = dev;
    CUDA_OK(cudaSetDevice(dev));
    RENDER_LOG << QString("[VideoEngine] 表示用の GPU: CUDA のデバイス %1（%2。%3）").arg(dev).arg(QString::fromUtf8(prop.name), how);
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

    // 変換のストリーム: デコーダが枠の使い回しを待つコマ（consumed 付き）なら non-blocking、そうでなければ blocking
    setInteropNonBlocking(Frame.consumed != nullptr);

    // 解像度・処理経路（10bit 以上と HDR の素材は 1 画素 8 バイト、それ以外は RGBA8）の変更に対応する
    canBeHdr_ = canBeHdr(Frame);
    const int want_w = VideoInfo.width  * VideoInfo.width_scale;
    const int want_h = VideoInfo.height * VideoInfo.height_scale;
    const bool want16 = wantsRgba16(Frame);
    const bool wantHdr = wantsHdr(Frame);
    log_ = wantsLog(Frame);
    if (want_w != width_ || want_h != height_ || want16 != rgba16_ || wantHdr != hdr_ || forceInputReinit_) {
        forceInputReinit_ = false;   // ファイルの後始末の後は同じ大きさでも作り直す（どのファイルも同じ手順で始める）
        if (want16 != rgba16_)
            RENDER_LOG << "[VideoEngine] 処理経路:" << (want16 ? "10bit（RGBA16）" : "8bit（RGBA8）");
        if (wantHdr != hdr_)
            RENDER_LOG << "[VideoEngine] HDR 素材:" << (wantHdr ? "RGBA16F で処理する" : "いいえ");
        const bool hdrChanged = wantHdr != hdr_;
        if (wantHdr != hdr_) filter_change_flag = true;   // トーンカーブは SDR 用と HDR 用で別
        rgba16_ = want16;
        hdr_ = wantHdr;
        width_  = want_w;
        height_ = want_h;
        initFrameStore(want_w, want_h);
        frame_valid_ = false;
        ringDecided_ = false;
        if (hdrChanged) emit hdrSourceChanged();   // 受け手は Queued
        // 作り直した画像にこのコマをそのまま書いて描く（捨てると一時停止中に画面が空になる）
    }
    if (!frames_.valid()) return;   // 確保できなかった（理由は FrameStore が出す）
    if (std::exchange(sourceDirty_, false)) peakFrame_ = -1;   // 同じコマでも、明るさを測り直す

    // 組の数はファイルを開いて最初のコマで決める（デコーダの枠などを確保した後の空きメモリで。videoengine_ring.cpp）
    if (!ringDecided_) {
        rebuildRing();
    }

    FrameNo = Frame.FrameNo;

    if (Frame.src_mode == SRC_NV12_TILE) {
        if (Frame.tile_count <= 0 || !Frame.tile_data[0][0]) {
            qWarning() << "入力データがNULLです(NV12 tile)";
            return;
        }
    } else if (Frame.src_mode == SRC_CPU_PLANES) {
        if (!Frame.plane_layout.valid() || !Frame.d_plane[0]) {
            qWarning() << "入力データがNULLです(CPU planes)";
            return;
        }
    } else {
        qWarning() << "[VideoEngine] src_mode が未設定です:" << Frame.src_mode;
        return;
    }

    // 性能 HUD: ここから upload の終わりまでを 1 フレームとして測る（OFF なら何もしない）
    perf_.frameBegin();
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
    const HmdWriteScope hmdScope{ this };
    hmdBeginWrite();
    {
        const SplitSurf& surf = frames_.in().surf;   // 全解像度の入力（作ったまま持っている。面に分かれることがある）

        // NVDEC の出力コピー完了を GPU 側で待つ。待てなければ CPU で揃うのを待つ（揃う前のタイルを読まない）
        if (Frame.decode_ready && !CUDA_OK(cudaStreamWaitEvent(interop_stream, Frame.decode_ready, 0)))
            CUDA_OK(cudaEventSynchronize(Frame.decode_ready));
        // 最後に積んだ描画が GPU で終わるのを待ってから、このコマの解凍・変換・処理を積む（D3D11FrameSync の drawn。
        //   描画と CUDA の仕事を GPU の上で重ねない。RENDER_CORE.md 1.3）
        if (sync_) waitDrawn(sync_->lastDrawn());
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

        // 透明のまま保存する要求: 元の色で変換 → 処理 → 保存へ写してから、この後でいつもの変換をやり直す
        if (shotKeepsAlpha(Frame)) shotWithAlpha(Frame, surf);

        sdrReady_ = false;   // 入力を書き換える（SDR の画像は前のコマのもの）
        perf_.convertBegin(interop_stream);   // 変換カーネルの時間（デコード完了待ちの後から測る）
        if (Frame.src_mode == SRC_NV12_TILE) sourceHasAlpha_ = alphaStored_ = false;
        uploadGraded_ = false;   // 変換が処理後まで書いたら立てる（nvdecTilesToSurface）
        inValid_ = true;
        peakMapped_ = false;
        const bool converted = Frame.src_mode == SRC_NV12_TILE ? nvdecTilesToSurface(Frame, surf) : cpuFrameToSurface(Frame, surf);
        static int convFails = 0;   // 理由は launch_check が出す。ここは何コマ目かだけ（最初の 5 回）
        if (!converted && ++convFails <= 5) qWarning() << "[VideoEngine] 変換に失敗 FrameNo =" << Frame.FrameNo;
        perf_.convertEnd(interop_stream);
        // デコーダへ「このコマのタイルを読み終えた」（リングの枠を使い回してよい）。
        //   印を付けられなければ読み終えるまで待つ（印が古いままだと、デコーダが読み終える前の枠を使い回す）
        if (Frame.consumed && !CUDA_OK(cudaEventRecord(Frame.consumed, interop_stream)))
            CUDA_OK(cudaStreamSynchronize(interop_stream));
        CUDA_OK(cudaLaunchHostFunc(interop_stream, [](void* p) { static_cast<HostStamp*>(p)->convNs.store(mono_now_ns()); }, hs));
        // 処理の時間を測る起点（終わりは renderToBack の procEv[1]）
        for (cudaEvent_t& e : hs->procEv)
            if (!e && !CUDA_OK(cudaEventCreate(&e))) e = nullptr;
        if (hs->procEv[0] && hs->procEv[1]) CUDA_OK(cudaEventRecord(hs->procEv[0], interop_stream));
    }

    frameDoneValid[fdIdx] = CUDA_OK(cudaEventRecord(frameDone[fdIdx], interop_stream));   // 付けられなければ次は待たない
    frameDoneNo = (fdIdx + 1) % kMaxFramesInFlight;

    {
        const qint64 tf = mono_now_ns();
        renderToBack(Frame);
        // renderToBack の中で処理済みのコマに移した後なので、そこへ書き足す（計測。CSV の up_fbo_ms / up_total_ms）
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
    gradeLazy_ = false;
    inValid_ = uploadGraded_ = false;
    sdrReady_ = false;
    bool ok = false;
    const char* where = "";
    switch (framesOn_) {
    case FramesOn::D3d11:
    case FramesOn::D3d11Uav: {
        const bool uav = framesOn_ == FramesOn::D3d11Uav;
        int dev = 0;
        QString err;
        ok = CUDA_OK(cudaGetDevice(&dev)) && d3dPlanes_.create(dev, width, height, rgba16_, uav, &err, hdr_)
             && frames_.adopt(d3dPlanes_.arrays(0), d3dPlanes_.arrays(1), width, height, rgba16_, hdr_);
        if (!ok) {
            qWarning().noquote() << "[VideoEngine] 全解像度の画像を D3D11 のテクスチャに置けない:" << err;
            releaseFrameStore();
        }
        where = uav ? "D3D11 のテクスチャ（UNORDERED_ACCESS）: CUDA_VIEWER_FRAMES=d3duav"
                    : "D3D11 のテクスチャ（RENDER_TARGET）";
        break;
    }
    case FramesOn::Cuda:
        ok = frames_.ensure(width, height, rgba16_, hdr_);
        where = "cudaMallocArray: CUDA_VIEWER_FRAMES=cuda";
        break;
    }
    if (ok) {   // 置き場で速さが変わるので常に出す
        const SplitGrid& g = frames_.grid();
        const QString split = g.split() ? QString("、1 枚を %1×%2 の面に分ける（左上 %3x%4）").arg(g.cols).arg(g.rows).arg(g.pw).arg(g.ph)
                                        : QString();
        qInfo().noquote() << QString("[VideoEngine] 全解像度の画像: %1x%2 %3 = %4 GB（%5%6）")
                              .arg(width).arg(height).arg(hdr_ ? "RGBA16F × 2" : rgba16_ ? "RGBA16 × 2" : "RGBA8 × 2").arg(frames_.bytes() / 1e9, 0, 'f', 2)
                              .arg(QString::fromUtf8(where), split);
    }
}

// 全解像度の画像を放す。呼ぶ側は、読み書きしているストリームの仕事を終えておく
void VideoEngine::releaseFrameStore()
{
    hmdDrop();
    frames_.release();
    d3dPlanes_.release();
}

// NVDEC のタイルを行ごとのカーネル（decode_rows.cuh）に渡す形にする。行ごとに使えるか・詰めたタイルがあるかも返す
static P010Tiles decodeRowsTiles(const VideoFrame& Frame, int cols, bool& aligned, bool& packed)
{
    P010Tiles t = {};
    t.count = Frame.tile_count;
    t.cols  = std::max(1, cols);   // 横のタイル数（tileGrid。2×1 / 2×2 / 4×2 / 4×4）
    t.srcW  = Frame.tile_w;
    t.srcH  = Frame.tile_h;
    t.delta = Frame.packed_delta;
    t.chroma = Frame.chroma;
    aligned = true;
    packed  = false;
    auto a16 = [](const void* p, size_t pitch) { return (reinterpret_cast<uintptr_t>(p) & 15) == 0 && pitch % 16 == 0; };
    for (int i = 0; i < t.count && i < VideoFrame::MAX_TILES; i++) {
        t.y [i] = Frame.tile_data[i][0];  t.yp [i] = Frame.tile_pitch[i][0];
        t.uv[i] = Frame.tile_data[i][1];  t.uvp[i] = Frame.tile_pitch[i][1];
        t.v [i] = Frame.tile_data[i][2];  t.vp [i] = Frame.tile_pitch[i][2];
        t.packed[i] = Frame.tile_packed[i];
        packed  = packed  || Frame.tile_packed[i];
        aligned = aligned && a16(t.y[i], t.yp[i]) && a16(t.uv[i], t.uvp[i]) && (t.chroma != CHROMA_444 || a16(t.v[i], t.vp[i]));
    }
    return t;
}

// NVDEC のタイル → 全解像度の入力（8bit 経路は NV12 → RGBA8、10bit 経路は P010 → RGBA16。タイルの本数によらない）
//   本線は行ごとのカーネル（decode_rows.cuh）。先頭・pitch が 16 の倍数でないときだけ画素ごとの予備
//   （cuvid の出力・cudaMallocPitch の転送先は 16 の倍数なので通常は通らない。詰めたタイルは予備では読めない）
bool VideoEngine::nvdecTilesToSurface(const VideoFrame& Frame, const SplitSurf& surf)
{
    if (!tileCountSupported(Frame.tile_count)) {
        qWarning() << "[VideoEngine] unsupported tile count:" << Frame.tile_count;
        return false;
    }
    bool aligned = false, packed = false;
    const P010Tiles t = decodeRowsTiles(Frame, VideoInfo.width_scale, aligned, packed);
    const YuvCoef c = yuvCoef();
    const bool nv12 = VideoInfo.bitdepth <= 8;
    if (t.chroma != CHROMA_420 && !aligned) {   // 画素ごとの予備は 4:2:0 だけ
        qWarning() << "[VideoEngine]" << chromaName(t.chroma) << "のコマの先頭・pitch が 16 の倍数ではありません";
        return false;
    }
    if (log_) {   // Log（画像補正は、後の処理でかける）
        if (!aligned) {
            qWarning() << "[VideoEngine] Log のコマの先頭・pitch が 16 の倍数ではありません";
            return false;
        }
        LogArgs a;
        if (!logArgs(a)) return false;
        peakMap_ = hdr_ && g_AppSettings.hdr_peak_scene ? CUDA_IMG_Proc->hdr_peak_map(width_, height_) : HdrPeakMap{};
        const bool ok = CUDA_IMG_Proc->decode_tiles_log(surf, t, nv12, width_, height_, c, a, peakMap_, interop_stream);
        peakMapped_ = ok && peakMap_.px;
        return ok;
    }
    if (hdr_) {
        peakMap_ = g_AppSettings.hdr_peak_scene ? CUDA_IMG_Proc->hdr_peak_map(width_, height_) : HdrPeakMap{};
        if (!aligned && packed) {
            qWarning() << "[VideoEngine] 詰めたタイルの先頭・pitch が 16 の倍数ではありません";
            return false;
        }
        if (VideoInfo.color.dovi) {   // Dolby Vision プロファイル 5: コマごとの補正で読む（画像補正は、後の処理でかける）
            if (!aligned) {
                qWarning() << "[VideoEngine] Dolby Vision のコマの先頭・pitch が 16 の倍数ではありません";
                return false;
            }
            const bool ok = CUDA_IMG_Proc->decode_p010_dovi_to_rgba16f(surf, t, width_, height_, Frame.dovi ? *Frame.dovi : doviDefault(), peakMap_, interop_stream);
            peakMapped_ = ok && peakMap_.px;
            return ok;
        }
        if (aligned && gradesOnUpload()) {
            area_ = writeArea();
            uploadGraded_ = CUDA_IMG_Proc->decode_tiles_to_rgba16f_graded(surf, frames_.proc().surf, area_, t, nv12, width_, height_, c,
                                                                         VideoInfo.color.hdrSource(), gradeArgs_, peakMap_, interop_stream);
            if (uploadGraded_) {
                peakMapped_ = peakMap_.px != nullptr;
                inValid_ = area_.inAll != 0;
                return true;
            }
        }
        const bool ok = CUDA_IMG_Proc->decode_tiles_to_rgba16f(surf, t, nv12, width_, height_, c, VideoInfo.color.hdrSource(), !aligned,
                                                              peakMap_, interop_stream);
        peakMapped_ = ok && peakMap_.px;
        return ok;
    }
    if (aligned && gradesOnUpload()) {
        area_ = writeArea();
        uploadGraded_ = CUDA_IMG_Proc->decode_rows_color(surf, frames_.proc().surf, area_, t, width_, height_, c, rgba16_, colorArgs_, interop_stream);
        if (uploadGraded_) {
            inValid_ = area_.inAll != 0;
            return true;
        }
    }
    if (aligned)
        return rgba16_ ? CUDA_IMG_Proc->decode_rows_p010_to_rgba16(surf, t, width_, height_, c, interop_stream)
                       : CUDA_IMG_Proc->decode_rows_nv12_to_rgba8 (surf, t, width_, height_, c, interop_stream);
    if (packed) {
        qWarning() << "[VideoEngine] 詰めたタイルの先頭・pitch が 16 の倍数ではありません";
        return false;
    }
    return rgba16_ ? CUDA_IMG_Proc->p010_tiles_to_rgba16_surf(surf, t, width_, height_, c, interop_stream)
                   : CUDA_IMG_Proc->nv12_tiles_to_rgba8_surf (surf, t, width_, height_, c, interop_stream);
}

// YUV → RGB の係数（素材の色の行列とレンジ。値のビット数は NVDEC の出力: P010 は 10bit、NV12 は 8bit。docs/DECODE_CORE.md 5.4）
YuvCoef VideoEngine::yuvCoef() const
{
    return VideoInfo.color.yuv(VideoInfo.bitdepth > 8 ? 10 : 8);
}

// この素材を 10bit 経路（1 画素 8 バイト）で処理するか（HDR の素材。NVDEC: bitdepth が 9 以上。CPU デコード: 9bit 以上の成分・浮動小数のプレーン）
bool VideoEngine::wantsRgba16(const VideoFrame& Frame) const
{
    if (wantsHdr(Frame) || wantsLog(Frame)) return true;
    if (Frame.src_mode == SRC_NV12_TILE) return VideoInfo.bitdepth > 8;
    if (Frame.src_mode == SRC_CPU_PLANES) return Frame.plane_layout.wants16();
    return false;
}

// PQ / HLG として読める素材か（ビット数は問わない）。浮動小数（EXR など）と透明度のある画像は読めない
bool VideoEngine::canBeHdr(const VideoFrame& Frame) const
{
    if (Frame.src_mode == SRC_NV12_TILE) return true;
    return Frame.src_mode == SRC_CPU_PLANES && !Frame.plane_layout.is_float && !Frame.plane_layout.hasAlpha();
}

// この素材を HDR（入力 RGBA16F）で処理するか。印か手の指定が PQ / HLG のものだけ。
//   CUDA_VIEWER_HDR=0 なら使わない（以前と同じ = PQ / HLG の値を SDR として出す）
static bool hdrEnabled()
{
    static const bool enabled = qEnvironmentVariable("CUDA_VIEWER_HDR").trimmed() != "0";
    return enabled;
}

bool VideoEngine::wantsHdr(const VideoFrame& Frame) const
{
    return hdrEnabled() && VideoInfo.color.trc != HDR_TRC_NONE && canBeHdr(Frame);
}

bool VideoEngine::wantsLog(const VideoFrame& Frame) const
{
    const SourceColor& c = VideoInfo.color;
    return c.log != LOG_CURVE_NONE && canBeHdr(Frame) && (c.logOut == LOG_OUT_LINEAR || logLut_) && (c.logOut == LOG_OUT_LUT_SDR || hdrEnabled());
}

bool VideoEngine::logArgs(LogArgs& a)
{
    const SourceColor& c = VideoInfo.color;
    a = {};
    a.curve = c.log;
    a.out   = c.logOut;
    a.gain  = c.logGain;
    a.lutFull = g_AppSettings.log_lut_full ? 1 : 0;
    logGamutMatrix(c.logGamut, false, a.toBt2020);
    return a.out == LOG_OUT_LINEAR || (logLut_ && CUDA_IMG_Proc->log_lut_table(*logLut_, a, interop_stream));
}

static bool procFast()
{
    static const bool fast = qEnvironmentVariable("CUDA_VIEWER_PROC").trimmed().toLower() == "fast";
    return fast;
}

bool VideoEngine::gradesOnUpload()
{
    updateProcParams();
    // フィルタもあるときは、最初のフィルタが入力を読むときに補正をかける（速さ重視の再生中は、フィルタが表示のときなので変換と一緒）
    if (!procParams_.colorPass() || (procParams_.filterPass() && !fastFilters())) return false;
    if (hdr_) return (!procFast() || encode_state == STATE_ENCODING) && CUDA_IMG_Proc->hdr_grade_args(procParams_, gradeArgs_, interop_stream);
    return CUDA_IMG_Proc->proc_color_args(procParams_, colorArgs_, interop_stream);
}

bool VideoEngine::fastFilters() const
{
    // VR・立体は、表示の大きさの絵が元画像の 1 つの範囲にならないので使わない。HMD は全解像度の処理後を読む
    return g_AppSettings.filter_fast && playing_ && procParams_.filterPass() && encode_state == STATE_NOT_ENCODE && !screenshot_flag && !vr_.on() && !hmdOn_;
}

bool VideoEngine::wantsInput() const
{
    const AppSettings& g = g_AppSettings;
    return g.compareEnabled || g.eyedropperEnabled || (g.seamEnabled && g.seam_highlight);
}

WriteArea VideoEngine::writeArea()
{
    WriteArea a;
    areaCompareDir_ = -1;
    a.inAll = std::exchange(keepAllInput_, false) ? 1 : 0;
    if (vr_.on() && wantsInput()) a.inAll = 1;   // VR・立体: 画面と元画像の並びが違うので、補正前・補正後とも全部書く
    if (a.inAll || encode_state == STATE_ENCODING) return a;   // 書き出し: 画面には出さないので、補正後だけ
    const AppSettings& g = g_AppSettings;
    if (g.compareEnabled) {
        // 境目より前が補正前、後ろが補正後。両側に余裕を取る（kCompareMargin）
        constexpr float kMargin = float(kCompareMargin);
        areaCompareDir_ = std::clamp(g.compare_dir, 0, 1);
        areaComparePos_ = std::clamp(g.compare_pos10, 0, 1000) / 1000.0f;
        const QSize disp = displaySize();
        const float W = float(disp.width()), H = float(disp.height());
        auto rect = [&](float dx0, float dy0, float dx1, float dy1, int& x0, int& y0, int& x1, int& y1) {   // 画面の範囲 → 元画像の範囲
            float ax, ay, bx, by;
            turnToSource(turn_, float(width_), float(height_), dx0, dy0, ax, ay);
            turnToSource(turn_, float(width_), float(height_), dx1, dy1, bx, by);
            x0 = int(std::floor(std::min(ax, bx))); x1 = int(std::ceil(std::max(ax, bx)));
            y0 = int(std::floor(std::min(ay, by))); y1 = int(std::ceil(std::max(ay, by)));
        };
        const bool lr = areaCompareDir_ == 0;
        const float cut = areaComparePos_ * (lr ? W : H);
        rect(0, 0, lr ? cut + kMargin : W, lr ? H : cut + kMargin, a.inX0, a.inY0, a.inX1, a.inY1);
        // 補正後を画面のほかの所でも使うとき（ヒストグラム・波形・スポイト・画像保存・HMD）は全部書く
        if (!hmdOn_ && !g.histgram_flag && !g.wave_flag && !g.eyedropperEnabled && !screenshot_flag) {
            a.outAll = 0;
            rect(lr ? cut - kMargin : 0, lr ? 0 : cut - kMargin, W, H, a.outX0, a.outY0, a.outX1, a.outY1);
        }
    }
    if (g.seamEnabled && g.seam_highlight) {
        const int cols = std::max(1, VideoInfo.width_scale), rows = std::max(1, VideoInfo.height_scale);
        if (cols > 1) a.tileW = width_ / cols;
        if (rows > 1) a.tileH = height_ / rows;
    }
    if (g.eyedropperEnabled) screenToSource(pickX_, pickY_, a.pickX, a.pickY);   // 要求が無い（-1）・映像の外なら書き換えない
    return a;
}

float VideoEngine::hdrPeak() const { return VideoInfo.color.peakNit / kHdrWhiteNit; }

float VideoEngine::hdrProcPeak()
{
    const float src = hdrPeak();
    if (procIsInput_ && !gradeLazy_) return src;
    HdrGradeArgs a = procParams_.hdrGrade();
    const float* curve = std::exchange(a.curve, nullptr);   // 表の中身は curveSerial で比べる
    if (src != peakSrc_ || procParams_.curveSerial != peakCurve_ || memcmp(&a, &peakKey_, sizeof(a)) != 0) {
        peakKey_ = a;
        peakCurve_ = procParams_.curveSerial;
        peakSrc_ = src;
        a.curve = curve;
        peakProc_ = hdrGradePeak(src, a);
    }
    return peakProc_;
}

// 場面ごとの明るさ（hdr_peak.h。docs/RENDER_CORE.md 1.6）。まだ測っていないコマなら、ここで測る（圧縮する最初のカーネルの前に 1 回）
const float* VideoEngine::scenePeaks()
{
    if (!hdr_ || !g_AppSettings.hdr_peak_scene || !frames_.valid()) return nullptr;
    if (peakDue_) {
        peakDue_ = false;
        HdrPeakSource s = {};
        s.in = frames_.in().tex;
        s.map = peakMapped_ ? peakMap_ : hdrPeakMapFor(width_, height_);   // 変換が点を集めていれば、そちらを数える
        s.gradeOn = procParams_.colorPass() && (!procIsInput_ || gradeLazy_) ? 1 : 0;
        HdrGradeArgs g = {};
        // 補正の表は、このコマを補正したときと同じもの（変わっていなければ送り直さない）
        peakOk_ = (peakMapped_ || inValid_) && (!s.gradeOn || CUDA_IMG_Proc->hdr_grade_args(procParams_, g, interop_stream))
               && CUDA_IMG_Proc->hdr_peak_measure(s, peakStep_, g, interop_stream);
        if (!peakOk_) peakFrame_ = -1;   // このコマは動画全体の最大で圧縮する（理由は launch_check が出す）
    }
    return peakOk_ ? CUDA_IMG_Proc->hdr_peaks() : nullptr;
}

// このコマを測り直すか決める（処理の前に。測るのは scenePeaks が最初に呼ばれたとき）
//   同じコマで補正も同じなら、前の値のまま（一時停止中の描き直し・画像保存で明るさが変わらない）
void VideoEngine::planScenePeak(int frameNo)
{
    if (!hdr_ || !g_AppSettings.hdr_peak_scene) { peakFrame_ = -1; peakDue_ = false; return; }
    HdrGradeArgs a = procParams_.hdrGrade();
    a.curve = nullptr;                    // 表の中身は curveSerial で比べる
    const bool on = procParams_.colorPass();
    if (peakFrame_ == frameNo && peakOk_ && on == scenePass_
        && (!on || (procParams_.curveSerial == sceneCurve_ && memcmp(&a, &sceneKey_, sizeof(a)) == 0))) return;
    const bool encoding = encode_state == STATE_ENCODING;
    const double fps = VideoInfo.fps > 0 ? VideoInfo.fps : 60.0;
    peakStep_.dt = float(std::abs(frameNo - peakFrame_) / fps);   // 逆再生も同じ
    peakStep_.downSec = g_AppSettings.hdr_peak_down10 / 10.0f;
    // 止まっているとき・つながっていないコマは、すぐ合わせる
    peakStep_.reset = (!playing_ && !encoding) || (encoding && encode_FrameCount == 0) || peakFrame_ < 0 || peakDue_ /* 前のコマを測っていない */
                  || peakStep_.dt > 0.5f ? 1 : 0;
    peakFrame_ = frameNo;
    sceneKey_ = a;
    sceneCurve_ = procParams_.curveSerial;
    scenePass_ = on;
    peakDue_ = true;
}

// HDR 素材: 処理後（RGBA16F）→ SDR の画像（RGBA16）。画像保存と SDR での書き出しの前に呼ぶ
//   画像は要るときに確保する。確保の前に空きを測る（WDDM は足りなくても確保を失敗させない: vrampolicy.h）
bool VideoEngine::ensureSdr()
{
    if (!hdr_ || sdrReady_) return true;
    sdrShortage_.clear();
    if (!frames_.valid()) return false;
    size_t freeB = 0, totalB = 0;
    if (!frames_.hasSdr() && CUDA_OK(cudaMemGetInfo(&freeB, &totalB)) && double(frames_.planeBytes()) > double(freeB) - vramKeepBytes(totalB)) {
        sdrShortage_ = vramNeedText(double(frames_.planeBytes()) + vramKeepBytes(totalB), double(freeB), double(totalB));
        qWarning().noquote() << "[VideoEngine] SDR に直すための VRAM が足りない（" + sdrShortage_ + "）";
        return false;
    }
    sdrReady_ = frames_.ensureSdr()
             && CUDA_IMG_Proc->hdr_to_sdr16(procPlane().tex, frames_.sdr().surf, width_, height_, hdrProcPeak(), scenePeaks(), grade(), hdrLook(), interop_stream);
    markSdrUsed();   // 書く仕事が終わるまで放さない（読む側は、読む仕事を積んだ後にもう一度付ける）
    return sdrReady_;
}

void VideoEngine::markSdrUsed()
{
    if (!frames_.hasSdr()) return;
    if (!sdrEvent_ && !CUDA_OK(cudaEventCreateWithFlags(&sdrEvent_, cudaEventDisableTiming))) { sdrEvent_ = nullptr; return; }
    CUDA_OK(cudaEventRecord(sdrEvent_, interop_stream));
}

void VideoEngine::trimSdr()
{
    if (!frames_.hasSdr() || encode_state == STATE_ENCODING || save_encoder) return;
    if (!sdrEvent_ || cudaEventQuery(sdrEvent_) != cudaSuccess) return;   // まだ読んでいる（次のコマでもう一度見る）
    frames_.releaseSdr();
    sdrReady_ = false;
}

// CPU デコードのプレーン → 全解像度の入力（画素形式によらない 1 本。読み方は Frame.plane_layout。docs/DECODE_CORE.md 4.1）
//   YUV（と整数の GRAY）の係数は値のビット数で作る（8bit の SDR は RGBA8 の式、9bit 以上と HDR は RGBA16 の式。以前の 6 形式は同じ値）
bool VideoEngine::cpuFrameToSurface(const VideoFrame& Frame, const SplitSurf& surf, bool keepAlpha)
{
    PlaneLayout L = Frame.plane_layout;
    // 透明な所の背景（設定。表示・保存・書き出しのどれも、ここで重ねた画像を使う）
    sourceHasAlpha_ = L.hasAlpha();
    alphaBgUsed_    = g_AppSettings.alpha_bg;
    L.alpha_bg      = sourceHasAlpha_ ? alphaBgUsed_ : ALPHA_BG_IGNORE;
    if (keepAlpha && sourceHasAlpha_) L.alpha_bg = ALPHA_BG_KEEP;
    alphaStored_    = L.alpha_bg == ALPHA_BG_CHECKER || L.alpha_bg == ALPHA_BG_KEEP;
    const YuvCoef c = VideoInfo.color.yuv(L.usesYuvMath() ? L.c[0].depth : 8);
    PlanePtrs src;
    for (int i = 0; i < 3; i++) {
        src.p[i]     = Frame.d_plane[i];
        src.pitch[i] = Frame.plane_pitch[i];
    }
    if (log_) {
        LogArgs a;
        return logArgs(a) && CUDA_IMG_Proc->cpu_frame_log(surf, src, L, width_, height_, c, a, interop_stream);
    }
    if (hdr_) return CUDA_IMG_Proc->cpu_frame_to_surf_hdr(surf, src, L, width_, height_, c, VideoInfo.color.hdrSource(), interop_stream);
    return CUDA_IMG_Proc->cpu_frame_to_surf(surf, src, L, width_, height_, c, rgba16_, interop_stream);
}

// ==============================================================
// 処理（renderToBack: 画像処理をして裏の組に書く）
// ==============================================================

void VideoEngine::renderToBack(const VideoFrame& Frame)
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
    hmd_.nextDueNs = std::exchange(nextDueNs_, 0);

    // 書く組を用意する（裏 → 空き → 作る → 一番古い処理済みを上書き。videoengine_ring.cpp）。
    //   描画がこの組（前の表）を読み終えるのは、書く直前に GPU で待つ（renderDisplay）
    if (!acquireBack()) return;

    // 計測（CSV の proc_*）: このコマの処理を積み始めた時刻（upload したコマだけ）
    HostStamp* hs = curUploadSeq_ > 0 ? &hostStamps_[curUploadSeq_ % kHostStamps] : nullptr;
    if (hs) hs->procCpuNs = mono_now_ns();

    trimSdr();
    updateProcParams();
    planScenePeak(Frame.FrameNo);
    renderedPeakScene_ = g_AppSettings.hdr_peak_scene;
    renderedLook_ = hdrLook();

    // ---- 処理パス: 全解像度の入力 → 処理後（CUDA。docs/IMG_PROCESS_CORE.md 5）----
    const bool procOk = process();
    hmdPublish();   // この後は、全解像度の画像を読むだけ

    if (screenshot_flag) {
        screenshot_flag = false;
        doScreenshot(Frame);
    }

    if (encode_state == STATE_ENCODING) {
        // 処理をかけられなかったコマを処理前のまま書き出さない（ファイルの中で処理あり・なしが混ざる）
        if (!procOk) {
            const bool lack = !sdrShortage_.isEmpty() || ((!hdr_ || procParams_.filterPass()) && !CUDA_IMG_Proc->proc_vram_shortage().isEmpty());
            abortEncode("画像処理", lack ? cudaErrorMemoryAllocation : cudaErrorUnknown);
            return;
        }
        encodeFrame(Frame);
        return;
    }
    if (encode_state != STATE_NOT_ENCODE) return;

    // ---- 表示モード ----
    // ヒストグラムと波形モニター（全解像度の処理後から。videoengine_scope.cpp）
    histRendered_ = g_AppSettings.histgram_flag;
    if (!histRendered_ && hist_valid_) {
        hist_valid_ = false;
        emit histogramChanged();
    }
    scopesToBack();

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
    rendered_.decodeSeq = Frame.decode_seq;
    rendered_.uploadNs = pendingUploadNs_ >= 0 ? pendingUploadNs_ : mono_now_ns();
    rendered_.releaseOffNs = heartbeat_ ? drawReleaseOffNs_ : -1;
    rendered_.cycleEpoch   = cycleEpoch_;
    rendered_.workEpoch    = workEpoch_;   // 拍の外（ペースなし・一時停止）は 1 コマに要る時間に数えない
    pendingUploadNs_   = -1;
    rendered_.tickNs        = Frame.t_tick_ns;
    rendered_.decodeBeginNs = Frame.t_decode_begin_ns;
    rendered_.emitNs        = Frame.t_emit_ns;
    rendered_.upSeq         = curUploadSeq_;   // upload の時だけ（rerender は 0）
    rendered_.steadySession = steady_ ? steadySession_ : 0;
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

// 処理パスの値: 設定・係数が変わったら作り直す。ON/OFF は毎コマ読む（パスの並びは設定どおり）
void VideoEngine::updateProcParams()
{
    if (filter_change_flag || kernel_change_flag) {
        procParams_.update(g_AppSettings, gaussKernel_, avgKernel_, hdr_);
        procShortNotified_ = false;   // 設定が変わった: まだ足りなければもう一度知らせる（受け手がさらに減らす）
    }
    procParams_.readSwitches(g_AppSettings);
    filter_change_flag = false;
    kernel_change_flag = false;
}

// 処理パス: 全解像度の入力 → 処理後。ON のパスが無ければ処理後を作らず入力をそのまま使う（procIsInput_）
bool VideoEngine::process()
{
    viewFiltered_ = fastFilters();
    if (std::exchange(uploadGraded_, false)) {   // 変換しながら補正した
        procIsInput_ = gradeLazy_ = sdrReady_ = false;
        procShortNotified_ = false;
        sdrShortage_.clear();
        return encodeSdrReady();
    }
    if (hdr_ && (viewFiltered_ || !procParams_.filterPass())) {   // HDR 素材で補正だけ・何もなし（フィルタがあれば下の SDR と同じ流れ）
        procShortNotified_ = false;
        const bool on = procParams_.colorPass();
        bool ok = true;
        gradeLazy_ = false;
        if (on && (!procFast() || encode_state == STATE_ENCODING)) {
            // 変換と一緒にかけられなかった（CPU デコード）・補正前から描き直す（一時停止中）
            perf_.filterCudaBegin(interop_stream);
            ok = CUDA_IMG_Proc->proc_color_hdr(frames_.in().tex, frames_.proc().surf, width_, height_, procParams_, interop_stream);
            perf_.filterCudaEnd(interop_stream);
            procIsInput_ = !ok;              // だめなら、このコマは処理前を出す（理由は launch_check が出す）
        } else {
            procIsInput_ = true;
            ok = !on || CUDA_IMG_Proc->hdr_grade_args(procParams_, gradeArgs_, interop_stream);
            gradeLazy_ = on && ok;           // だめなら同上
        }
        sdrReady_ = false;
        // SDR での書き出しのコマはここで SDR の画像も作る（画像保存は doScreenshot が作る）
        return ok && encodeSdrReady();
    }
    bool ok = true;
    sdrShortage_.clear();
    ProcParams colorOnly;
    if (viewFiltered_) {
        colorOnly = procParams_;
        colorOnly.gaussianOn = colorOnly.sobelOn = colorOnly.averagingOn = false;
    }
    const ProcParams& p = viewFiltered_ ? colorOnly : procParams_;
    if (CUDA_ImageProcess::proc_is_identity(p)) {
        procIsInput_ = true;
        procShortNotified_ = false;
    } else {
        procIsInput_ = gradeLazy_ = sdrReady_ = false;
        perf_.filterCudaBegin(interop_stream);
        ok = CUDA_IMG_Proc->proc_run(frames_.in().image(), frames_.proc().image(), width_, height_, rgba16_, hdr_, p,
                                     interop_stream);
        perf_.filterCudaEnd(interop_stream);
        if (!ok) {
            procIsInput_ = true;   // 処理後は書きかけなので、このコマは処理前を出す
            const QString& lack = CUDA_IMG_Proc->proc_vram_shortage();
            if (!lack.isEmpty()) {
                // VRAM が足りない（何も積んでいない）: 知らせるのは 1 回だけ。毎コマ測り直すので、空けば次のコマからかかる
                if (!procShortNotified_) {
                    procShortNotified_ = true;
                    qWarning().noquote() << "[VideoEngine] 画像処理の作業用の VRAM が足りない（" + lack + "）→ 処理前を出す";
                    emit procVramShortage(lack, CUDA_IMG_Proc->proc_vram_fit_bufs() + 1);
                }
            } else {
                static int fails = 0;   // 理由は CUDA_OK / launch_check が出す
                if (++fails <= 5) qWarning() << "[VideoEngine] CUDA の処理パスに失敗。このコマは処理前を出す";
            }
        } else {
            procShortNotified_ = false;
        }
    }
    return ok && encodeSdrReady();
}

// HDR 素材を SDR で書き出すコマは、SDR の画像もここで作る
bool VideoEngine::encodeSdrReady() { return !hdr_ || encode_state != STATE_ENCODING || encodingKeepsHdr() || ensureSdr(); }

// 一時停止中の再描画（PlayerController::decode_view）。デコーダは止まっている間も、同じコマを再生の刻みごとに送り直してくる
//   （受け渡しのハンドシェイクを回すため。decode_thread::processFrame）。以前はそのたびに描き直していて、一時停止中も
//   リフレッシュの回数だけ処理・表示・Present が走り、表示用 GPU の使用率が再生中と変わらなかった（2026-12）。
//   描き直すのは前に描いたコマから何か変わったときだけ（rerenderNeeded）。映す範囲の変更は redisplay が描き直す。
//   スポイトは描き直さずに読む（全解像度の画像は変わっていない）
void VideoEngine::rerender(const VideoFrame& Frame)
{
    // 裏の組がまだ無い（入れ替えた直後の空の組）ときは renderToBack が作る
    if (!initialize_completed_flag || width_ <= 0 || height_ <= 0 || !frames_.valid()) return;
    trimSdr();
    // 透明な所の背景を変えた: 変換からやり直す（一時停止中・1 枚の画像。コマのプレーンはデコーダが持ったまま）
    //   透明のまま保存するときも（表示用の入力は背景と重ねてあり、元の色が残っていない）
    if (frame_valid_ && sourceHasAlpha_ && (alphaBgUsed_ != g_AppSettings.alpha_bg || shotKeepsAlpha(Frame))
        && Frame.src_mode == SRC_CPU_PLANES && Frame.d_plane[0] && encode_state == STATE_NOT_ENCODE) {
        upload(Frame);
        return;
    }
    // 素材の種類・色の範囲を変えた: 変換からやり直す
    if (sourceDirty_ && encode_state == STATE_NOT_ENCODE) {
        keepAllInput_ = true;
        upload(Frame);
        keepAllInput_ = false;
        return;
    }
    // 補正前を全部は残していないコマ（変換しながら補正した）: 描き直しは、補正前も全部書く形で変換からやり直す
    //   （次からは補正前から描き直せる）。デコーダは止まっている間、同じコマの YUV を残したまま送ってくる（詰めたタイルの解凍前のデータも残っている）
    if (!inValid_ && encode_state == STATE_NOT_ENCODE && (rerenderNeeded(Frame) || wantsInput())) {
        keepAllInput_ = true;
        upload(Frame);
        keepAllInput_ = false;
        return;
    }
    uploadGraded_ = false;   // 前の upload が描けなかったとき（裏の組が空いていない）の残り
    if (!rerenderNeeded(Frame)) {
        if (pickX_ >= 0) pickIssue(Frame.FrameNo);
        return;
    }
    const HmdWriteScope hmdScope{ this };
    hmdBeginWrite();
    renderToBack(Frame);
}

bool VideoEngine::rerenderNeeded(const VideoFrame& Frame) const
{
    return !frame_valid_ || Frame.FrameNo != rendered_.frameNo
        || filter_change_flag || kernel_change_flag || screenshot_flag
        || (hdr_ && renderedPeakScene_ != g_AppSettings.hdr_peak_scene)
        || ((hdr_ || wideSdr()) && !(renderedLook_ == hdrLook()))
        || (viewFiltered_ && !playing_)   // 速さ重視で描いたコマで止まった: 全画素で描き直す
        || g_AppSettings.histgram_flag != histRendered_
        || waveWanted() != waveRendered_ || (waveRendered_ >= 0 && waveSkip_ > 1 && !playing_);   // 後ろ: 飛ばして読んだ波形を、止まったら全部読み直す（交互に集計していたヒストグラムも、ここで同じコマに揃う）
}

void VideoEngine::reset()
{
    sourceHasAlpha_ = alphaStored_ = false;
    frame_valid_ = false;
    peakFrame_ = -1;
    peakDue_ = false;
    sourceDirty_ = false;
    frame_serial_++;
    resetScopes();                        // ヒストグラムと波形
    resetView();                 // 次のファイルの最初のコマは全体を収める
    renderedView_ = view_;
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
    nextDueNs_ = 0;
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

// 変換のストリームのこの後の仕事を、描画 v が GPU で終わるまで待たせる（CPU は待たない）。もう待った値は重ねない
void VideoEngine::waitDrawn(quint64 v)
{
    if (!sync_ || v <= drawnWaited_) return;
    if (sync_->cudaWaitDrawn(v, interop_stream)) {
        drawnWaited_ = v;
        return;
    }
    // 待ちを積めない（CUDA の誤り）: CPU で描画の終わりを待つ（読み終える前の組に書かない）
    static int fails = 0;
    if (++fails <= 5) qWarning() << "[VideoEngine] 描画の終わりを GPU で待てないので CPU で待つ";
    while (!sync_->drawnDone(v)) QThread::yieldCurrentThread();
    drawnWaited_ = v;
}

// 描画の sync（VideoItem::updatePaintNode）から: 表のコマを engine が書き終えるのを描画（D3D11）が GPU で待つ
void VideoEngine::waitFrontWritten()
{
    if (!sync_ || frontWaited_) return;
    sync_->d3dWaitWrote(frontWrote_);
    frontWaited_ = true;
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
    if (pickReqHdr_) {
        // HDR 素材: SDR に圧縮した値を 10bit（0..1023）で返す（ヒストグラムと同じ）
        const qfloat16* p = reinterpret_cast<const qfloat16*>(h_pick_);
        for (int i = 0; i < 2; i++) {
            HdrRgb v = { float(p[i * 4]), float(p[i * 4 + 1]), float(p[i * 4 + 2]) };
            if (i == 0 && pickReqGrade_) v = hdrGrade(v, procParams_.hdrGrade());
            const HdrRgb c = hdrToSdr(v, pickReqScene_ ? reinterpret_cast<const float*>(h_pick_ + 16)[i] : pickReqPeak_[i], hdrLook());
            m[i ? "r0" : "r"] = int(c.r * 1023.0f + 0.5f);
            m[i ? "g0" : "g"] = int(c.g * 1023.0f + 0.5f);
            m[i ? "b0" : "b"] = int(c.b * 1023.0f + 0.5f);
        }
        m["bits"] = 10;
    } else if (pickReqRgba16_) {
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
    int sx, sy;                              // 画面の位置 → デコードしたままの画像の画素
    if (pickPending_ || !frames_.valid() || !screenToSource(x, y, sx, sy)) return;
    if (!inValid_ && (area_.pickX != sx || area_.pickY != sy)) return;   // この画素の補正前を書いていない（次のコマから）

    if (!h_pick_) {
        if (!CUDA_OK(cudaHostAlloc((void**)&h_pick_, 24, cudaHostAllocDefault))) { h_pick_ = nullptr; return; }
        if (!CUDA_OK(cudaEventCreateWithFlags(&pickEvent_, cudaEventDisableTiming))) {
            cudaFreeHost(h_pick_);
            h_pick_ = nullptr;
            pickEvent_ = nullptr;
            return;
        }
    }

    // 補正後（処理後）と補正前（入力）。どちらも上の行が 0 行目。1 画素は RGBA8 で 4、RGBA16・RGBA16F で 8 バイト
    const size_t bpp = rgba16_ ? 8 : 4;
    const float* scene = scenePeaks();
    // どれかが失敗したら今回は拾わない（印が古いまま読むと前の値になる）
    //   面に分かれた画像は、その画素がある面の中の位置から読む（split_image.h）
    const SplitGrid& g = frames_.grid();
    const int pi = g.planeOf(sx, sy);
    const size_t lx = size_t(g.localX(sx)), ly = size_t(g.localY(sy));
    const bool ok = CUDA_OK(cudaMemcpy2DFromArrayAsync(h_pick_ + 0,   bpp, procPlane().array[pi], lx * bpp, ly, bpp, 1,
                                                       cudaMemcpyDeviceToHost, interop_stream))
                 && CUDA_OK(cudaMemcpy2DFromArrayAsync(h_pick_ + bpp, bpp, frames_.in().array[pi], lx * bpp, ly, bpp, 1,
                                                       cudaMemcpyDeviceToHost, interop_stream))
                 // 場面ごとの明るさ（圧縮の基準。÷ 203 nit の float 2 つ）
                 && (!scene || CUDA_OK(cudaMemcpyAsync(h_pick_ + 16, scene, 2 * sizeof(float), cudaMemcpyDeviceToHost, interop_stream)))
                 && CUDA_OK(cudaEventRecord(pickEvent_, interop_stream));
    pickReqScene_  = scene != nullptr;
    pickReqRgba16_ = rgba16_;
    pickReqHdr_    = hdr_;
    if (hdr_) { pickReqPeak_[0] = hdrProcPeak(); pickReqPeak_[1] = hdrPeak(); pickReqGrade_ = gradeLazy_; }
    pickPending_  = ok;
    pickReqX_     = vr_.on() ? sx : x;       // VR・立体は元画像の位置を出す
    pickReqY_     = vr_.on() ? sy : y;
    pickReqFrame_ = frameNo;
}

QVariantMap VideoEngine::pickResult()
{
    pickCollect();
    return pickX_ < 0 ? QVariantMap() : pickResult_;
}

// ==============================================================
// エンコード
// ==============================================================

void VideoEngine::encode_mode(int flag)
{
    encode_state = flag;
    if (flag != STATE_ENCODING) return;

    // 前回のエンコーダが残っていたら使い回さない（使い回すと前回のリング・転送の状態のまま書いて不正アクセスになった）。
    //   通常は始める側・閉じる側が stopEncode で閉じている。残っていたら結果を通知せずに閉じてから作り直す
    if (save_encoder) {
        qWarning() << "[VideoEngine] 前回のエンコーダが閉じられていないので閉じてから作り直す（stopEncode の呼び忘れ）";
        save_encoder->close();
        delete save_encoder;
        save_encoder = nullptr;
        encode_FrameCount = 0;
    }
    lastEncodedNo_ = -1;

    // save_encode のコンストラクタは VRAM 不足などで例外を投げる
    QString error;
    try {
        // 全解像度の処理後の形式（10bit 経路は RGBA16、上の行が 0 行目）。10bit（P010）・HDR のままで出すかは save_encode が設定から決める
        const AppSettings& g = g_AppSettings;
        save_encoder = new save_encode(height_, width_, rgba16_, hdr_, g.colorEnabled || g.rgbEnabled || g.curveEnabled
                                           || g.gaussianfilterEnabled || g.sobelfilterEnabled || g.averagingfilterEnabled, turn_);
        // 見積もり（[encode] VRAM）と比べる実際の使用量
        qInfo().noquote() << "[mem] エンコードの準備の後:" << gpuMemoryText();
        return;
    } catch (const std::exception& e) {
        error = QString::fromUtf8(e.what());
    } catch (...) {
        error = QStringLiteral("不明なエラー");
    }
    save_encoder = nullptr;
    encode_state = STATE_NOT_ENCODE;
    qWarning() << "[VideoEngine] save_encode init failed:" << error;
    emit encode_error(QStringLiteral("開始できません: %1").arg(error));
}

// 全解像度の処理後をエンコーダへ渡す（texture object は FrameStore が作ったまま持っている）
void VideoEngine::encodeFrame(const VideoFrame& Frame)
{
    if (!frames_.valid()) {
        abortEncode("全解像度の画像の受け渡し", cudaErrorInvalidValue);
        return;
    }
    // このコマの処理の後の印をエンコーダのストリームへ渡す（付けられなければ処理の前を読むので中断する）
    const cudaError_t err = cudaEventRecord(encode_ready_event, interop_stream);
    if (err != cudaSuccess) {
        qWarning() << "cudaEventRecord error:" << cudaGetErrorString(err);
        abortEncode("全解像度の画像の受け渡し（処理の終わりの印）", err);
        return;
    }

    bool finished = false;
    cudaEvent_t convertDone = nullptr;
    // 範囲の終わりより前でファイルが終わると、デコーダは前のコマを送り直すか（同じ番号）、範囲の先頭へ戻ったコマを送ってくる
    //   （前の番号）。送り直しは書かず、先頭へ戻ったら終える（以前は先頭のコマを最後に 1 枚書くことがあった。docs/DECODE_CORE.md 3.1）
    //   送り直しは番号ではなく decode_seq で見分ける（2027-01-02。番号は pts から丸めて作るので、コマの間隔が一定でない素材では
    //   別のコマが同じ番号になり、1 コマ落ちていた）。最初の番号のままのときだけは、先頭へ戻ったコマと見分けられないので書かない
    const bool resent  = encode_FrameCount > 0 && (Frame.decode_seq == lastEncodedSeq_
                         || (Frame.FrameNo == lastEncodedNo_ && lastEncodedNo_ == firstEncodedNo_));
    const bool wrapped = encode_FrameCount > 0 && Frame.FrameNo <  lastEncodedNo_;
    if (resent) {
        // 書かない（番号も数えない）
    } else if (!wrapped && save_encoder != nullptr && !save_encoder->failed() && !encodeReachedEnd()) {
        // 途中で失敗（ディスクの空き不足・エンコーダのエラー等）していたら、下の else で終える
        // HDR のままなら処理後（RGBA16F）を、HDR 素材を SDR にするなら SDR の画像を渡す
        save_encoder->encode(Frame, (save_encoder->hdrOut ? procPlane() : sdrPlane()).tex, encode_ready_event, &convertDone);
        if (encode_FrameCount++ == 0) firstEncodedNo_ = Frame.FrameNo;
        lastEncodedNo_  = Frame.FrameNo;
        lastEncodedSeq_ = Frame.decode_seq;
    } else {
        finished = true;
    }

    // 変換が読み終えるまで、次のコマの変換・処理（同じ全解像度の画像に書く）を待たせる。
    //   GPU で待てなければ CPU で変換の終わりを待つ
    if (convertDone && !CUDA_OK(cudaStreamWaitEvent(interop_stream, convertDone, 0)))
        CUDA_OK(cudaEventSynchronize(convertDone));
    markSdrUsed();

    if (finished) stopEncode();
}

// エンコーダを閉じて結果を通知する（完了 / 中断）。通知は閉じたときの 1 回だけ（エラーの後に「完了」で上書きしないため）。
//   エンコーダが無ければ何もしない
void VideoEngine::stopEncode()
{
    if (!save_encoder) return;
    // close で吐き切りと trailer まで済ませ、結果を見る（空き不足は trailer でも出る）
    const bool ok = save_encoder->close();
    const QString failMsg = ok ? QString() : save_encoder->failMessage();
    delete save_encoder;
    save_encoder = nullptr;
    lastEncodeFrames_   = encode_FrameCount;
    lastEncodePosition_ = encodePosition();
    encode_FrameCount = 0;
    lastEncodedNo_ = -1;
    if (ok) emit encode_finished();
    else    emit encode_error(QStringLiteral("中断: %1 · 途中まで保存").arg(failMsg));
}

void VideoEngine::abortEncodeWith(const QString& reason)
{
    if (!save_encoder) return;
    save_encoder->abort(reason);
    stopEncode();
}

void VideoEngine::abortEncode(const char* what, cudaError_t err)
{
    if (!save_encoder) return;   // エンコードしていない（表示だけ）なら今までどおり
    cudaGetLastError();
    save_encoder->abort(QStringLiteral("%1に失敗（%2）").arg(QString::fromUtf8(what), QString::fromUtf8(cudaGetErrorString(err))));
    stopEncode();
}
