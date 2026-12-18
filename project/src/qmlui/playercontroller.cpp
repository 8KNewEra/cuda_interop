#include "src/qmlui/playercontroller.h"
#include "src/main/ffmpeglog.h"
#include "src/qmlui/videoengine.h"
#include "src/qmlui/guiactivity.h"
#include "src/qmlui/gpumemlog.h"
#include "src/main/renderdebug.h"
#include <QStringList>

#include "src/videoprocess/avidecode.h"
#include "src/videoprocess/cpudecode.h"
#include "src/videoprocess/decode_thread.h"
#include "src/videoprocess/nvgpudecode.h"
#include "src/main/fps_thread.h"
#include "src/info/info_thread.h"
#include "src/info/logfile_control.h"
#include "src/qmlui/encodecontroller.h"
#include "src/qmlui/screenshotsettings.h"
#include "src/qmlui/decodesettings.h"
#include "src/qmlui/filterkernel.h"
#include "src/qmlui/tonecurve.h"
#include "src/qmlui/mediaprobe.h"

#include <QCoreApplication>
#include <QFileDialog>
#include <QFileInfo>
#include <QDir>
#include <QDebug>
#include <cmath>
#include <algorithm>
#include <utility>

extern "C" {
#include <libavformat/avformat.h>
#include <libavcodec/avcodec.h>
#include <libavutil/pixdesc.h>
}

namespace {
// 表示の間隔（presentEveryVblanks / notePresentMiss）
constexpr qint64 kLowerWaitMinNs   = 1000000000LL;    // 下げるまで待つ長さ（下げてすぐ上げた後。初めは待たない）
constexpr qint64 kLowerWaitMaxNs   = 16000000000LL;   // 同（最大）
}

// ==============================================================
// 構築・破棄
// ==============================================================

PlayerController::PlayerController(QObject* parent)
    : QObject(parent)
{
    // ini は GPU 情報の突き合わせより先に読む
    logFile = new logfile_control();

    // 高精度シークで目標のコマが来なかった場合（範囲外への指定など）の保険
    seekHoldTimer_.setSingleShot(true);
    // 通常はデコーダの「重い処理の終了」で外す。これは保険（16K の高精度シークは 1 秒を超えることがある）
    seekHoldTimer_.setInterval(10000);
    connect(&seekHoldTimer_, &QTimer::timeout, this, [this] { clearSeekHold(); });

    // 表示のペース: 裏が空かないまま（最小化などで描画が止まっている）待ち続けないための保険
    presentTimer_.setSingleShot(true);
    presentTimer_.setInterval(100);
    connect(&presentTimer_, &QTimer::timeout, this, [this] { tryPresent(true); });
    // リフレッシュより速い再生: データが揃うのを見直す（docs/RENDER_CORE.md 2.3）
    readyPollTimer_.setSingleShot(true);
    readyPollTimer_.setInterval(1);
    readyPollTimer_.setTimerType(Qt::PreciseTimer);
    connect(&readyPollTimer_, &QTimer::timeout, this, [this] { tryPresent(false); });

    // videoInfo / gpus の作り置きを捨てる合図（QML の接続より先に張るので、QML が読む前に進む）
    connect(this, &PlayerController::infoChanged,  this, [this] { ++infoGen_; });
    connect(this, &PlayerController::stateChanged, this, [this] { ++infoGen_; });

    // 性能 HUD: 0.5 秒ごとに集計を QML へ（毎コマ通知すると描画が増えて計測を乱す。RENDER_CORE.md 5）
    perfTimer_.setInterval(500);
    connect(&perfTimer_, &QTimer::timeout, this, [this] {
        // 表示のペースの最中は集計も描画を積んだ直後へ（onDrawIssuedUi）
        if (uiPaced()) { perfDue_ = true; return; }
        collectPerf();
    });

    infoTimer_.setInterval(500);
    connect(&infoTimer_, &QTimer::timeout, this, [this] {
        GuiActivity::Scope gui("infoTimer");
        // エンコード中は動画情報も更新しない（後ろは隠れている）
        if (g_AppSettings.videoInfo_flag && encode_state != STATE_ENCODING) deferUi(UiInfo);
    });
}

// 回復できない GPU のエラー: これ以上 GPU に仕事を積まない（止める）。後始末はしない
//   （壊れたコンテキストでは解放・同期も失敗するので、片付けの途中で待ち続けるおそれがある）。再起動で戻る
void PlayerController::onGpuFault(const QString& what)
{
    if (!gpuFaultText_.isEmpty()) return;
    gpuFaultText_ = what;
    gpuFaultTimer_.stop();
    qWarning().noquote() << "[GpuFault] 回復できない GPU のエラー:" << what << "→ 再生を止め、再起動を促す";
    if (run_decode_thread) {
        setPlayIntent(false);
        emit send_manual_pause();
    }
    // 書き出し中ならキャンセル扱いにする（エンコーダ自身もエラーで止まる。閉じるのは今までの流れ）
    if (encoder_ && encode_state == STATE_ENCODING) encoder_->cancel();
    refuseOnGpuFault();
}

bool PlayerController::refuseOnGpuFault()
{
    if (gpuFaultText_.isEmpty()) return false;
    emit alertRequested(QStringLiteral("error"), tr("GPU エラー"),
                        tr("GPU でエラーが発生しました。アプリを再起動してください。\n\n%1").arg(gpuFaultText_));
    return true;
}

PlayerController::~PlayerController()
{
    stop_decode_thread();
    waitRetiringDecoders();   // 終了時だけは片付けの終わりを待つ（GPU・音声の解放を済ませてから閉じる）
    stop_info_thread();
    infoTimer_.stop();

    delete encoder_;       encoder_ = nullptr;
    delete shotSettings_; shotSettings_ = nullptr;
    delete decodeSettings_; decodeSettings_ = nullptr;
    delete engine_;        engine_ = nullptr;

    // 最後に ini を保存（logfile_control のデストラクタが書く）
    delete logFile;        logFile = nullptr;
}

bool PlayerController::initialize()
{
    engine_ = new VideoEngine();
    if (!engine_->initialize()) {
        qWarning() << "[PlayerController] VideoEngine の初期化に失敗しました";
        return false;
    }

    // Queued にする（encode_mode() は start_encode() の途中から呼ばれる）
    // 画像を保存できなかった（保存は別スレッドでも終わるので Queued）
    connect(engine_, &VideoEngine::screenshotFailed, this, &PlayerController::alertRequested, Qt::QueuedConnection);
    connect(engine_, &VideoEngine::encode_error, this,
            &PlayerController::encode_error_handler, Qt::QueuedConnection);
    connect(engine_, &VideoEngine::histogramChanged, this, &PlayerController::histogramChanged);
    // 画像処理の作業用の VRAM が足りない（処理前を出している。IMG_PROCESS_CORE.md 5）
    connect(engine_, &VideoEngine::procVramShortage, this, &PlayerController::onProcVramShortage, Qt::QueuedConnection);
    // コマが画面に入ったら待たせていた UI の通知を出す（Queued: PresentHost の処理の途中で QML を動かさない）
    connect(engine_, &VideoEngine::framePresented, this,
            [this](qint64 presentNs, int missCls, double swapMaxMs, double guiLagMs) {
                GuiActivity::Scope gui("framePresented");
                // 拍で描いていない（表示のペースの外の描き方）: 描画の直後の知らせ（drawIssued）が来ないので、ここで出す
                if (engine_ && !engine_->heartbeatOn()) onDrawIssuedUi();
                notePresentMiss(missCls, presentNs > 0 ? presentNs : mono_now_ns());
                notePresentedForCap(presentNs, missCls, swapMaxMs, guiLagMs);
            }, Qt::QueuedConnection);
    // 表示のペース: 処理済みのコマが表に入って組が空いた。次のコマを処理しておく
    connect(engine_, &VideoEngine::backFreed, this, [this] { tryPresent(); }, Qt::QueuedConnection);
    connect(engine_, &VideoEngine::ringCompleted, this, &PlayerController::onRingCompleted, Qt::QueuedConnection);
    connect(engine_, &VideoEngine::fileResourcesReleased, this, &PlayerController::onEngineReleased, Qt::QueuedConnection);
    // この vblank の描画を GPU に積み終えた: 処理を始める時刻を待っていたコマを見直す（描画の後に処理を積む。tryPresent）
    connect(engine_, &VideoEngine::vblankDrawIssued, this, [this] { if (plannedGen_ > 0) tryPresent(); }, Qt::QueuedConnection);
    // この拍の描画を積んだ後（upload の後）: UI の定期更新を出す（onDrawIssuedUi）
    connect(engine_, &VideoEngine::drawIssued, this, &PlayerController::onDrawIssuedUi, Qt::QueuedConnection);
    connect(engine_, &VideoEngine::pickUpdated,      this, &PlayerController::pickChanged);

    // フィルタ係数。変わったら次の描画でシェーダへ送る（一時停止中も同じフレームを描き直す）
    mediaInfo_   = new MediaProbe(this);
    gaussKernel_ = new FilterKernel(FilterKernel::Kind::Gaussian, this);
    avgKernel_   = new FilterKernel(FilterKernel::Kind::Box, this);
    auto pushKernel = [this](FilterKernel* k) {
        const QVector<float> e = k->effective();
        engine_->setFilterKernel(k == gaussKernel_, k->size(), std::vector<float>(e.begin(), e.end()));
    };
    connect(gaussKernel_, &FilterKernel::changed, this, [=] { pushKernel(gaussKernel_); noteWorkChanged(); });
    connect(avgKernel_,   &FilterKernel::changed, this, [=] { pushKernel(avgKernel_); noteWorkChanged(); });
    // 画像処理の ON / OFF・ヒストグラムの表示: 1 コマの仕事が変わる（表示の間隔の測り値を取り直す）
    connect(this, &PlayerController::filterChanged,  this, &PlayerController::noteWorkChanged);
    connect(this, &PlayerController::displayChanged, this, &PlayerController::noteWorkChanged);
    pushKernel(gaussKernel_);
    pushKernel(avgKernel_);

    start_info_thread();
    infoTimer_.start();

    // 回復できない GPU のエラーの見張り（1 秒ごと。印は GPU が動き出してから作る: gpufault.h）
    gpuFaultTimer_.setInterval(1000);
    connect(&gpuFaultTimer_, &QTimer::timeout, this, [this] {
        const QString what = gpuFault_.check();
        if (!what.isEmpty()) onGpuFault(what);
    });
    gpuFaultTimer_.start();
    applyPerf();   // 前回 ON で終了していれば HUD の計測を始める

    // エンコード設定（QML 版。GPU 情報が確定してから作る）
    encoder_ = new EncodeController();
    connect(encoder_, &EncodeController::encodeStartRequested,
            this, &PlayerController::start_encode, Qt::QueuedConnection);
    connect(encoder_, &EncodeController::closed,
            this, &PlayerController::finished_encode, Qt::QueuedConnection);

    // 画像保存設定（QML 版。作った時点で ini の値を正規化して g_AppSettings に戻す）
    shotSettings_ = new ScreenshotSettings();

    // デコード設定（マルチ GPU デコード）。「開き直して反映」は今の位置から開き直す
    decodeSettings_ = new DecodeSettings();
    connect(decodeSettings_, &DecodeSettings::reopenRequested,
            this, &PlayerController::reopenForDecodeSettings, Qt::QueuedConnection);

    ready_ = true;
    emit stateChanged();
    return true;
}

// ==============================================================
// ファイルを開く・閉じる（後始末 → 準備 → 再生 の順に進める。docs/DECODE_CORE.md 3.7・3.8）
// ==============================================================

// ドロップを受けるか。拡張子では選ばない（開けるかは中身で決める: probeSource）
bool PlayerController::isSupportedFile(const QUrl& url) const
{
    const QFileInfo fi(url.toLocalFile());
    return url.isLocalFile() && fi.isFile();
}

void PlayerController::openFileDialog()
{
    QString startDir = QFileInfo(g_AppSettings.decode_path).absolutePath();
    if (startDir.isEmpty() || !QDir(startDir).exists())
        startDir = QDir::homePath();

    auto* dlg = new QFileDialog(nullptr);
    dlg->setAttribute(Qt::WA_DeleteOnClose);
    dlg->setWindowTitle(tr("動画ファイルを開く"));
    dlg->setDirectory(startDir);
    dlg->setFileMode(QFileDialog::ExistingFile);
    dlg->setNameFilters({ tr("動画ファイル (*.mp4 *.m4v *.mov *.mkv *.webm *.avi *.mxf *.ts *.m2ts *.mts *.mpg *.mpeg)"),
                          tr("すべてのファイル (*)") });
    connect(dlg, &QFileDialog::fileSelected, this, [this](const QString& filePath) {
        openFile(QUrl::fromLocalFile(filePath));
    });
    dlg->open();
}

void PlayerController::openFile(const QUrl& url)
{
    GuiActivity::Scope gui("openFile");
    if (refuseOnGpuFault()) return;
    const QString filePath = url.isLocalFile() ? url.toLocalFile() : url.toString();
    // 開けないファイルなら、今のファイルは閉じずに理由を出す
    probe_ = probeSource(filePath);
    probePath_ = filePath;
    if (probe_.route == DecodeRoute::None) {
        probePath_.clear();
        emit alertRequested(QStringLiteral("warning"), tr("ファイルを開けません"), probe_.why);
        return;
    }
    qDebug() << "Open file:" << filePath;
    openNs_ = mono_now_ns();
    g_AppSettings.decode_path = filePath;
    closeFile();
    start_decode_thread(filePath);
}

void PlayerController::closeFile()
{
    pendingOpenPath_.clear();   // 片付け待ちで開く予定だったファイルも取りやめる
    if (run_decode_thread) stop_decode_thread();
    // 表示側の後始末（組を全部消す）。デコーダの片付けと並んで進み、両方終わってから次のファイルを開く（tryStartPending）
    if (engine_) {
        engineReleasing_ = true;
        engineReleaseMs_ = -1;
        engineReleaseStartNs_ = mono_now_ns();
        engine_->releaseFileResources();
    }
    FrameNo = 0;
    srcPixel_.clear();
    srcAudio_.clear();
    srcAudioCh_ = 0;
    range_start_ = range_end_ = 0;
    emit frameChanged();
    emit rangeChanged();
    emit stateChanged();
}

// ==============================================================
// 後始末: デコーダと前のファイルの資源を手放す（GUI スレッドは待たない）
// ==============================================================

void PlayerController::stop_decode_thread()
{
    if (!run_decode_thread) return;
    run_decode_thread = false;
    preparing_ = false;
    steady_play_frames_ = 0;
    render_active_ = false;
    perf_.clear();          // 性能 HUD の値は次のファイルへ持ち越さない
    emit perfChanged();
    play_intent_ = false;
    seekHoldTimer_.stop();
    seek_hold_ = false;
    setControlsEnabled(false);

    // 表示のペースの待ち行列は捨てる（デコーダごと止めるので返事は要らない）
    presentTimer_.stop();
    readyPollTimer_.stop();
    presentQueue_.clear();
    syncDecodeSkip();
    nextIdealNs_ = 0;
    lastTargetGen_ = 0; pickAnchorNs_ = 0; plannedGen_ = 0;
    if (engine_) engine_->setHeartbeat(false);
    decodeCapFps_ = 0;          // デコードの上限は次のファイルで取り直す
    capGoodFps_ = 0;
    capTargetDurNs_ = 0;
    capApplied_ = false;
    capBackoffNs_ = 10000000000LL;
    capWinStartNs_ = 0;
    presentLowerWaitNs_ = 0;   // 表示の間隔とその行き来の覚えも次のファイルへ持ち越さない
    presentLoweredAtNs_ = 0;
    presentMissRaised_ = false;
    expandMs_.clear();
    presentEveryN_ = 1;
    if (engine_) engine_->setPlannedPresentInterval(1);

    disconnect(decodestream, nullptr, this, nullptr);
    disconnect(this, nullptr, decodestream, nullptr);

    // 拍（fps_thread）はデコーダの processFrame を呼ぶので、デコーダより先に止める
    stop_fps_thread();

    // 止める合図だけ出し、片付けの終わりは待たない（destroyed で受け取る。DECODE_CORE.md 3.7）
    decodestream->stopProcessing();
    ++retiringDecoders_;
    retireStartNs_ = mono_now_ns();
    deleteFinishedThreads();   // 前に止めたスレッドで、もう終わったものを消す
    retiringThreads_.append(decode__thread);
    connect(decodestream, &QObject::destroyed, this, &PlayerController::onDecoderRetired, Qt::QueuedConnection);
    decode__thread->quit();

    // デコーダは QThread::finished → deleteLater（デコードスレッドの上で消える）、QThread は deleteFinishedThreads で消す
    decodestream = nullptr;
    decode__thread = nullptr;
    emit stateChanged();
}

// 止めたデコーダの片付けが終わった（デコードスレッドの destroyed。GUI スレッドへ Queued で届く）
void PlayerController::onDecoderRetired()
{
    if (retiringDecoders_ > 0) --retiringDecoders_;
    deleteFinishedThreads();
    decoderRetireMs_ = (mono_now_ns() - retireStartNs_) / 1e6;
    tryStartPending();
}

// 止めたデコードスレッドのうち、OS のスレッドまで抜けたものだけ消す（~QThread は抜ける途中のスレッドを待つため）
void PlayerController::deleteFinishedThreads()
{
    retiringThreads_.removeIf([](QThread* t) {
        if (!t->wait(QDeadlineTimer(0))) return false;
        delete t;
        return true;
    });
}

// アプリの終了時: 片付け中のデコーダが終わるのを待つ（QThread::wait は deleteLater によるデストラクタの後に戻る）
void PlayerController::waitRetiringDecoders()
{
    pendingOpenPath_.clear();
    for (QThread* t : std::as_const(retiringThreads_)) {
        t->wait();
        delete t;
    }
    retiringThreads_.clear();
    retiringDecoders_ = 0;
}

// 表示側の後始末が終わった（VideoEngine::fileResourcesReleased）
void PlayerController::onEngineReleased()
{
    // 後始末を続けて頼んだときの前の知らせは使わない（今の後始末が終わっているときだけ）
    if (!engineReleasing_ || !engine_ || engine_->releasingFile()) return;
    engineReleasing_ = false;
    engineReleaseMs_ = (mono_now_ns() - engineReleaseStartNs_) / 1e6;
    tryStartPending();
}

// 前のファイルの後始末 → 新しいファイルの準備 → 再生 を直列にする: 後始末が全部終わってから開く
void PlayerController::tryStartPending()
{
    if (retiringDecoders_ > 0 || engineReleasing_ || pendingOpenPath_.isEmpty()) return;
    RENDER_LOG << QString("[open] 前のファイルの後始末が終わった: 開く指示から %1 ms（デコーダ %2 ms・表示側 %3 ms）")
                              .arg(openNs_ > 0 ? (mono_now_ns() - openNs_) / 1e6 : -1.0, 0, 'f', 1)
                              .arg(decoderRetireMs_, 0, 'f', 1).arg(engineReleaseMs_, 0, 'f', 1);
    logMemory("後始末の後");
    decoderRetireMs_ = engineReleaseMs_ = -1;
    const QString path = std::exchange(pendingOpenPath_, QString());
    start_decode_thread(path);
}

// ==============================================================
// 準備: デコーダを立ち上げ、最初のコマが表示の組に入ってから再生する
// ==============================================================

// 映像の画素形式の概要（"10bit 4:2:0 · PQ" など）。9bit 以上は 10bit 経路（RGBA16）で処理する
static QString describePixel(const AVCodecParameters* par)
{
    const AVPixFmtDescriptor* d = av_pix_fmt_desc_get(static_cast<AVPixelFormat>(par->format));
    if (!d) return {};
    const int depth = d->comp[0].depth;
    QString chroma;
    if (d->flags & AV_PIX_FMT_FLAG_RGB)                       chroma = "RGB";
    else if (d->nb_components <= 2)                           chroma = "モノクロ";
    else if (d->log2_chroma_w == 1 && d->log2_chroma_h == 1)  chroma = "4:2:0";
    else if (d->log2_chroma_w == 1 && d->log2_chroma_h == 0)  chroma = "4:2:2";
    else if (d->log2_chroma_w == 0 && d->log2_chroma_h == 0)  chroma = "4:4:4";
    else if (d->log2_chroma_w == 2 && d->log2_chroma_h == 0)  chroma = "4:1:1";
    QString s = QString("%1bit").arg(depth);
    if (!chroma.isEmpty()) s += " " + chroma;
    if (par->color_trc == AVCOL_TRC_SMPTE2084)      s += " · PQ";
    else if (par->color_trc == AVCOL_TRC_ARIB_STD_B67) s += " · HLG";
    return s;   // 処理・表示の深さは別の行（renderDepth）に出す
}

// 音声の概要: "AAC LC · 48 kHz" など
static QString describeAudio(const AVCodecParameters* par)
{
    const AVCodecDescriptor* cd = avcodec_descriptor_get(par->codec_id);
    QString s = cd ? QString(cd->name).toUpper() : QString("不明");
    if (const char* prof = avcodec_profile_name(par->codec_id, par->profile)) s += " " + QString(prof);
    if (par->sample_rate > 0) s += " · " + QString::number(par->sample_rate / 1000.0, 'g', 4) + " kHz";
    return s;
}

// どのデコーダで開くか（docs/DECODE_CORE.md 3.1）。拡張子・コンテナでは選ばず、映像の中身で決める。
//   ついでに動画情報に出す映像・音声の概要を読む
//   NVDEC   : H.264（4096 以下・8bit）/ HEVC・AV1・VP9（8192 以下・10bit まで）の 4:2:0（変換が NV12 / P010 の前提のため。
//             H.264 の 10bit は Blackwell より前の NVDEC が扱えないので CPU へ）
//   CPU     : 映像 1 本のときだけ。H.264 / HEVC / AV1 の 4:2:0 は cpudecode、それ以外は avidecode（FFmpeg の汎用 CPU デコード）
//   タイル分割（映像 2 本以上）は NVDEC で扱えるものだけ
PlayerController::SourceProbe PlayerController::probeSource(const QString& filename)
{
    FfmpegLog::startNewFile();   // FFmpeg のログの「同じ内容は 1 回」をここから数え直す（開くたびに最初に通る所）
    SourceProbe r;
    const QByteArray path = filename.toUtf8();
    AVFormatContext* fmt = nullptr;
    if (avformat_open_input(&fmt, path.constData(), nullptr, nullptr) < 0) {
        r.why = tr("動画ファイルとして読み込めません。");
        return r;
    }
    if (avformat_find_stream_info(fmt, nullptr) < 0) {
        avformat_close_input(&fmt);
        r.why = tr("動画ファイルとして読み込めません。");
        return r;
    }

    const AVCodecParameters* par = nullptr;
    int videoStreams = 0;
    for (unsigned i = 0; i < fmt->nb_streams; i++) {
        const AVStream* st = fmt->streams[i];
        if (st->codecpar->codec_type != AVMEDIA_TYPE_VIDEO || (st->disposition & AV_DISPOSITION_ATTACHED_PIC)) continue;
        if (!par) par = st->codecpar;
        videoStreams++;
    }
    const int ai = av_find_best_stream(fmt, AVMEDIA_TYPE_AUDIO, -1, -1, nullptr, 0);
    if (ai >= 0) {
        const AVCodecParameters* ap = fmt->streams[ai]->codecpar;
        r.audio   = describeAudio(ap);
        r.audioCh = ap->ch_layout.nb_channels;
    }

    if (!par) {
        avformat_close_input(&fmt);
        r.why = tr("映像が入っていません。");
        return r;
    }
    r.pixel = describePixel(par);

    const AVPixelFormat pf = static_cast<AVPixelFormat>(par->format);
    const AVPixFmtDescriptor* d = av_pix_fmt_desc_get(pf);
    const bool yuv420upTo10 = d && !(d->flags & AV_PIX_FMT_FLAG_RGB) && d->nb_components >= 3
                           && d->log2_chroma_w == 1 && d->log2_chroma_h == 1 && d->comp[0].depth <= 10;
    bool nvdecSize = false;
    switch (par->codec_id) {
    case AV_CODEC_ID_H264: nvdecSize = par->width <= 4096 && par->height <= 4096 && d && d->comp[0].depth <= 8; break;
    case AV_CODEC_ID_HEVC:
    case AV_CODEC_ID_AV1:
    case AV_CODEC_ID_VP9:  nvdecSize = par->width <= 8192 && par->height <= 8192; break;
    default: break;
    }
    const QString what = QString("%1 · %2 · %3x%4").arg(avcodec_get_name(par->codec_id))
                             .arg(d ? d->name : "?").arg(par->width).arg(par->height);

    if (nvdecSize && yuv420upTo10) {
        r.route = DecodeRoute::Nvdec;
    } else if (videoStreams > 1) {
        r.why = tr("タイル分割の動画（映像 %1 本）は NVDEC で扱える形式のみ対応しています。\n"
                   "HEVC / AV1 / VP9: 4:2:0, 10bit 以下, 1 本 8192 以下\n"
                   "H.264: 4:2:0, 8bit, 1 本 4096 以下\n\n"
                   "%2").arg(videoStreams).arg(what);
    } else if ((par->codec_id == AV_CODEC_ID_H264 || par->codec_id == AV_CODEC_ID_HEVC || par->codec_id == AV_CODEC_ID_AV1)
               && (pf == AV_PIX_FMT_YUV420P || pf == AV_PIX_FMT_YUV420P10LE)) {
        r.route = DecodeRoute::CpuCodec;
    } else if (pf == AV_PIX_FMT_NONE || pf == AV_PIX_FMT_UYVY422 || pf == AV_PIX_FMT_YUV420P || pf == AV_PIX_FMT_YUV420P10LE
               || pf == AV_PIX_FMT_YUV422P || pf == AV_PIX_FMT_YUV422P10LE || pf == AV_PIX_FMT_GBRP10LE) {
        r.route = DecodeRoute::CpuGeneric;   // 画素形式は avidecode が読めるもの（NONE は開いてみて決める）
    } else {
        r.why = tr("未対応の画素形式です。\n\n%1").arg(what);
    }
    avformat_close_input(&fmt);
    return r;
}

void PlayerController::start_decode_thread(const QString& filePath)
{
    if (run_decode_thread) return;
    // 前のファイルの後始末（デコーダ・表示側）が全部終わってから開く（tryStartPending が呼び直す）
    if (retiringDecoders_ > 0 || engineReleasing_) {
        pendingOpenPath_ = filePath;
        return;
    }

    // openFile で調べたものがあればそれを使う（開き直しなどは調べ直す）
    const SourceProbe pr = probePath_ == filePath ? probe_ : probeSource(filePath);
    probePath_.clear();
    srcPixel_   = pr.pixel;
    srcAudio_   = pr.audio;
    srcAudioCh_ = pr.audioCh;
    switch (pr.route) {
    case DecodeRoute::Nvdec:      decodestream = new nvgpudecode(filePath); break;
    case DecodeRoute::CpuCodec:   decodestream = new cpudecode(filePath);   break;
    case DecodeRoute::CpuGeneric: decodestream = new avidecode(filePath);   break;
    default:
        emit alertRequested(QStringLiteral("warning"), tr("ファイルを開けません"), pr.why);
        return;
    }

    decode__thread = new QThread;
    decodestream->moveToThread(decode__thread);

    connect(decodestream, &decode_thread::send_decode_image, this, &PlayerController::decode_view, Qt::QueuedConnection);
    // 性能 HUD のデコード時間（デコードスレッドから。OFF の間は PerfMeter が捨てる）
    connect(decodestream, &decode_thread::decode_time_ms, this, [this](double ms) {
        if (engine_) engine_->perf().addDecode(ms);
    }, Qt::QueuedConnection);
    connect(decodestream, &decode_thread::transfer_time_ms, this, [this](double ms, double gbps) {
        if (engine_) engine_->perf().addTransfer(ms, gbps);
    }, Qt::QueuedConnection);
    connect(decodestream, &decode_thread::decode_breakdown, this, [this](QVariantList parts) {
        if (engine_) engine_->perf().addDecodeBreakdown(parts);
    }, Qt::QueuedConnection);
    connect(decodestream, &decode_thread::transfer_expand_parts, this, [this](double f, double x, double i) {
        if (engine_) engine_->perf().addExpandParts(f, x, i);
    }, Qt::QueuedConnection);
    connect(decodestream, &decode_thread::transfer_codec_stats, this, [this](double ratio, double compressMs, double expandMs) {
        if (engine_) engine_->perf().addTransferCodec(ratio, compressMs, expandMs);
        if (expandMs > 0) expandMs_.add(std::min(expandMs, 200.0));   // 表示の間隔を決める（presentEveryVblanks）
    }, Qt::QueuedConnection);
    connect(decodestream, &decode_thread::send_slider_info, this, &PlayerController::init_decodethread_complete);
    connect(decodestream, &decode_thread::heavy_process_signal, this, [this](bool done) {
        setControlsEnabled(done && !preparing_);   // 準備中は操作させない（tryFinishPreparing で戻す）
        // 高精度シークの終了。最後のコマの後に同じスレッドから Queued で届くので、ここで外せば次の番号は着地したコマ
        if (done) clearSeekHold();
    });

    connect(this, &PlayerController::send_manual_resumeplayback, decodestream, &decode_thread::resumePlayback);
    connect(this, &PlayerController::send_manual_pause,          decodestream, &decode_thread::pausePlayback);
    connect(this, &PlayerController::send_manual_reverse,        decodestream, &decode_thread::reversePlayback);
    connect(this, &PlayerController::send_manual_back1frame,     decodestream, &decode_thread::back1frame, Qt::QueuedConnection);
    connect(this, &PlayerController::send_manual_go1frame,       decodestream, &decode_thread::go1frame, Qt::QueuedConnection);
    connect(this, &PlayerController::send_manual_slider,         decodestream, &decode_thread::sliderPlayback);
    connect(this, &PlayerController::send_manual_range_end_slider,   decodestream, &decode_thread::slider_range_end);
    connect(this, &PlayerController::send_manual_range_start_slider, decodestream, &decode_thread::slider_range_start);
    connect(this, &PlayerController::send_manual_high_res_slider,    decodestream, &decode_thread::high_res_sliderPlayback);

    connect(decodestream, &decode_thread::finished, decode__thread, &QThread::quit, Qt::SingleShotConnection);
    connect(decode__thread, &QThread::finished, decodestream, &QObject::deleteLater, Qt::SingleShotConnection);
    // QThread は finished で消さない（デコーダのデストラクタより先に来るので ~QThread が GUI スレッドで待つ）。
    //   本当に終わってから deleteFinishedThreads で消す（DECODE_CORE.md 3.7）

    connect(decodestream, &decode_thread::decode_error, this, [this](const QString& error) {
        // 書き出し中なら、先にエンコーダを中断して閉じる（ここまでのファイルを書き終える。全解像度の画像を手放す前に）。
        //   待ちのループは encode_error（encode_error_handler）で抜ける。以前はファイルだけ閉じて、書き出し中のまま待ち続けた
        if (encode_state == STATE_ENCODING && engine_)
            engine_->abortEncodeWith(error);
        closeFile();
        emit alertRequested(QStringLiteral("error"), tr("デコードエラー"), error);
    }, Qt::SingleShotConnection);

    connect(decode__thread, &QThread::started, this, [this]() {
        run_decode_thread = true;
        emit stateChanged();
        QMetaObject::invokeMethod(decodestream, "startProcessing", Qt::QueuedConnection);
    }, Qt::SingleShotConnection);

    decode__thread->start();
}

void PlayerController::init_decodethread_complete()
{
    range_start_ = 0;
    range_end_   = VideoInfo.max_framesNo;
    emit rangeChanged();
    emit stateChanged();
    emit infoChanged();

    qDebug() << "Framerate:" << VideoInfo.fps << "MaxFrames:" << VideoInfo.max_framesNo;

    // 準備がそろうまで再生しない（DECODE_CORE.md 3.8）。最初のコマを 1 枚だけデコードして止めたまま出す
    preparing_ = true;
    prepFirstFrame_ = prepRing_ = false;
    prepStartNs_ = mono_now_ns();
    prepFirstFrameNs_ = prepRingNs_ = 0;
    setControlsEnabled(false);
    setPlayIntent(false);
    if (reopen_frame_ > 0 && reopen_frame_ <= VideoInfo.max_framesNo) {
        // デコード設定の反映で開き直したときは、元の位置のコマを最初のコマにする
        emit send_manual_pause();
        highResSeek(reopen_frame_);
    } else {
        emit send_manual_go1frame();   // 先頭のコマを 1 枚（デコーダは止まった状態になる）
    }
    reopen_frame_ = -1;
    QMetaObject::invokeMethod(decodestream, "processFrame", Qt::QueuedConnection);
}

void PlayerController::onRingCompleted()
{
    // 前のファイルの知らせが遅れて届いたものは使わない（今のファイルの組の数を決めて、そろっているときだけ）
    if (!preparing_ || prepRing_ || !engine_ || !engine_->ringComplete()) return;
    prepRing_ = true;
    prepRingNs_ = mono_now_ns();
    tryFinishPreparing();
}

// 最初のコマが届き、表示側の組がそろった: 再生を始める
void PlayerController::tryFinishPreparing()
{
    if (!preparing_ || !prepFirstFrame_ || !prepRing_ || !run_decode_thread) return;
    preparing_ = false;
    const qint64 now = mono_now_ns();
    auto ms = [](qint64 a, qint64 b) { return (a > 0 && b > 0) ? (b - a) / 1e6 : -1.0; };
    RENDER_LOG << QString("[open] 準備がそろったので再生を始める: 開く指示から %1 ms"
                                  "（デコーダの準備まで %2 ms → 最初のコマまで %3 ms → 組がそろうまで %4 ms）")
                              .arg(ms(openNs_, now), 0, 'f', 1)
                              .arg(ms(openNs_, prepStartNs_), 0, 'f', 1)
                              .arg(ms(prepStartNs_, prepFirstFrameNs_), 0, 'f', 1)
                              .arg(ms(prepStartNs_, prepRingNs_), 0, 'f', 1);
    logMemory("再生を始める");
    // VRAM がほぼ埋まっていたら再生しない（固まる前に止める。DECODE_CORE.md 3.8）
    const QString lack = openVramShortage();
    if (!lack.isEmpty()) {
        qWarning().noquote() << "[open]" << QString(lack).replace('\n', ' ') << "→ 開くのをやめる";
        closeFile();
        emit alertRequested(QStringLiteral("warning"), tr("VRAM 不足"), lack);
        return;
    }
    // 準備中の upload（最初のコマ）は計測に入れない
    if (engine_) engine_->restartWorkMeasure();
    expandMs_.clear();
    setControlsEnabled(true);
    setPlayIntent(true);
    emit send_manual_resumeplayback();
    start_fps_thread(VideoInfo.fps * g_AppSettings.video_speed_ratio);
}

void PlayerController::setControlsEnabled(bool on)
{
    if (controls_enabled_ == on) return;
    controls_enabled_ = on;
    emit stateChanged();
}

// 診断: GPU のメモリ（全 GPU の使用量と、表示側が持っている組）
void PlayerController::logMemory(const char* when)
{
    if (!RenderDebug::enabled()) return;
    qDebug().noquote() << QString("[mem] %1: %2 ／ 表示側: %3")
                              .arg(QString::fromUtf8(when), gpuMemoryText(),
                                   engine_ ? engine_->ringMemoryText() : QString("-"));
}

// ==============================================================
// コマの受け取りと表示（decode_view → tryPresent → upload → replyDecode）
// ==============================================================

void PlayerController::decode_view(VideoFrame Frame, bool pause, bool reverse)
{
    GuiActivity::Scope gui("decode_view");
    Frame.t_recv_ns = mono_now_ns();   // 表示の計測: GUI が受け取った時刻
    const bool playingBefore = playing();
    const bool reverseBefore = reverse_flag;
    pause_flag   = pause;
    reverse_flag = reverse;

    // 範囲つまみで押し出した後は、実際に出たコマを確定位置にする（軽いシークは狙いとずれることがある）
    if (range_pushed_play_ && Frame.FrameNo >= range_start_ && Frame.FrameNo <= range_end_)
        pushed_frame_ = Frame.FrameNo;

    // 高精度シークの目標に着いたら表示の保持を外す
    if (seek_hold_ && Frame.FrameNo == seek_target_)
        clearSeekHold();

    if (!run_decode_thread) { FrameNo = Frame.FrameNo; return; }

    // 開いた直後の準備: 最初のコマが届いた（表示はこの後のいつもの経路で。再生は tryFinishPreparing が始める）
    if (preparing_ && !prepFirstFrame_) {
        prepFirstFrame_ = true;
        prepFirstFrameNs_ = mono_now_ns();
    }

    // コマ送りでも 1 枚だけ pause=false のコマが来るので、数枚続いたら再生中とみなす（止まる側はすぐ）
    const bool activeBefore = render_active_;
    if (pause_flag || !play_intent_ || seek_hold_) {
        steady_play_frames_ = 0;
        render_active_ = false;
    } else if (steady_play_frames_ < kSteadyPlayFrames) {
        if (++steady_play_frames_ >= kSteadyPlayFrames) render_active_ = true;
    }

    if (playingBefore != playing() || reverseBefore != reverse_flag || activeBefore != render_active_)
        emit stateChanged();

    // 表示の計測: 安定して順方向に再生している間だけ表示間隔を数える（性能 HUD の frozen と同じ条件）
    if (engine_) engine_->setSteadyPlayback(render_active_ && !reverse_flag);

    // ---- 表示のペース: 安定した順方向の通常再生は待ち行列へ（裏が空いたら tryPresent が次のコマを裏に描く）----
    if (updatePacing()) {
        // リフレッシュより速い再生: vblank ごとにデータが揃った一番新しいコマを出し、古いコマは捨てて返事をする（RENDER_CORE.md 2.3）。
        // デコーダが送らずに捨てたコマもデコードの速さと捨てた数に入れる
        capArrivals_ += 1 + Frame.decode_skipped;             // デコードの速さ（notePresentedForCap）
        ++sumArrived_;                                        // 10 秒のまとめ（notePacingSummary）
        sumDecSkipped_ += Frame.decode_skipped;
        if (decodeCapFps_ > 0 && !capApplied_) applyDecodeCap();   // 一時停止・シークの明け: 覚えた上限を戻す
        Frame.paced_dropped = uint8_t(std::min<int>(Frame.decode_skipped, 255));
        if (overRefresh_) {
            // 待ち行列は揃った一番新しいコマとそれより新しい未着のコマ（最大 3 枚）。古いコマは pruneOverRefreshQueue が捨てる
            presentQueue_.push_back(Frame);
            pruneOverRefreshQueue();
            tryPresent();   // 終わりに syncDecodeSkip
            return;
        }
        if (presentQueue_.size() >= 2) {
            // デコードの先行は 2 枚までなので来ないはず。来たら古い方を捨てる（返事は次のデコードを促さない）
            qWarning() << "[PlayerController] 表示の待ち行列があふれた。古いコマを捨てる FrameNo =" << presentQueue_.front().FrameNo;
            presentQueue_.pop_front();
            replyDecode(false);
        }
        presentQueue_.push_back(Frame);
        tryPresent();   // 終わりに syncDecodeSkip
        return;
    }
    syncDecodeSkip();
    // 待ち行列を使わない経路へ移るときは空ける。一時停止なら待っていた最後のコマを出しておく
    flushPresentQueue(pause_flag && encode_state == STATE_NOT_ENCODE);

    // 1 表示フレームにつき 1 本だけ接続する（リング追い越し防止）
    connect(this, &PlayerController::decode_please, decodestream,
            &decode_thread::receve_decode_flag, Qt::SingleShotConnection);

    showFrame(Frame);

    // engine へ渡して処理・描画。一時停止中は再描画だけ（フィルタ変更・画像保存用）。すぐ出す（出してよい時刻なし）
    engine_->setNextRelease(0);
    if (!pause_flag && encode_state != STATE_ENCODE_READY) {
        engine_->upload(Frame);
    } else if (encode_state == STATE_NOT_ENCODE) {
        engine_->rerender(Frame);
    }

    if (encode_state != STATE_ENCODE_READY)
        emit decode_please();
}

bool PlayerController::frameDataReady(const VideoFrame& f)
{
    if (!f.decode_ready) return true;
    const cudaError_t e = cudaEventQuery(f.decode_ready);
    if (e == cudaSuccess) return true;
    if (e != cudaErrorNotReady) { cudaGetLastError(); return true; }   // 調べられない: 待たずに出す（upload が GPU で待つ）
    return false;
}

// データが揃った一番新しいコマより古いコマを捨てて返事をする。揃ったコマが無ければ何も捨てない
void PlayerController::pruneOverRefreshQueue()
{
    int r = -1;
    for (int i = int(presentQueue_.size()) - 1; i >= 0; --i)
        if (frameDataReady(presentQueue_[size_t(i)])) { r = i; break; }
    auto dropFront = [this] {
        const VideoFrame old = presentQueue_.front();
        presentQueue_.pop_front();
        replyDecode(false);   // 次のデコードは促さない（刻みに任せる）
        if (!presentQueue_.empty()) {
            const int d = presentQueue_.front().paced_dropped + 1 + old.paced_dropped;
            presentQueue_.front().paced_dropped = uint8_t(std::min(d, 255));
        }
    };
    for (int i = 0; i < r; ++i) dropFront();
    while (presentQueue_.size() > 3) dropFront();   // 来ないはず（デコーダの先行は 3 枚まで）
}

// 裏が空いていれば、待ち行列から次に出すコマを選んで裏に描く（RENDER_CORE.md 2）。
//   force: 裏が空かないまま 100ms（最小化など）。まだ出ていないコマを上書きして進める
void PlayerController::tryPresent(bool force)
{
    GuiActivity::Scope gui("tryPresent");
    struct SkipSync { PlayerController* p; ~SkipSync() { p->syncDecodeSkip(); } } skipSync{this};   // 待ち行列が変わる
    if (presentQueue_.empty() || !engine_ || !run_decode_thread) {
        presentTimer_.stop(); readyPollTimer_.stop();
        return;
    }
    if (!engine_->backFree() && !force) {
        if (!presentTimer_.isActive()) presentTimer_.start();
        return;
    }
    presentTimer_.stop();

    // データが揃ったコマだけを裏に描く。揃っていなければ待つ（1ms おきに見直す。RENDER_CORE.md 7.2）
    if (overRefresh_) pruneOverRefreshQueue();
    if (presentQueue_.empty()) return;
    if (!force && !frameDataReady(presentQueue_.front())) {
        if (!readyPollTimer_.isActive()) readyPollTimer_.start();
        return;
    }
    readyPollTimer_.stop();

    const qint64 now = mono_now_ns();
    qint64 vb = 0; double per = 0;
    if (!engine_->vblankGrid(vb, per)) {
        // vblank の時刻が取れない: すぐ出す
        engine_->setHeartbeat(false);
        const VideoFrame f = presentQueue_.front();
        presentQueue_.pop_front();
        showFrame(f);
        engine_->setNextRelease(0);
        engine_->upload(f);
        replyDecode();
        lastTargetGen_ = 0; pickAnchorNs_ = 0; plannedGen_ = 0;
        return;
    }
    (void)vb;   // 位置は使わない（周期だけ）
    const qint64 iper = qint64(per);
    engine_->setHeartbeat(true);   // 拍: 描くのを vblank の拍で必要なときだけにする（VideoEngine::setHeartbeat）
    // 何回目の sync で表に入れるか（G）で決める。sync g で入ったコマは次の vblank に出る（RENDER_CORE.md 2.1）
    const quint64 g0 = engine_->syncGen();
    const qint64  s0 = engine_->lastSyncNs() > 0 ? engine_->lastSyncNs() : now;
    auto syncAt = [&](quint64 g) { return s0 + qint64(double(qint64(g) - qint64(g0)) * per); };   // sync g の時刻（見込み）
    auto shownAt = [&](quint64 g) { return syncAt(g) + iper; };                                    // sync g で入ったコマが出る時刻
    // 今から処理して間に合う一番早い sync（処理に要る時間 = readySpanMs の後）
    const double spanMs = engine_->readySpanMs();
    const qint64 latencyNs = spanMs > 0 ? qint64(spanMs * 1e6) : qint64(engine_->uploadCpuMs() * 1e6) + 500000;
    quint64 gMin = g0 + quint64(std::max<qint64>(1, qint64(std::ceil(double(now + latencyNs - s0) / per))));
    // 待っていた sync（plannedGen_）がまだ来ていなければそのまま使う（知らせが少し遅れて 1 vblank ずれるのを防ぐ）
    if (plannedGen_ > 0 && plannedGen_ < gMin && syncAt(plannedGen_) > now) gMin = plannedGen_;
    plannedGen_ = 0;

    // 何 vblank ごとに出すか（1 コマの GPU の仕事から。重い処理で 1 周期に収まらないとき、毎回同じ間隔で出す）
    const int everyN = presentEveryVblanks(per, now);
    quint64 G = 0;
    int dropped = 0;
    if (overRefresh_) {
        // リフレッシュより速い再生: 前の sync の N 回後（間に合わなければ一番早い sync）に一番新しいコマを入れる
        G = gMin;
        if (lastTargetGen_ > 0) G = std::max(G, lastTargetGen_ + quint64(everyN));
        dropped = presentQueue_.front().paced_dropped;   // 先頭 = 揃った一番新しいコマ（pruneOverRefreshQueue）
    } else {
        if (nextIdealNs_ == 0) {
            // 起点 = 届いた時刻 ＋ 遅延（1 コマ、25ms か 2 コマの短い方以上）。揃うのを待ったならその分後ろへ
            const qint64 recv = presentQueue_.front().t_recv_ns > 0 ? presentQueue_.front().t_recv_ns : now;
            nextIdealNs_ = std::max(now, recv + std::max<qint64>(pacedFrameDurNs_, std::min<qint64>(25000000, 2 * pacedFrameDurNs_)));
        }
        // 理想の時刻に一番近い sync。ただし前の sync の N 回後以降、かつ間に合う一番早い sync 以降（遅れたら追いつく）
        const qint64 k = std::llround(double(nextIdealNs_ - s0) / per) - 1;   // shownAt(g0 + k) が理想の時刻に一番近い
        G = quint64(std::max<qint64>(qint64(g0) + k, 1));
        if (lastTargetGen_ > 0 && G < lastTargetGen_ + quint64(everyN)) G = lastTargetGen_ + quint64(everyN);
        if (G < gMin) G = gMin;
        // 次のコマも揃っているときだけ捨てる。捨てたコマの返事は次のデコードを促さない
        while (presentQueue_.size() >= 2 && nextIdealNs_ + pacedFrameDurNs_ <= shownAt(G) + iper / 2
               && frameDataReady(presentQueue_[1])) {
            presentQueue_.pop_front();
            replyDecode(false);
            nextIdealNs_ += pacedFrameDurNs_;
            ++dropped;
        }
    }
    // G が一番早い sync より後なら、この vblank の描画を積むまで待つ（vblankDrawIssued で戻る）。
    // 描画の後ろに処理を積むことで、描画が処理を待って vblank に遅れない。描画が終わるまで（drawPending）も待つ（RENDER_CORE.md 2.2）
    if (!force && (G > gMin || engine_->drawPending())) {
        plannedGen_ = G;
        return;
    }

    VideoFrame f = presentQueue_.front();
    presentQueue_.pop_front();
    // 入れてよい sync = G（それより前の sync では入れ替えない）。時刻（sync G の半周期前）は CSV と保険のタイマーにだけ使う
    const qint64 release = syncAt(G) - iper / 2;
    f.paced          = 1;
    f.t_wake_plan_ns = release;
    f.t_wake_ns      = now;
    f.pend_waits     = uint8_t(force ? 1 : 0);
    f.paced_dropped  = uint8_t(std::min(dropped, 255));
    showFrame(f);
    engine_->setNextRelease(release);
    engine_->setNextReleaseGen(G);
    engine_->upload(f);
    // リフレッシュより速い再生は次のデコードを促さない（刻みに任せる。促すと再生速度より速くデコードしてしまう）
    replyDecode(!overRefresh_);
    lastTargetGen_    = G;
    pickAnchorNs_     = syncAt(G) - latencyNs;   // コマを選ぶ時刻の格子（デコーダが出ないコマを捨てる見込み。syncDecodeSkip）

    // 次のコマの理想の時刻。遅れても起点は取り直さず、理想を過ぎたコマを捨てて追いつく（0.25 秒以上遅れたら取り直す）
    if (!overRefresh_) {
        nextIdealNs_ += pacedFrameDurNs_;
        if (nextIdealNs_ < now - std::max<qint64>(250000000, 4 * pacedFrameDurNs_)) nextIdealNs_ = 0;
    }
}

void PlayerController::showFrame(const VideoFrame& f)
{
    FrameNo = f.FrameNo;
    slider_No = f.FrameNo;
    // エンコード中は後ろの画面を更新しない（シーングラフの描き直しが NVENC と GPU を取り合う）。終わったらまとめて通知
    if (encode_state != STATE_ENCODING)
        emit frameChanged();
}

void PlayerController::replyDecode(bool kick)
{
    // decode_please（SingleShotConnection）は張った接続が全部動くので使わず、1 枚ごとに直接返す
    if (!decodestream) return;
    QMetaObject::invokeMethod(decodestream, "receve_decode_flag", Qt::QueuedConnection);
    // 表示のペースの最中は返事のたびに次のデコードも促す（刻みが 2 回重なると 1 回分消えて再生が遅れるため。RENDER_CORE.md 2.4）
    if (kick)
        QMetaObject::invokeMethod(decodestream, "processFrame", Qt::QueuedConnection);
}

void PlayerController::flushPresentQueue(bool showNewest)
{
    presentTimer_.stop();
    readyPollTimer_.stop();
    // 表示のペースを抜ける（一時停止・シーク・逆再生・エンコードなど）: 刻みの上限を外す（覚えた値は残し、再生に戻ったら使う）
    if (capApplied_ && fpsstream) {
        fpsstream->change_speed(VideoInfo.fps * g_AppSettings.video_speed_ratio);
        capApplied_ = false;
    }
    capWinStartNs_ = 0;
    if (engine_) engine_->setHeartbeat(false);   // 拍をやめる（止めていた UI の更新を描く）
    nextIdealNs_ = 0;
    lastTargetGen_ = 0; pickAnchorNs_ = 0; plannedGen_ = 0;
    if (presentQueue_.empty()) { syncDecodeSkip(); flushDeferredUi(); return; }
    if (showNewest && engine_ && run_decode_thread) {
        const VideoFrame f = presentQueue_.back();
        showFrame(f);
        engine_->setNextRelease(0);   // すぐ出す（まだ出ていない裏のコマは上書きする）
        engine_->upload(f);
    }
    for (size_t i = 0; i < presentQueue_.size(); ++i) replyDecode(false);   // 待ち行列を使わない経路へ移るので刻みに戻す
    presentQueue_.clear();
    syncDecodeSkip();
    flushDeferredUi();
}

// ==============================================================
// 表示のペース（vblank に合わせて出す。docs/RENDER_CORE.md 2）
// ==============================================================

// 表示のペースを使うか（使い方が変わったらログに出す）
bool PlayerController::updatePacing()
{
    const char* why = "";
    const bool on = updatePacingInner(why);
    const int mode = on ? (overRefresh_ ? 2 : 1) : 0;
    if (mode != pacingLogMode_ || (on && pacedFrameDurNs_ != pacingLogDurNs_)) {
        const double target = VideoInfo.fps * (speed() > 0 ? speed() : 1.0);
        qint64 vb = 0; double per = 0;
        const double hz = engine_ && engine_->vblankGrid(vb, per) && per > 0 ? 1e9 / per : 0;
        if (on)
            RENDER_LOG << QString("[pacing] %1: 目標 %2fps（上限 %3）、1 コマ %4ms、リフレッシュ %5Hz")
                                  .arg(mode == 2 ? QString("出せる速さより速い再生（%1 vblank ごとに一番新しいコマを出す。出ないコマはデコーダが捨てる）").arg(presentEveryN_)
                                                : QString("通常のペース（理想の時刻）"))
                                  .arg(target, 0, 'f', 2).arg(decodeCapFps_ > 0 ? QString::number(decodeCapFps_, 'f', 1) : QString("なし"))
                                  .arg(pacedFrameDurNs_ / 1e6, 0, 'f', 3).arg(hz, 0, 'f', 2);
        else if (pacingLogMode_ > 0)
            RENDER_LOG << QString("[pacing] 表示のペースを使わない: %1").arg(QString::fromUtf8(why));
        pacingLogMode_  = mode;
        pacingLogDurNs_ = on ? pacedFrameDurNs_ : 0;
    }
    if (on && engine_) engine_->setPacingDiag(VideoInfo.fps * (speed() > 0 ? speed() : 1.0), decodeCapFps_, overRefresh_);
    if (!on && engine_) engine_->setPacingDiag(0, 0, false);
    pacingOn_ = on;
    syncDecodeSkip();
    return on;
}

bool PlayerController::updatePacingInner(const char*& why)
{
    if (pacingEnv_ < 0) {
        bool ok = false;
        const int v = qEnvironmentVariableIntValue("CUDA_VIEWER_PACING", &ok);
        pacingEnv_ = ok ? (v != 0 ? 1 : 0) : 1;
        if (!pacingEnv_) RENDER_LOG << "[PlayerController] 表示のペースを使わない（CUDA_VIEWER_PACING=0）";
    }
    if (!pacingEnv_ || !engine_) { why = "CUDA_VIEWER_PACING=0"; return false; }
    if (!g_vsync_paced) { why = "vsync オフ・高速（ドライバ）"; return false; }   // 届いたらすぐ描く
    if (pause_flag)                          { why = "一時停止";   return false; }
    if (reverse_flag)                        { why = "逆再生";     return false; }
    if (encode_state != STATE_NOT_ENCODE)    { why = "エンコード"; return false; }
    if (!play_intent_ || seek_hold_)         { why = "シーク・コマ送り"; return false; }
    if (!render_active_)                     { why = "再生の立ち上がり"; return false; }
    const double target = VideoInfo.fps * (speed() > 0 ? speed() : 1.0);
    if (target <= 0) { why = "fps 不明"; return false; }
    qint64 vb = 0; double per = 0;
    if (!engine_->vblankGrid(vb, per)) { why = "vblank の時刻が取れない"; return false; }
    // 選んだ再生速度が変わったら（または別のファイル）、デコードの上限を取り直す（setSpeed が刻みを新しい速さにしている）
    const qint64 targetDur = qint64(1e9 / target);
    if (targetDur != capTargetDurNs_) {
        capTargetDurNs_ = targetDur;
        resetDecodeCap();
    }
    // 1 コマの長さ: デコードの上限が掛かっていればその速さで
    const double fps = decodeCapFps_ > 0 ? std::min(target, decodeCapFps_) : target;
    const qint64 dur = qint64(1e9 / fps);
    // リフレッシュより速い再生か: 1 コマが出せる間隔（vblank × presentEveryN_）の 0.95 倍より短い
    const bool over = dur < qint64(per * presentEveryN_ * 0.95);
    overRefresh_ = over;
    if (dur != pacedFrameDurNs_) {               // 再生速度（またはデコードの上限）が変わったら起点を取り直す
        pacedFrameDurNs_ = dur;
        nextIdealNs_ = 0;
    }
    return true;
}

void PlayerController::syncDecodeSkip()
{
    const bool active = pacingOn_ && overRefresh_ && g_vsync_paced && run_decode_thread;
    if (active && engine_) {
        qint64 vb = 0; double per = 0;
        if (engine_->vblankGrid(vb, per) && per > 0) {
            // 出すコマを選ぶ時刻の格子（最後に選んだ時刻。まだなら vblank）
            g_vblank_anchor_ns.store(pickAnchorNs_ > 0 ? pickAnchorNs_ : vb, std::memory_order_release);
            g_vblank_period_ns.store(int64_t(per * presentEveryN_), std::memory_order_release);   // 出す間隔（表示の間隔の分）
        }
    }
    // 出せる速さより速い再生では、出ないコマをデコーダが送らずに捨てる（can_skip_for_display。RENDER_CORE.md 2.3）
    g_display_back_busy.store(active, std::memory_order_release);
    g_decode_skip_active.store(active, std::memory_order_release);
}

// ==============================================================
// 表示の間隔（何 vblank ごとに出すか。docs/RENDER_CORE.md 3）
// ==============================================================

int PlayerController::presentEveryVblanks(double perNs, qint64 now)
{
    const double conv = engine_ ? engine_->gpuWorkMs() : -1.0;
    const double expand = std::max(0.0, expandMs_.percentile(0.9, 8));   // 圧縮転送でなければ 0（ログだけ）
    const double draw = engine_ ? std::max(0.0, engine_->renderGpuMs()) : 0.0;
    const double cycUp  = engine_ ? engine_->frameCycleMs(0.9) : -1.0;    // 上げる: 9 割の値（ほかの測り値と同じ）
    const double cycMax = engine_ ? engine_->frameCycleRecentMaxMs() : -1.0;   // 下げる: 直近 16 枚の最大
    const double perMs = perNs / 1e6;
    // 上限は置かない（1 コマに要る時間は 200ms で頭打ち）
    auto vblanksFor = [&](double ms) { return (ms > 0 && perMs > 0) ? (std::max)(1, int(std::ceil(ms / perMs))) : 1; };
    int needUp, needDown;
    QString measured;
    if (cycUp > 0 && cycMax > 0) {
        needUp   = vblanksFor(cycUp);
        needDown = vblanksFor(cycMax);
        measured = QString("1 コマに要る時間 %1ms（最大 %2ms）・変換と処理 %3ms・描画 %4ms")
                   .arg(cycUp, 0, 'f', 2).arg(cycMax, 0, 'f', 2).arg(conv, 0, 'f', 2).arg(draw, 0, 'f', 2);
    } else {
        // 測れるまで（下では上げるだけに使う）: 1 コマの GPU の仕事 ＋ 描画（展開は数えない: デコーダが測る値は別 GPU の圧縮の終わりを待つ時間を含む）
        needUp = needDown = conv > 0 ? vblanksFor(conv + draw) : 1;
        measured = QString("まだ 1 コマに要る時間が測れていない。変換と処理 %1ms・描画 %2ms（展開 %3ms は数えない）")
                   .arg(conv, 0, 'f', 2).arg(draw, 0, 'f', 2).arg(expand, 0, 'f', 2);
    }
    // 下げた後、待った長さだけ上げずに済んだ: 境目ではなかったので待つ長さを初めに戻す
    if (presentLoweredAtNs_ > 0 && now - presentLoweredAtNs_ >= std::max(presentLowerWaitNs_, kLowerWaitMinNs)) {
        presentLowerWaitNs_ = 0;
        presentLoweredAtNs_ = 0;
    }
    const int n = presentEveryN_;
    // 1 コマの GPU の仕事 ＋ 描画: 順番待ちを含まない（GPU で動いていた時間だけ）ので、要る間隔の下限
    const double convMed = engine_ ? engine_->gpuWorkMedianMs() : -1.0;
    const int floorN = convMed > 0 ? vblanksFor(convMed + draw) : 1;
    if (needUp > n) {
        // 上げる先: 1 つ上か下限の大きい方。上げた先で測り直し、まだ足りなければもう 1 つ上げる
        noteIntervalRaise(now);
        setPresentInterval(std::max(n + 1, floorN), measured, true);
        workChanged_ = false;
    } else if (cycUp <= 0 || cycMax <= 0) {
        // まだ測れていない（ファイルを開いた直後・間隔を変えた直後）: 下限より小さければ上げるだけ（下げるのは測ってから）
        if (floorN > n) {
            noteIntervalRaise(now);
            setPresentInterval(floorN, measured, true);
        }
        presentLowerSinceNs_ = 0;
    } else if (needDown < n) {
        // 下げるのは 1 つずつ。最大が 2 つ以上下に収まる（重さが変わった）なら初めの 1 秒でそこまで下げる
        const bool bigDrop = needDown <= n - 2;
        const bool trial = presentMissRaised_ && !bigDrop && !workChanged_;
        // 仕事が変わった直後は待たない（待つのは境目の揺れを避けるため）
        const qint64 wait = workChanged_ ? 0 : bigDrop ? std::min(presentLowerWaitNs_, kLowerWaitMinNs) : presentLowerWaitNs_;
        const int target = trial ? n - 1 : needDown;
        if (presentLowerSinceNs_ == 0 && wait > 0) {
            presentLowerSinceNs_ = now;
        } else if (wait == 0 || now - presentLowerSinceNs_ >= wait) {
            workChanged_ = false;
            setPresentInterval(target, QString("%1 が %2 周期に収まる%3").arg(measured).arg(needDown)
                                           .arg(trial ? "。遅れて上げた分を 1 つ戻して試す" : ""),
                               bigDrop);
            if (trial && target > needDown) presentMissRaised_ = true;   // まだ遅れて上げた分が残っている
            presentLoweredAtNs_ = now;
        }
    } else {
        presentLowerSinceNs_ = 0;
        workChanged_ = false;   // 測り直した値でも今の間隔のまま
    }
    return presentEveryN_;
}

// 下げてすぐ上げた（境目にいる）: 次に下げるまでの間を倍にする（最大 16 秒）
void PlayerController::noteIntervalRaise(qint64 now)
{
    presentLowerSinceNs_ = 0;
    if (presentLoweredAtNs_ > 0 && now - presentLoweredAtNs_ < std::max(presentLowerWaitNs_, kLowerWaitMinNs))
        presentLowerWaitNs_ = std::clamp(presentLowerWaitNs_ * 2, kLowerWaitMinNs, kLowerWaitMaxNs);
    presentLoweredAtNs_ = 0;
}

// 1 コマの仕事が変わった（画像処理・カーネルの大きさ・ヒストグラム）: 測り直し、測れたら待たずに間隔を決める
void PlayerController::noteWorkChanged()
{
    if (engine_) engine_->restartWorkMeasure();
    workChanged_ = true;
    presentLowerSinceNs_ = 0;
}

// 処理が予定の sync に間に合わなかった（missCls 3）: すぐ 1 つ上げる。
//   表示側の遅れ（1）と GUI の止まり（2）は間隔を広げても直らないので上げない
void PlayerController::notePresentMiss(int missCls, qint64 now)
{
    if (!pacingOn_ || !engine_) return;
    // 上げたとき、もう予定を決めて処理してあるコマ（処理済みと裏 = 組の数まで）の遅れは、上げる前の間隔の分なので重ねて上げない
    if (presentFramesSinceRaise_ < engine_->ringSize()) { ++presentFramesSinceRaise_; return; }
    if (missCls != 3) return;
    noteIntervalRaise(now);
    setPresentInterval(presentEveryN_ + 1, QString("処理が予定の sync に間に合わなかった。変換と処理 %1ms・処理に要る時間 %2ms。"
                                                   "次に下げるまで %3 秒")
                           .arg(engine_->gpuWorkMs(), 0, 'f', 2).arg(engine_->readySpanMs(), 0, 'f', 2)
                           .arg(presentLowerWaitNs_ / 1e9, 0, 'f', 0), false);
    presentMissRaised_ = true;
}

void PlayerController::setPresentInterval(int n, const QString& why, bool workChanged)
{
    if (n == presentEveryN_) return;
    RENDER_LOG << QString("[pacing] 表示の間隔: %1 → %2 vblank ごと（%3）").arg(presentEveryN_).arg(n).arg(why);
    presentEveryN_ = n;
    presentLowerSinceNs_ = 0;
    presentMissRaised_ = false;
    presentFramesSinceRaise_ = 0;
    if (engine_) engine_->setPlannedPresentInterval(n);
    if (engine_) engine_->restartFrameCycle();   // 新しい間隔で測り直す
    // 出せる速さ（リフレッシュ ÷ 間隔）が変わったので、リフレッシュより速い再生かを決め直す
    updatePacing();
    // 今の区間は前の予定で数えていたので数え直す（予定が変わる途中を取りこぼしと数えない）
    capWinStartNs_ = 0;
    capBadWins_ = 0;
    // 1 コマの重さが変わった: 覚えたデコードの上限は前の重さのものなので取り直す
    if (workChanged && decodeCapFps_ > 0) {
        RENDER_LOG << "[pacing] 1 コマの重さが変わったので、デコードの上限を取り直す";
        resetDecodeCap();
        applyDecodeCap();
    }
}

// ==============================================================
// リフレッシュより速い再生のデコードの上限（docs/RENDER_CORE.md 4）
// ==============================================================

void PlayerController::notePresentedForCap(qint64 presentNs, int missCls, double swapMaxMs, double guiLagMs)
{
    notePacingSummary(presentNs, missCls, swapMaxMs, guiLagMs);
    // 検証用: CUDA_VIEWER_DECODE_CAP=0 でデコードの上限を使わない（上限なしで表示の締め切りを測るため）
    static const bool capEnabled = [] {
        bool ok = false;
        const int v = qEnvironmentVariableIntValue("CUDA_VIEWER_DECODE_CAP", &ok);
        if (ok && v == 0) RENDER_LOG << "[PlayerController] デコードの上限を使わない（CUDA_VIEWER_DECODE_CAP=0）";
        return !(ok && v == 0);
    }();
    if (!capEnabled) return;
    // リフレッシュより速い再生（選んだ速さで）か、上限を掛けている間だけ
    const double target0 = VideoInfo.fps * g_AppSettings.video_speed_ratio;
    if (!engine_ || pause_flag || !play_intent_ || !render_active_ || reverse_flag || encode_state != STATE_NOT_ENCODE
        || !(decodeCapFps_ > 0 || overRefresh_) || target0 <= 0) { capLastPresentNs_ = 0; return; }
    // 時刻は画面に入った合図の時刻で数える（GUI スレッドがこの通知を処理した時刻だと、GUI の混み具合が入る）
    const qint64 now = presentNs > 0 ? presentNs : mono_now_ns();
    qint64 vb = 0; double per = 0;
    if (!engine_->vblankGrid(vb, per) || per <= 0) return;
    if (capWinStartNs_ == 0) {
        capWinStartNs_ = now; capPresents_ = capMisses_ = capArrivals_ = 0; capLastPresentNs_ = now;
        return;
    }
    if (capLastPresentNs_ > 0) {
        const qint64 gap = now - capLastPresentNs_;
        // 長い止まり（100ms または 6 周期以上）は、原因によらずこの区間を捨てて数え直す（画面のロック・スリープの明けなど）
        if (gap > std::max<qint64>(100000000LL, qint64(per * 6))) {
            capWinStartNs_ = now; capPresents_ = capMisses_ = capArrivals_ = 0; capLastPresentNs_ = now;
            capBadWins_ = 0;
            return;
        }
        ++capPresents_;
        // 数えるのは表示側（1）と処理（3）の取りこぼしだけ。GUI（2）はデコードを抑えても直らない
        if (missCls == 1 || missCls == 3) ++capMisses_;
    }
    capLastPresentNs_ = now;
    const qint64 el = now - capWinStartNs_;
    if (el < 1000000000LL || capPresents_ < 10) return;

    const double refreshHz = 1e9 / per;
    const double target    = VideoInfo.fps * g_AppSettings.video_speed_ratio;
    const double arrive    = capArrivals_ * 1e9 / double(el);
    const double missRatio = double(capMisses_) / double(capPresents_);
    double cap = decodeCapFps_;
    // 下げるのは取りこぼしが 2 区間続いたとき。試しに戻した分と、半分以上取りこぼす区間は 1 区間で下げる
    const bool bad    = missRatio > 0.10;
    const bool severe = missRatio > 0.50;
    capBadWins_ = bad ? capBadWins_ + 1 : 0;
    if (bad && (capProbing_ || severe || capBadWins_ >= 2)) {
        capBadWins_ = 0;
        if (capProbing_ && capGoodFps_ > 0) {
            cap = capGoodFps_;                       // 戻して試した分がだめだった: 前の取りこぼさなかった上限へ
            capBackoffNs_ = std::min<qint64>(capBackoffNs_ * 2, 160000000000LL);
        } else {
            const double c = std::max(refreshHz, arrive * 0.9);
            if (cap <= 0 || c < cap) cap = c;
        }
        capProbing_ = false;
        capProbeAfterNs_ = now + capBackoffNs_;
    } else if (missRatio < 0.02 && cap > 0 && now >= capProbeAfterNs_) {
        if (capProbing_) capBackoffNs_ = 10000000000LL;   // 前に戻した分は大丈夫だった: 次に試すまでの間を初めに戻す
        capGoodFps_ = cap;
        cap *= 1.10;
        capProbing_ = true;
        capProbeAfterNs_ = now + 2000000000LL;   // 戻した後は 2 秒様子を見る
        if (cap >= target) { cap = 0; capProbing_ = false; }
    }
    // 上限がリフレッシュ ÷ 0.95 に届かないならリフレッシュちょうどにする（通常のペースは進みがリフレッシュ以下の前提）
    if (cap > 0 && refreshHz > 0 && cap < refreshHz / 0.95) cap = refreshHz;
    // 変わったときだけ掛け直す（リフレッシュの測り値の揺れ 1% 未満は同じとみなす）
    const bool capChanged = (cap > 0) != (decodeCapFps_ > 0)
                            || (cap > 0 && std::abs(cap - decodeCapFps_) > decodeCapFps_ * 0.01);
    if (capChanged) {
        decodeCapFps_ = cap;
        RENDER_LOG << "[PlayerController] リフレッシュより速い再生: デコードの上限" << (cap > 0 ? qRound(cap) : 0)
                 << "fps（届いた" << qRound(arrive) << "fps、表示の取りこぼし" << qRound(missRatio * 100) << "%）";
        applyDecodeCap();
    }
    capWinStartNs_ = now;
    capPresents_ = capMisses_ = capArrivals_ = 0;
}

// デコードの上限を忘れる（次の区間から測り直す）。刻みへの反映は呼ぶ側（applyDecodeCap）
void PlayerController::resetDecodeCap()
{
    decodeCapFps_ = 0;
    capGoodFps_ = 0;
    capApplied_ = false;
    capProbing_ = false;
    capBadWins_ = 0;
    capBackoffNs_ = 10000000000LL;
    capWinStartNs_ = 0;
}

// 刻みの速さに上限を反映する（0 = 選んだ再生速度のまま）
void PlayerController::applyDecodeCap()
{
    if (!fpsstream) return;
    const double target = VideoInfo.fps * g_AppSettings.video_speed_ratio;
    fpsstream->change_speed(decodeCapFps_ > 0 ? std::min(decodeCapFps_, target) : target);
    capApplied_ = decodeCapFps_ > 0;
}

// 表示用 GPU の情報（info_thread が書く。使用率は 1 秒ごと）
static const GPUInfo* displayGpuInfo()
{
    for (const GPUInfo& g : g_GPUInfo)
        if (g.deviceID == g_openglDeviceID) return &g;
    return nullptr;
}

// 表示のペースのまとめ（RENDER_DEBUG=1 のとき 10 秒ごとにログ。項目は RENDER_CORE.md 9）
void PlayerController::notePacingSummary(qint64 presentNs, int missCls, double swapMaxMs, double guiLagMs)
{
    if (!RenderDebug::enabled()) { if (engine_) engine_->takeKicks(); return; }   // 数えた描画の回数は溜め続けない
    if (!engine_ || pause_flag || !play_intent_ || !render_active_ || encode_state != STATE_NOT_ENCODE) { sumStartNs_ = 0; return; }
    const qint64 now = presentNs > 0 ? presentNs : mono_now_ns();
    if (sumStartNs_ == 0) {
        sumStartNs_ = now; sumPresents_ = 0; sumMiss_[0] = sumMiss_[1] = sumMiss_[2] = sumMiss_[3] = 0;
        sumFrame0_ = frameNo(); sumSwap_.clear(); sumGuiLagMax_ = 0;
        sumArrived_ = sumDecSkipped_ = 0; sumClockMin_ = -1;
        engine_->takeKicks();
        return;
    }
    ++sumPresents_;
    if (const GPUInfo* g = displayGpuInfo(); g && g->Clock_Graphics_MHz > 0)
        sumClockMin_ = sumClockMin_ < 0 ? g->Clock_Graphics_MHz : std::min(sumClockMin_, g->Clock_Graphics_MHz);
    if (missCls >= 0 && missCls <= 3) ++sumMiss_[missCls];
    if (swapMaxMs >= 0) sumSwap_.push_back(swapMaxMs);
    sumGuiLagMax_ = std::max(sumGuiLagMax_, guiLagMs);
    const qint64 el = now - sumStartNs_;
    if (el < 10000000000LL) return;
    const double sec = el / 1e9;
    double swapMed = -1;
    if (!sumSwap_.empty()) {
        std::nth_element(sumSwap_.begin(), sumSwap_.begin() + sumSwap_.size() / 2, sumSwap_.end());
        swapMed = sumSwap_[sumSwap_.size() / 2];
    }
    qint64 vb = 0; double per = 0;
    const double hz = engine_->vblankGrid(vb, per) && per > 0 ? 1e9 / per : 0;
    RENDER_LOG << QString("[pacing] 10 秒: 表示 %1fps / 進み %2 コマ/秒（目標 %3、上限 %4、%5）、取りこぼし 表示側 %6・処理 %7・GUI %8、"
                                  "Present の時間 中央値 %9ms、GUI 遅れ最長 %10ms、描画を頼んだ vblank %11/秒、%12Hz")
                          .arg(sumPresents_ / sec, 0, 'f', 1)
                          .arg((frameNo() - sumFrame0_) / sec, 0, 'f', 1)
                          .arg(VideoInfo.fps * g_AppSettings.video_speed_ratio, 0, 'f', 1)
                          .arg(decodeCapFps_ > 0 ? QString::number(decodeCapFps_, 'f', 1) : QString("なし"))
                          .arg(pacingLogMode_ == 2 ? "一番新しいコマ" : pacingLogMode_ == 1 ? "理想の時刻" : "ペースなし")
                          .arg(sumMiss_[1]).arg(sumMiss_[3]).arg(sumMiss_[2])
                          .arg(swapMed, 0, 'f', 1).arg(sumGuiLagMax_, 0, 'f', 1)
                          .arg(engine_->takeKicks() / sec, 0, 'f', 1)
                          .arg(hz, 0, 'f', 2);
    // 同じ 10 秒: 表示の間隔とその測り値、処理済みのコマの組の数（減っていればファイルを開いたときのログに理由）
    RENDER_LOG << QString("[pacing] 10 秒: 表示の間隔 %1 vblank ごと%2（1 コマに要る時間 %10ms・最大 %11ms、展開 %3ms・変換と処理 %4ms・"
                                  "描画 %5ms・処理に要る時間 %6ms）、処理済みのコマの組 %7（処理済み %8 枚）、次に下げるまで %9 秒")
                          .arg(presentEveryN_).arg(presentMissRaised_ ? "（処理の遅れで上げた）" : "")
                          .arg(expandMs_.percentile(0.9, 8), 0, 'f', 2)
                          .arg(engine_->gpuWorkMs(), 0, 'f', 2).arg(engine_->renderGpuMs(), 0, 'f', 2)
                          .arg(engine_->readySpanMs(), 0, 'f', 2)
                          .arg(engine_->ringSize()).arg(engine_->readyCount()).arg(presentLowerWaitNs_ / 1e9, 0, 'f', 0)
                          .arg(engine_->frameCycleMs(0.99), 0, 'f', 2).arg(engine_->frameCycleMs(1.0), 0, 'f', 2);
    // 同じ 10 秒の、デコーダから届いた・捨てたコマと、表示用 GPU のクロックと使用率
    if (const GPUInfo* g = displayGpuInfo()) {
        RENDER_LOG << QString("[pacing] 10 秒: 届いた %1 コマ/秒・デコーダが捨てた %2 コマ/秒、表示用 GPU %3: クロック 最低 %4 MHz・今 %5 MHz"
                                      "（ビデオ %6 MHz、理由 0x%7）、3D %8%・CUDA %9%・デコーダ %10%")
                              .arg(sumArrived_ / sec, 0, 'f', 1).arg(sumDecSkipped_ / sec, 0, 'f', 1)
                              .arg(g->deviceID).arg(sumClockMin_).arg(g->Clock_Graphics_MHz).arg(g->Clock_Video_MHz)
                              .arg(QString::number(g->Clock_Reasons, 16))
                              .arg(g->Graphics3D_Usage).arg(g->Cuda_Usage).arg(g->Decoder_Usage);
    }
    sumStartNs_ = now; sumPresents_ = 0; sumMiss_[0] = sumMiss_[1] = sumMiss_[2] = sumMiss_[3] = 0;
    sumFrame0_ = frameNo(); sumSwap_.clear(); sumGuiLagMax_ = 0;
    sumArrived_ = sumDecSkipped_ = 0; sumClockMin_ = -1;
}

// ==============================================================
// 再生操作
// ==============================================================

void PlayerController::togglePlay()
{
    if (!run_decode_thread) return;
    if ((pause_flag || reverse_flag) && refuseOnGpuFault()) return;   // 再生を始めるほうだけ断る（止めるほうは通す）
    if (pause_flag || reverse_flag) { setPlayIntent(true);  emit send_manual_resumeplayback(); }
    else {
        setPlayIntent(false);
        emit send_manual_pause();
        flushPresentQueue(true);   // 待っていたコマを出して止める（出し切るまで待つと止まるのが遅れる）
    }
}

void PlayerController::stop()
{
    if (!run_decode_thread) return;
    setRangeStartFrame(0);
    setRangeEndFrame(VideoInfo.max_framesNo);
    range_pushed_play_ = false;
    setPlayIntent(false);
    clearSeekHold();
    emit send_manual_slider(0);
}

void PlayerController::reverse()
{
    if (!run_decode_thread) return;
    flushPresentQueue(true);
    setPlayIntent(true);
    emit send_manual_reverse();
}

void PlayerController::stepBack()    { jumpBy(false); }
void PlayerController::stepForward() { jumpBy(true); }

void PlayerController::jumpBy(bool forward)
{
    if (!run_decode_thread) return;
    setPlayIntent(false);
    emit send_manual_pause();

    // 起点は表示中の番号（シーク中なら目標）。連打しても前の目標から進む
    const int base = frameNo();

    switch (g_AppSettings.frame_jump_mode) {
    case JUMP_MODE_SECOND: {
        const int d = int(VideoInfo.fps * g_AppSettings.jumpValueSecond);
        highResSeek(forward ? base + d : base - d);
        break;
    }
    case JUMP_MODE_FRAME:
        if (g_AppSettings.jumpValueFrame == 1) {
            if (forward) emit send_manual_go1frame();
            else         emit send_manual_back1frame();
        } else {
            const int d = g_AppSettings.jumpValueFrame;
            highResSeek(forward ? base + d : base - d);
        }
        break;
    case JUMP_MODE_TARGETFRAME:
        highResSeek(g_AppSettings.jumpValueFrameNo);
        break;
    }
}

void PlayerController::toRangeStart()
{
    if (!run_decode_thread) return;
    setPlayIntent(false);
    emit send_manual_pause();
    highResSeek(VideoInfo.start_range_framesNo);
}

void PlayerController::toRangeEnd()
{
    if (!run_decode_thread) return;
    setPlayIntent(false);
    emit send_manual_pause();
    highResSeek(VideoInfo.end_range_framesNo);
}

void PlayerController::cutStart()
{
    if (!run_decode_thread) return;
    emit send_manual_pause();
    setPlayIntent(false);
    const int f = frameNo();
    setRangeStartFrame(f);
    range_pushed_play_ = false;
    highResSeek(f);
}

void PlayerController::cutEnd()
{
    if (!run_decode_thread) return;
    emit send_manual_pause();
    setPlayIntent(false);
    const int f = frameNo();
    setRangeEndFrame(f);
    range_pushed_play_ = false;
    highResSeek(f);
}

// 再生位置は再生範囲の中に収める
void PlayerController::scrub(int frame)
{
    if (!run_decode_thread) return;
    setPlayIntent(false);
    clearSeekHold();
    emit send_manual_slider(std::clamp(frame, range_start_, range_end_));
}

void PlayerController::scrubRelease(int frame)
{
    if (!run_decode_thread) return;
    setPlayIntent(false);
    highResSeek(std::clamp(frame, range_start_, range_end_));
}

// 範囲を狭めて再生位置が外に出たら、つまみ側へ押し出す（ドラッグ中は軽いシーク、離したら rangeDragFinished で確定）
void PlayerController::pushPlayIntoRange()
{
    int target = FrameNo;
    if (range_pushed_play_) target = pushed_frame_;   // まだデコードが追いついていない
    const int clamped = std::clamp(target, range_start_, range_end_);
    if (clamped == target) return;

    range_pushed_play_ = true;
    pushed_frame_ = clamped;
    FrameNo = clamped;            // 表示は先に動かす（デコード結果で上書きされる）
    setPlayIntent(false);
    clearSeekHold();
    emit frameChanged();
    emit send_manual_slider(clamped);
}

void PlayerController::rangeDragFinished()
{
    if (!run_decode_thread || !range_pushed_play_) return;
    range_pushed_play_ = false;
    highResSeek(pushed_frame_);
}

void PlayerController::highResSeek(int frame)
{
    // 送る番号はそのまま（丸めはデコーダ）。表示はデコーダが丸める先に合わせる
    seek_target_ = std::clamp(frame, range_start_, range_end_);
    seek_hold_ = (seek_target_ != FrameNo);
    if (seek_hold_) seekHoldTimer_.start();
    emit frameChanged();
    emit send_manual_high_res_slider(frame);
}

void PlayerController::clearSeekHold()
{
    seekHoldTimer_.stop();
    if (!seek_hold_) return;
    seek_hold_ = false;
    emit frameChanged();
}

void PlayerController::setPlayIntent(bool on)
{
    if (play_intent_ == on) return;
    play_intent_ = on;
    if (!on && render_active_) {
        render_active_ = false;
        steady_play_frames_ = 0;
        emit stateChanged();
    }
}

void PlayerController::setRangeStartFrame(int frame)
{
    if (!run_decode_thread) return;
    frame = std::clamp(frame, 0, range_end_);
    range_start_ = frame;
    emit rangeChanged();
    emit send_manual_range_start_slider(frame);
    pushPlayIntoRange();
}

void PlayerController::setRangeEndFrame(int frame)
{
    if (!run_decode_thread) return;
    frame = std::clamp(frame, range_start_, VideoInfo.max_framesNo);
    range_end_ = frame;
    emit rangeChanged();
    emit send_manual_range_end_slider(frame);
    pushPlayIntoRange();
}

// ==============================================================
// UI の通知（表示のペースの最中は描画を積んだ直後に出す。docs/RENDER_CORE.md 5）
// ==============================================================

bool PlayerController::pacingActive() const
{
    return !presentQueue_.empty() || (engine_ && !engine_->backFree());
}

// UI の通知を描画を積んだ直後まで待たせるか: 表示のペースの最中か、拍で描いている間（RENDER_CORE.md 5）
bool PlayerController::uiPaced() const
{
    return pacingActive() || (engine_ && engine_->heartbeatOn());
}

void PlayerController::deferUi(int what)
{
    if (!uiPaced() || (pendingUi_ & what)) {
        pendingUi_ &= ~what;
        emitUi(what);
        return;
    }
    pendingUi_ |= what;
}

void PlayerController::emitUi(int what)
{
    // 印（GuiActivity）: QML の評価にかかる時間を通知ごとに測る。次の描画がどの通知を写したかも記録する（ui_flushed）
    if (what & UiPerf) { GuiActivity::Scope g("emitPerf"); GuiActivity::noteUi(1); emit perfChanged(); }
    if (what & UiInfo) {
        { GuiActivity::Scope g("emitInfo"); GuiActivity::noteUi(2); emit infoChanged(); }
        if ((++infoTicks_ & 1) == 0) { GuiActivity::Scope g("emitSample"); GuiActivity::noteUi(4); emit infoSampleTick(); }   // 1 秒ごと
    }
}

void PlayerController::flushDeferredUi()
{
    const int w = pendingUi_;
    pendingUi_ = 0;
    if (w) emitUi(w);
}

// この拍の描画を積んだ直後（drawIssued）: 次の拍まで GUI スレッドが空いているので、止めておいた UI の通知を出す
void PlayerController::onDrawIssuedUi()
{
    GuiActivity::Scope gui("uiFlush");
    if (perfDue_) { perfDue_ = false; collectPerf(); }
    flushDeferredUi();
}

// ==============================================================
// 性能 HUD・動画情報
// ==============================================================

// 性能 HUD の集計を取り出して QML へ（perfTimer_ の 500ms ごと。表示のペースの最中は描画の直後 = onDrawIssuedUi）
void PlayerController::collectPerf()
{
    GuiActivity::Scope gui("perfCollect");
    if (!engine_) return;
    QVariantMap m;
    {
        GuiActivity::Scope g2("perfTake");
        m = engine_->perf().take();
    }
    // 安定して順方向に再生している間だけ更新する。それ以外は直前の値を出したまま（frozen で知らせる）
    if (!render_active_ || reverse_flag) {
        if (!perf_.isEmpty() && !perf_.value("frozen").toBool()) {
            perf_["frozen"] = true;
            emit perfChanged();
        }
        return;
    }
    m["fps"]      = engine_->fps;                                       // 描画 fps（1 秒平均）
    // 目標 = 動画の fps × 再生速度（動画情報の「描画フレームレート」と同じ）。持ち時間 = 1 フレームに使える時間
    const double target = VideoInfo.fps * (speed() > 0 ? speed() : 1.0);
    m["videoFps"] = target;
    m["budget"]   = target > 0 ? 1000.0 / target : 0.0;
    m["encoding"] = encode_state == STATE_ENCODING;
    // デコードに使っている GPU の NVDEC 使用率（info_thread が 1 秒ごとに更新）。表示用 GPU が先頭。
    //   nvdecs: [{id, dec}]、nvdec: その最大（-1 = なし）
    {
        std::vector<int> ids{ g_openglDeviceID };
        const bool gpuDecode = fileOpen() && dynamic_cast<nvgpudecode*>(decodestream) != nullptr;
        if (gpuDecode)
            for (int id : VideoInfo.tile_gpu)
                if (std::find(ids.begin(), ids.end(), id) == ids.end()) ids.push_back(id);
        QVariantList list;
        int mx = -1;
        // tiles: その GPU が受け持つタイル数、engines: NVDEC の基数（0 = 不明）。HUD の上限の目安に使う
        std::map<int, int> tiles;
        if (gpuDecode) for (int id : VideoInfo.tile_gpu) tiles[id]++;
        for (int id : ids)
            for (const GPUInfo& g : g_GPUInfo)
                if (g.deviceID == id) {
                    const auto e = VideoInfo.gpu_nvdecs.find(id);
                    list << QVariantMap{ {"id", id}, {"dec", g.Decoder_Usage},
                                         {"tiles", tiles.count(id) ? tiles[id] : 0},
                                         {"engines", e != VideoInfo.gpu_nvdecs.end() ? e->second : 0} };
                    mx = std::max(mx, g.Decoder_Usage);
                }
        m["nvdecs"] = list;
        m["nvdec"]  = mx;
    }
    perf_ = m;
    deferUi(UiPerf);   // 表示のペースの最中は描画の直後（onDrawIssuedUi）に出す
}

QVariantMap PlayerController::buildVideoInfo() const
{
    QVariantMap m;
    m["fileName"]      = QString::fromStdString(VideoInfo.Name);
    m["decoder"]       = QString::fromStdString(VideoInfo.Codec);
    // decode_mode の "Decode GPU: …" の行（マルチ GPU デコードの割り振り）は別の項目にする
    {
        QStringList mode, gpu;
        for (const QString& line : VideoInfo.decode_mode.split('\n', Qt::SkipEmptyParts)) {
            if (line.startsWith("Decode GPU:")) gpu << line.mid(11).trimmed();
            else                                mode << line.trimmed();
        }
        m["decodeMode"] = mode.join('\n');
        m["decodeGpu"]  = gpu.join('\n');   // 空 = 1 枚の GPU（項目を出さない）
    }
    m["tileCols"]      = std::max(1, VideoInfo.width_scale);    // タイルの列数・行数（タイル分割でなければ 1）
    m["tileRows"]      = std::max(1, VideoInfo.height_scale);
    const QSize s      = engine_ ? engine_->displaySize() : QSize();
    m["width"]         = s.width();
    m["height"]        = s.height();
    m["fps"]           = VideoInfo.fps;
    m["maxFrame"]      = VideoInfo.max_framesNo;
    m["frameNo"]       = frameNo();
    m["hasAudio"]      = VideoInfo.audio;
    m["audioChannels"] = VideoInfo.audio_channels;
    {   // 画素形式 ＋ YUV の色の行列とレンジ（"8bit 4:2:0 · BT.601（推定） · Full" など。RGB の素材には付けない）
        QString px = srcPixel_.isEmpty() ? QString("%1bit").arg(VideoInfo.bitdepth) : srcPixel_;
        if (!px.contains("RGB")) {
            px += QString(" · %1").arg(yuvMatrixName(VideoInfo.yuv_matrix));
            if (VideoInfo.color_guessed) px += tr("（推定）");
            if (VideoInfo.yuv_full_range) px += " · Full";
        }
        m["pixel"] = px;
    }
    // 音声: "AAC LC · 48 kHz · 6ch → 2ch"（ダウンミックスしているときは元と再生のチャンネル数）
    QString audio = srcAudio_;
    if (srcAudioCh_ > 0) {
        audio += (audio.isEmpty() ? "" : " · ") + QString("%1ch").arg(srcAudioCh_);
        if (VideoInfo.audio_channels > 0 && VideoInfo.audio_channels != srcAudioCh_)
            audio += QString(" → %1ch").arg(VideoInfo.audio_channels);
    }
    m["audio"]         = audio;
    m["renderFps"]     = engine_ ? engine_->fps : 0.0;
    m["bitDepth"]      = VideoInfo.bitdepth;
    // Process / Render Depth: "処理 / 表示"（例 "16bit / 10bit → 8bit"）。
    //   処理: 8bit 経路 = 8bit、10bit 経路 = 16bit。表示: 映像の深さと色バッファの小さい方。
    //   → の後: 画面合成・モニター出力がそれより浅いときだけ付ける（詳細は QML_UI_CORE.md 5）
    {
        const bool hi = engine_ && engine_->highBitDepth();
        QString disp = "-";
        if (displayBits_ > 0) {
            const int app = std::min(displayBits_, hi ? 10 : 8);
            int shown = app;
            const bool bypass = composed_ == 0 || (deepColor_ && displayBits_ >= 10);
            if (!bypass && compBits_ > 0)        shown = std::min(shown, compBits_);
            if (outputBits_ > 0)                 shown = std::min(shown, outputBits_);
            disp = QString("%1bit").arg(app);
            if (shown < app) disp += QString(" → %1bit").arg(shown);
        }
        m["renderDepth"] = QString("%1bit / %2").arg(hi ? 16 : 8).arg(disp);
    }
    // vsync（NVIDIA ドライバの「垂直同期」設定。起動時に決めたもの。DisplayProbe::vsyncPolicy）
    {
        m["vsync"] = g_vsync_text;
    }
    return m;
}

// 表示用の GPU 名（CUDA 必須アプリなので先頭の "NVIDIA " は省く）
static QString displayGpuName(QString name)
{
    name = name.trimmed();
    if (name.startsWith(QLatin1String("NVIDIA "), Qt::CaseInsensitive))
        name.remove(0, 7);
    return name;
}

QVariantList PlayerController::buildGpus() const
{
    QVariantList list;
    for (const GPUInfo& g : g_GPUInfo) {
        QVariantMap m;
        m["id"]       = g.deviceID;
        m["name"]     = displayGpuName(g.deviceName);
        m["sm"]       = QString("sm_%1%2").arg(g.CC_major).arg(g.CC_minor);
        m["usage"]    = g.GPU_Usage;          // 全体（3D・CUDA・NVENC・NVDEC のうち最大）
        m["g3d"]      = g.Graphics3D_Usage;   // -1 = 取れない環境
        m["cuda"]     = g.Cuda_Usage;         // -1 = 取れない環境
        m["dec"]      = g.Decoder_Usage;
        m["memUsed"]  = g.Memory_Usage;
        m["memMax"]   = g.Max_Memory_Usage;
        m["primary"]  = (g.deviceID == g_openglDeviceID);
        list << m;
    }
    return list;
}

QVariantMap PlayerController::videoInfo() const
{
    if (videoInfoGen_ != infoGen_) { videoInfoCache_ = buildVideoInfo(); videoInfoGen_ = infoGen_; }
    return videoInfoCache_;
}

QVariantList PlayerController::gpus() const
{
    if (gpusGen_ != infoGen_) { gpusCache_ = buildGpus(); gpusGen_ = infoGen_; }
    return gpusCache_;
}

int PlayerController::maxFrames() const
{
    return run_decode_thread ? VideoInfo.max_framesNo : 0;
}

QString PlayerController::formatFrames(int frames) const
{
    if (VideoInfo.fps <= 0.0) return "00:00";
    const double t = frames / VideoInfo.fps;
    const int h = int(t / 3600);
    const int m = (int(t) % 3600) / 60;
    const int s = int(std::fmod(t, 60.0));
    return (VideoInfo.max_hour > 0) ? QString::asprintf("%02d:%02d:%02d", h, m, s)
                                    : QString::asprintf("%02d:%02d", m, s);
}

QVariantMap PlayerController::histogram() const
{
    return engine_ ? engine_->histStats() : QVariantMap();
}

QObject* PlayerController::gaussianKernel() const  { return gaussKernel_; }
QObject* PlayerController::averagingKernel() const { return avgKernel_; }
QObject* PlayerController::mediaInfo() const       { return mediaInfo_; }

void PlayerController::showProperties()
{
    if (!run_decode_thread || !mediaInfo_) return;
    mediaInfo_->open(QString::fromStdString(VideoInfo.Path));
}

// ==============================================================
// 表示・フィルタ・再生設定
// ==============================================================

void PlayerController::setInfoVisible(bool on)
{
    if (g_AppSettings.videoInfo_flag == on) return;
    g_AppSettings.videoInfo_flag = on;
    emit displayChanged();
    emit infoChanged();
}

void PlayerController::setPerfVisible(bool on)
{
    if (g_AppSettings.perf_hud == on) return;
    g_AppSettings.perf_hud = on;
    applyPerf();
    emit displayChanged();
}

void PlayerController::applyPerf()
{
    const bool on = g_AppSettings.perf_hud && engine_;
    if (engine_) engine_->perf().setEnabled(on);
    if (on) perfTimer_.start();
    else  { perfTimer_.stop(); perfDue_ = false; perf_.clear(); emit perfChanged(); }
}

void PlayerController::setHistVisible(bool on)
{
    if (g_AppSettings.histgram_flag == on) return;
    g_AppSettings.histgram_flag = on;
    emit displayChanged();
}

void PlayerController::setGaussian(bool on)
{
    noteConvPass(ConvPass::Gaussian, on);
    if (g_AppSettings.gaussianfilterEnabled == on) return;
    g_AppSettings.gaussianfilterEnabled = on;
    if (engine_) engine_->filter_change_flag = true;
    emit filterChanged();
}

void PlayerController::setSobel(bool on)
{
    noteConvPass(ConvPass::Sobel, on);
    if (g_AppSettings.sobelfilterEnabled == on) return;
    g_AppSettings.sobelfilterEnabled = on;
    if (engine_) engine_->filter_change_flag = true;
    emit filterChanged();
}

void PlayerController::setAveraging(bool on)
{
    noteConvPass(ConvPass::Averaging, on);
    if (g_AppSettings.averagingfilterEnabled == on) return;
    g_AppSettings.averagingfilterEnabled = on;
    if (engine_) engine_->filter_change_flag = true;
    emit filterChanged();
}

void PlayerController::setZebra(bool on)
{
    if (g_AppSettings.zebraEnabled == on) return;
    g_AppSettings.zebraEnabled = on;
    if (engine_) engine_->filter_change_flag = true;
    emit filterChanged();
}

void PlayerController::setImageAdjust(bool on)
{
    if (g_AppSettings.colorEnabled == on) return;
    g_AppSettings.colorEnabled = on;
    if (engine_) engine_->filter_change_flag = true;
    emit filterChanged();
}

void PlayerController::setColorCorrect(bool on)
{
    if (g_AppSettings.rgbEnabled == on) return;
    g_AppSettings.rgbEnabled = on;
    if (engine_) engine_->filter_change_flag = true;
    emit filterChanged();
}

void PlayerController::setEyedropper(bool on)
{
    if (g_AppSettings.eyedropperEnabled == on) return;
    g_AppSettings.eyedropperEnabled = on;
    if (!on && engine_) engine_->setPickRequest(-1, -1);   // 毎フレームの読み取りを止める
    emit filterChanged();
    emit pickChanged();
}

QVariantMap PlayerController::pick() const
{
    return engine_ ? engine_->lastPick() : QVariantMap();
}

QVariantMap PlayerController::pickPixel(double nx, double ny)
{
    if (!engine_) return {};
    if (!run_decode_thread || encode_state != STATE_NOT_ENCODE) { engine_->setPickRequest(-1, -1); return {}; }
    const QSize s = engine_->displaySize();
    if (s.isEmpty()) return {};
    // 位置を渡すだけ。実際の読み取りは描画フレームごとに VideoEngine が行う
    if (nx < 0 || ny < 0 || nx >= 1 || ny >= 1) { engine_->setPickRequest(-1, -1); emit pickChanged(); }   // 映像の外・停止
    else engine_->setPickRequest(int(nx * s.width()), int(ny * s.height()));
    return engine_->pickResult();
}

void PlayerController::setTileSeam(bool on)
{
    if (g_AppSettings.seamEnabled == on) return;
    g_AppSettings.seamEnabled = on;
    if (engine_) engine_->filter_change_flag = true;
    emit filterChanged();
}

void PlayerController::setCompare(bool on)
{
    if (g_AppSettings.compareEnabled == on) return;
    g_AppSettings.compareEnabled = on;
    if (engine_) engine_->filter_change_flag = true;
    emit filterChanged();
}

void PlayerController::setToneCurve(bool on)
{
    if (g_AppSettings.curveEnabled == on) return;
    g_AppSettings.curveEnabled = on;
    if (engine_) engine_->filter_change_flag = true;
    emit filterChanged();
}

QVariantList PlayerController::curves() const
{
    QVariantList all;
    for (int i = 0; i < 4; ++i) {
        QVariantList pts;
        for (const QPoint& p : ToneCurve::parse(g_AppSettings.curve_pts[i]))
            pts << QVariantMap{ {"x", p.x()}, {"y", p.y()} };
        all << QVariant(pts);
    }
    return all;
}

void PlayerController::setCurvePoints(int ch, const QVariantList& list)
{
    if (ch < 0 || ch > 3) return;
    QVector<QPoint> pts;
    for (const QVariant& v : list) {
        const QVariantMap m = v.toMap();
        pts << QPoint(qRound(m.value("x").toDouble()), qRound(m.value("y").toDouble()));
    }
    const QString s = ToneCurve::serialize(ToneCurve::normalize(pts));
    if (s == g_AppSettings.curve_pts[ch]) return;
    g_AppSettings.curve_pts[ch] = s;
    if (engine_) engine_->filter_change_flag = true;
    emit filterChanged();
}

void PlayerController::resetCurve(int ch)
{
    if (ch < 0 || ch > 3) return;
    g_AppSettings.curve_pts[ch] = ToneCurve::serialize(ToneCurve::identity());
    if (engine_) engine_->filter_change_flag = true;
    emit filterChanged();
}

void PlayerController::resetAllCurves()
{
    for (int i = 0; i < 4; ++i) g_AppSettings.curve_pts[i] = ToneCurve::serialize(ToneCurve::identity());
    if (engine_) engine_->filter_change_flag = true;
    emit filterChanged();
}

QVariantList PlayerController::curveLut(int ch) const
{
    QVariantList out;
    if (ch < 0 || ch > 3) return out;
    const auto l = ToneCurve::lut(ToneCurve::parse(g_AppSettings.curve_pts[ch]));
    for (float v : l) out << double(v * 255.0f);
    return out;
}

void PlayerController::setChannelView(bool on)
{
    if (g_AppSettings.channelEnabled == on) return;
    g_AppSettings.channelEnabled = on;
    if (engine_) engine_->filter_change_flag = true;
    emit filterChanged();
}

void PlayerController::resetImageAdjust()
{
    const AppSettings def;
    g_AppSettings.color_brightness = def.color_brightness;
    g_AppSettings.color_contrast   = def.color_contrast;
    g_AppSettings.color_shadows    = def.color_shadows;
    g_AppSettings.color_highlights = def.color_highlights;
    g_AppSettings.color_gamma100   = def.color_gamma100;
    if (engine_) engine_->filter_change_flag = true;
    emit filterChanged();
}

void PlayerController::resetColorCorrect()
{
    const AppSettings def;
    g_AppSettings.color_saturation  = def.color_saturation;
    g_AppSettings.color_temperature = def.color_temperature;
    g_AppSettings.color_tint        = def.color_tint;
    for (int i = 0; i < 3; ++i) {
        g_AppSettings.rgb_gain[i]     = def.rgb_gain[i];
        g_AppSettings.rgb_offset[i]   = def.rgb_offset[i];
        g_AppSettings.rgb_gamma100[i] = def.rgb_gamma100[i];
    }
    if (engine_) engine_->filter_change_flag = true;
    emit filterChanged();
}

QVariantMap PlayerController::filterParams() const
{
    const AppSettings& a = g_AppSettings;
    return {
        {"sobelMode",        a.sobel_mode},
        {"peakingThreshold", a.peaking_threshold},
        {"peakingColor",     a.peaking_color},
        {"zebraHighOn",      a.zebra_high_on},
        {"zebraHighLevel",   a.zebra_high_level},
        {"zebraLowOn",       a.zebra_low_on},
        {"zebraLowLevel",    a.zebra_low_level},
        {"gaussianMode",     a.gaussian_mode},
        {"sharpenAmount",    a.sharpen_amount},
        {"channelMode",      a.channel_mode},
        {"compareDir",       a.compare_dir},
        {"seamGrid",         a.seam_grid},
        {"eyedropperMode",   a.eyedropper_mode},
        {"seamHighlight",    a.seam_highlight},
        {"seamThreshold",    a.seam_threshold},
        {"seamGridColor",    a.seam_grid_color},
        {"seamHighlightColor", a.seam_highlight_color},
        {"comparePos",       a.compare_pos10},     // 0.1% 単位（0..1000）
        {"brightness",       a.color_brightness},
        {"contrast",         a.color_contrast},
        {"shadows",          a.color_shadows},
        {"highlights",       a.color_highlights},
        {"gamma100",         a.color_gamma100},
        {"saturation",       a.color_saturation},
        {"temperature",      a.color_temperature},
        {"tint",             a.color_tint},
        {"gainR",   a.rgb_gain[0]},     {"gainG",   a.rgb_gain[1]},     {"gainB",   a.rgb_gain[2]},
        {"offsetR", a.rgb_offset[0]},   {"offsetG", a.rgb_offset[1]},   {"offsetB", a.rgb_offset[2]},
        {"gammaR",  a.rgb_gamma100[0]}, {"gammaG",  a.rgb_gamma100[1]}, {"gammaB",  a.rgb_gamma100[2]},
    };
}

void PlayerController::setFilterParam(const QString& key, const QVariant& value)
{
    AppSettings& a = g_AppSettings;
    if      (key == "sobelMode")        a.sobel_mode        = std::clamp(value.toInt(), 0, 1);
    else if (key == "peakingThreshold") a.peaking_threshold = std::clamp(value.toInt(), 0, 100);
    else if (key == "peakingColor")     a.peaking_color     = std::clamp(value.toInt(), 0, 4);
    else if (key == "zebraHighOn")      a.zebra_high_on     = value.toBool();
    else if (key == "zebraHighLevel")   a.zebra_high_level  = std::clamp(value.toInt(), 0, 100);
    else if (key == "zebraLowOn")       a.zebra_low_on      = value.toBool();
    else if (key == "zebraLowLevel")    a.zebra_low_level   = std::clamp(value.toInt(), 0, 100);
    else if (key == "gaussianMode")     a.gaussian_mode     = std::clamp(value.toInt(), 0, 1);
    else if (key == "sharpenAmount")    a.sharpen_amount    = std::clamp(value.toInt(), 0, 500);
    else if (key == "channelMode")      a.channel_mode      = std::clamp(value.toInt(), 0, 3);
    else if (key == "compareDir")       a.compare_dir       = std::clamp(value.toInt(), 0, 1);
    else if (key == "seamGrid")         a.seam_grid         = value.toBool();
    else if (key == "eyedropperMode")   a.eyedropper_mode   = std::clamp(value.toInt(), 0, 2);
    else if (key == "seamHighlight")    a.seam_highlight    = value.toBool();
    else if (key == "seamThreshold")    a.seam_threshold    = std::clamp(value.toInt(), 1, 64);
    else if (key == "seamGridColor")    a.seam_grid_color   = std::clamp(value.toInt(), 0, 5);
    else if (key == "seamHighlightColor") a.seam_highlight_color = std::clamp(value.toInt(), 0, 5);
    else if (key == "comparePos")       a.compare_pos10     = std::clamp(value.toInt(), 0, 1000);
    else if (key == "brightness")       a.color_brightness  = std::clamp(value.toInt(), -100, 100);
    else if (key == "contrast")         a.color_contrast    = std::clamp(value.toInt(), -100, 100);
    else if (key == "shadows")          a.color_shadows     = std::clamp(value.toInt(), -100, 100);
    else if (key == "highlights")       a.color_highlights  = std::clamp(value.toInt(), -100, 100);
    else if (key == "gamma100")         a.color_gamma100    = std::clamp(value.toInt(), 10, 300);
    else if (key == "saturation")       a.color_saturation  = std::clamp(value.toInt(), 0, 200);
    else if (key == "temperature")      a.color_temperature = std::clamp(value.toInt(), -100, 100);
    else if (key == "tint")             a.color_tint        = std::clamp(value.toInt(), -100, 100);
    // R/G/B: キーの最後の 1 文字でチャンネルを決める（gainR / offsetG / gammaB など）
    else if ((key.startsWith("gain") || key.startsWith("offset") || key.startsWith("gamma")) && key.size() >= 5
             && QStringLiteral("RGB").contains(key.back())) {
        const int ch = QStringLiteral("RGB").indexOf(key.back());
        if      (key.startsWith("gain"))   a.rgb_gain[ch]     = std::clamp(value.toInt(), 0, 200);
        else if (key.startsWith("offset")) a.rgb_offset[ch]   = std::clamp(value.toInt(), -100, 100);
        else                               a.rgb_gamma100[ch] = std::clamp(value.toInt(), 10, 300);
    }
    else return;
    if (engine_) engine_->filter_change_flag = true;   // 次の描画で uniform を送り直す
    emit filterChanged();
}

int PlayerController::jumpValue() const
{
    switch (g_AppSettings.frame_jump_mode) {
    case JUMP_MODE_FRAME:       return g_AppSettings.jumpValueFrame;
    case JUMP_MODE_TARGETFRAME: return g_AppSettings.jumpValueFrameNo;
    default:                    return g_AppSettings.jumpValueSecond;
    }
}

void PlayerController::setJumpMode(int mode)
{
    if (mode < JUMP_MODE_SECOND || mode > JUMP_MODE_TARGETFRAME) return;
    if (g_AppSettings.frame_jump_mode == mode) return;
    g_AppSettings.frame_jump_mode = mode;
    emit jumpChanged();
}

// ジャンプの値を範囲に丸める
void PlayerController::setJumpValue(int value)
{
    const bool open = run_decode_thread && VideoInfo.fps > 0;
    const int  maxF = VideoInfo.max_framesNo;

    switch (g_AppSettings.frame_jump_mode) {
    case JUMP_MODE_SECOND:
        if (value < 1) value = 1;
        if (open && value > maxF / VideoInfo.fps) value = int(maxF / VideoInfo.fps);
        g_AppSettings.jumpValueSecond = value;
        break;
    case JUMP_MODE_FRAME:
        if (value < 1) value = 1;
        if (open && value > maxF) value = maxF;
        g_AppSettings.jumpValueFrame = value;
        break;
    case JUMP_MODE_TARGETFRAME:
        if (value < 0) value = 0;
        if (open && value > maxF) value = maxF;
        g_AppSettings.jumpValueFrameNo = value;
        break;
    }
    emit jumpChanged();
}

QString PlayerController::jumpLabel(bool forward) const
{
    switch (g_AppSettings.frame_jump_mode) {
    case JUMP_MODE_FRAME:
        return QString("%1%2f").arg(forward ? "+" : "-").arg(g_AppSettings.jumpValueFrame);
    case JUMP_MODE_TARGETFRAME:
        return QString("#%1").arg(g_AppSettings.jumpValueFrameNo);
    default:
        return QString("%1%2s").arg(forward ? "+" : "-").arg(g_AppSettings.jumpValueSecond);
    }
}

void PlayerController::setSpeed(double ratio)
{
    if (ratio <= 0.0) return;
    g_AppSettings.video_speed_ratio = ratio;
    if (fpsstream) fpsstream->change_speed(g_AppSettings.video_speed_ratio * VideoInfo.fps);
    emit speedChanged();
}

void PlayerController::setVolume(int value)
{
    value = std::clamp(value, 0, 100);
    if (g_AppSettings.audio_volume == value) return;
    g_AppSettings.audio_volume = value;   // audio_decode が読む
    emit volumeChanged();
}

// ==============================================================
// スクリーンショット・デコード設定
// ==============================================================

void PlayerController::screenshot()
{
    if (!run_decode_thread || !engine_) return;
    engine_->screenshot_flag = true;
    setControlsEnabled(false);
    emit screenshotStateChanged(true);

    connect(engine_, &VideoEngine::screenshot_finished, this, [this]() {
        setControlsEnabled(true);
        emit screenshotStateChanged(false);
    }, Qt::SingleShotConnection);
}

void PlayerController::openDecodeSettings()
{
    if (!decodeSettings_) return;
    // GPU デコード中ならそのタイル数で割り振りの見込みを出す（CPU デコードの前の値が残らないよう種類も見る）
    const bool gpuDecode = fileOpen() && dynamic_cast<nvgpudecode*>(decodestream) != nullptr;
    const int tiles = (gpuDecode && !VideoInfo.tile_gpu.empty()) ? int(VideoInfo.tile_gpu.size()) : 0;
    decodeSettings_->open(tiles, tiles > 0 ? QString::fromStdString(VideoInfo.Codec) : QString());
}

// デコード設定の反映: 今のファイルを開き直し、開き終わったら今のフレームへ戻す（init_decodethread_complete）
void PlayerController::reopenForDecodeSettings()
{
    if (!fileOpen() || g_AppSettings.decode_path.isEmpty()) return;
    reopen_frame_ = FrameNo;
    openFile(QUrl::fromLocalFile(g_AppSettings.decode_path));
}

void PlayerController::openScreenshotSettings()
{
    if (!shotSettings_) return;
    if (fileOpen() && !controls_enabled_) return;   // 保存中・高精度シーク中は開かない（QML もボタンを無効にしている）
    shotSettings_->setSourceHighBit(engine_ && engine_->highBitDepth());   // 10bit の動画のときだけ 10bit を選べる
    shotSettings_->open();   // QML 側は opened() で画面を出す
}

// ==============================================================
// スレッド（刻み・情報）
// ==============================================================

void PlayerController::start_fps_thread(double target_fps)
{
    if (fpsstream) return;
    fpsstream = new fps_thread(target_fps);
    fps_view_thread = new QThread;
    fpsstream->moveToThread(fps_view_thread);
    connect(fpsstream, &fps_thread::fps_signal, decodestream, &decode_thread::processFrame, Qt::UniqueConnection);
    fpsstream->start();
}

// エンコード中はタイマー駆動を外し、ハンドシェイク駆動に一本化する
void PlayerController::set_fps_driving(bool on)
{
    if (!fpsstream || !decodestream) return;
    if (on)
        connect(fpsstream, &fps_thread::fps_signal, decodestream, &decode_thread::processFrame, Qt::UniqueConnection);
    else
        disconnect(fpsstream, &fps_thread::fps_signal, decodestream, &decode_thread::processFrame);
}

void PlayerController::stop_fps_thread()
{
    if (!fps_view_thread || !fpsstream) return;

    fpsstream->stop();
    fpsstream->wait();          // run() のループが抜けるのを待つ
    fps_view_thread->quit();
    fps_view_thread->wait();

    delete fpsstream;
    delete fps_view_thread;
    fps_view_thread = nullptr;
    fpsstream = nullptr;
}

void PlayerController::start_info_thread()
{
    infostream = new info_thread;
    infostream->start();
}

void PlayerController::stop_info_thread()
{
    if (!infostream) return;
    infostream->quit();
    infostream->wait();
    delete infostream;
    infostream = nullptr;
}

// ==============================================================
// エンコード
// ==============================================================

void PlayerController::openEncodeSettings()
{
    if (!run_decode_thread || !encoder_) return;
    if (refuseOnGpuFault()) return;

    // 閉じたときに戻る位置を覚えておく（エンコードで再生位置が範囲の終端まで進むため）
    flushPresentQueue(true);   // 表示のペースの待ち行列を空けてから止める
    resume_frame_   = frameNo();
    resume_playing_ = play_intent_ && !pause_flag && !reverse_flag;

    setEncodeState(STATE_ENCODE_READY);

    // ここから先はタイマー駆動を切り離す（二重駆動の防止）
    set_fps_driving(false);
    setPlayIntent(false);
    emit send_manual_pause();

    encoder_->setSourceHighBit(engine_->highBitDepth());   // 10bit 経路なら 10bit 出力を選べる
    // 書き出すコマ数は範囲の両端を含む（開始〜終了）。以前は 1 少なく、完了時に「599 / 599」と出ていた（実際は 600）
    encoder_->prepare(VideoInfo.end_range_framesNo - VideoInfo.start_range_framesNo + 1);
    emit encodeSettingsOpened();
}

void PlayerController::start_encode()
{
    if (!run_decode_thread) return;
    qDebug() << "エンコード開始";

    QElapsedTimer timer;
    timer.start();

    wasCanceled = false;
    connect(encoder_, &EncodeController::encodeStopRequested, this, [this]() {
        wasCanceled = true;
    }, Qt::SingleShotConnection);
    connect(decodestream, &decode_thread::decode_end, this, [this]() {
        wasCanceled = true;
    }, Qt::SingleShotConnection);
    connect(this, &PlayerController::decode_please, decodestream,
            &decode_thread::receve_decode_flag, Qt::SingleShotConnection);

    set_fps_driving(false);
    setEncodeState(STATE_ENCODING);   // ここで VideoEngine がエンコーダを作る（失敗は encode_error）
    engine_->MinFrame = VideoInfo.start_range_framesNo;
    engine_->MaxFrame = VideoInfo.end_range_framesNo;

    emit send_manual_high_res_slider(VideoInfo.start_range_framesNo);
    emit send_manual_resumeplayback();

    // 起動キックは再生状態にしてから 1 回だけ
    emit decode_please();

    // 前回のエラーで残った完了の接続は外す（エラーで終わると encode_finished は来ない）
    disconnect(encodeFinishedConn_);
    encodeFinishedConn_ = connect(engine_, &VideoEngine::encode_finished, this, [this, timer]() {
        wasCanceled = true;
        emit send_manual_pause();

        setEncodeState(STATE_ENCODE_READY);
        emit frameChanged();

        const double seconds = timer.nsecsElapsed() / 1e9;
        encoder_->encodeEnded(QString::number(seconds, 'f', 3) + " 秒", engine_->lastEncodeFrames());
    }, Qt::SingleShotConnection);

    // 進捗の更新（イベントを回しながら待つ。GUI スレッドを止めている: README 3-5）
    while (true) {
        encoder_->setProgress(engine_->encode_FrameCount);
        if (wasCanceled) {
            engine_->MaxFrame = slider_No;
            break;
        }
        if (engine_->encode_FrameCount > (engine_->MaxFrame - engine_->MinFrame))
            break;
        QCoreApplication::processEvents();
    }
    // エンコードはここで終わり。エンコーダをすぐ閉じる（次のコマが来るのを待たない。
    //   キャンセル後に再生が止まるとエンコーダが残り、次の開始で使い回されて不正アクセスになった）。
    //   完了の通知（encode_finished）は閉じたときに 1 回。もう閉じていれば何もしない
    engine_->stopEncode();

    // 閉じる確認で「はい」だった: ファイルを閉じ終えたので窓を閉じる（このループを抜けてから。Queued）
    if (quitAfterEncode_)
        QMetaObject::invokeMethod(this, [this] { emit quitRequested(); }, Qt::QueuedConnection);
}

// 書き出し中に閉じる操作が来たら閉じずに確認を出す。書き出しのループは GUI スレッドでイベントを回しながら待つので、
//   そのまま閉じると窓だけ消えて、見えないまま最後まで書き出してから終わっていた（docs/ENCODE_CORE.md 3）
bool PlayerController::allowWindowClose()
{
    if (encode_state != STATE_ENCODING) return true;
    if (!quitAfterEncode_) emit closeConfirmRequested();   // 「はい」の後（中断を待っている間）はもう聞かない
    return false;
}

void PlayerController::cancelEncodeAndQuit()
{
    if (encode_state != STATE_ENCODING) {   // 確認を出している間に書き出しが終わっていた
        emit quitRequested();
        return;
    }
    quitAfterEncode_ = true;
    if (encoder_) encoder_->cancel();   // いつものキャンセルと同じ（start_encode のループを抜け、ファイルを閉じる）
    wasCanceled = true;
}

void PlayerController::encode_error_handler(const QString& error)
{
    wasCanceled = true;
    emit send_manual_pause();

    setEncodeState(STATE_ENCODE_READY);
    if (engine_) engine_->encode_FrameCount = 0;

    disconnect(encodeFinishedConn_);   // この回の完了は来ない

    qWarning() << "[PlayerController] encode error:" << error;
    // 設定画面の中に出す（文言は save_encode / VideoEngine が作る。VRAM 不足・空き不足などは理由を含む）
    if (encoder_)
        encoder_->encodeFailed(error);
}

void PlayerController::setEncodeState(int state)
{
    encode_state = state;
    if (decodestream) decodestream->encode_state = state;
    if (engine_) engine_->encode_mode(state);
    emit stateChanged();
}

void PlayerController::finished_encode()
{
    // エンコード中に設定画面を閉じたら、状態を戻す前にエンコーダを閉じる
    //   （完了の通知で状態が ENCODE_READY に書かれるので、その後で NOT_ENCODE にする）
    if (engine_) engine_->stopEncode();
    if (fpsstream) fpsstream->change_speed(g_AppSettings.video_speed_ratio * VideoInfo.fps);
    setEncodeState(STATE_NOT_ENCODE);
    emit frameChanged();          // エンコード中に止めていた表示をまとめて更新
    emit infoChanged();

    if (!run_decode_thread) return;

    // 通常再生に戻すのでタイマー駆動を復帰させる
    set_fps_driving(true);

    // 設定を開いた時点のフレームへ戻し、再生状態も開く前に合わせる
    if (resume_frame_ >= 0)
        highResSeek(resume_frame_);
    resume_frame_ = -1;
    if (resume_playing_) { setPlayIntent(true);  emit send_manual_resumeplayback(); }
    else                 { setPlayIntent(false); emit send_manual_pause(); }
    emit decode_please();
}
