#include "src/qmlui/player/playercontroller.h"
#include "src/main/fps_thread.h"
#include "src/info/info_thread.h"
#include "src/info/logfile_control.h"
#include "src/videoprocess/decode_thread.h"
#include "src/qmlui/engine/videoengine.h"
#include "src/qmlui/diag/guiactivity.h"
#include "src/qmlui/settings/encodecontroller.h"
#include "src/qmlui/settings/screenshotsettings.h"
#include "src/qmlui/settings/decodesettings.h"
#include "src/qmlui/settings/filterkernel.h"
#include "src/qmlui/mediaprobe.h"

#include <QDebug>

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
    // トーンカーブは SDR 用と HDR 用で別: 素材が替わったら欄の中身も替える
    connect(this, &PlayerController::stateChanged, this, [this] {
        if (curveHdr_ == hdrSource()) return;
        curveHdr_ = !curveHdr_;
        emit filterChanged();
    });
    connect(this, &PlayerController::stateChanged, this, &PlayerController::tryRequestedOpen, Qt::QueuedConnection);

    // 性能 HUD: 0.5 秒ごとに集計を QML へ（毎コマ通知すると描画が増えて計測を乱す。RENDER_CORE.md 5）
    perfTimer_.setInterval(500);
    connect(&perfTimer_, &QTimer::timeout, this, [this] {
        // 表示のペースの最中は集計も描画を積んだ直後へ（onDrawIssuedUi）
        if (uiPaced()) { perfDue_ = true; return; }
        collectPerf();
    });

    filterSpeedTimer_.setInterval(1000);
    connect(&filterSpeedTimer_, &QTimer::timeout, this, &PlayerController::checkFilterSpeed);
    filterSpeedTimer_.start();

    infoTimer_.setInterval(500);
    connect(&infoTimer_, &QTimer::timeout, this, [this] {
        GuiActivity::Scope gui("infoTimer");
        // エンコード中は動画情報も更新しない（後ろは隠れている）
        if (g_AppSettings.videoInfo_flag && encode_state != STATE_ENCODING) deferUi(UiInfo);
        updateSceneNit();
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
    connect(engine_, &VideoEngine::uploadBeforeDraw, this, [this] { tryPresent(); }, Qt::DirectConnection);
    // この拍の描画を積んだ後（upload の後）: UI の定期更新を出す（onDrawIssuedUi）
    connect(engine_, &VideoEngine::drawIssued, this, &PlayerController::onDrawIssuedUi, Qt::QueuedConnection);
    // HDR 素材かどうかが変わった（開いた・素材の種類を変えた）
    connect(engine_, &VideoEngine::hdrSourceChanged, this, [this] { emit stateChanged(); emit filterChanged(); emit infoChanged(); }, Qt::QueuedConnection);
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
