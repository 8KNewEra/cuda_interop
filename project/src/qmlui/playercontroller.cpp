#include "src/qmlui/playercontroller.h"
#include "src/qmlui/videoengine.h"
#include "src/qmlui/guiactivity.h"
#include "src/qmlui/guistallsampler.h"
#include "src/qmlui/gpumemlog.h"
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
#include <QMessageBox>
#include <QDebug>
#include <cmath>
#include <algorithm>
#include <utility>
#include <memory>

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

PlayerController::PlayerController(QObject* parent)
    : QObject(parent)
{
    // ini は GPU 情報の突き合わせより先に読む（MainWindow と同じ順序）
    logFile = new logfile_control();

    // 高精度シークで目標のコマが来なかった場合（範囲外への指定など）の保険
    seekHoldTimer_.setSingleShot(true);
    //   通常はデコーダの「重い処理の終了」通知で外す。これは最後の保険なので長め
    //   （16K の高精度シークは 1 秒を超えることがある）
    seekHoldTimer_.setInterval(10000);
    connect(&seekHoldTimer_, &QTimer::timeout, this, [this] { clearSeekHold(); });

    // 表示のペース: 裏が空かないまま（最小化などで描画が止まっている）待ち続けないための保険
    presentTimer_.setSingleShot(true);
    presentTimer_.setInterval(100);
    connect(&presentTimer_, &QTimer::timeout, this, [this] { tryPresent(true); });
    // リフレッシュより速い再生: データが揃うのを見直す（docs/DECODE_CORE.md 3.6）
    readyPollTimer_.setSingleShot(true);
    readyPollTimer_.setInterval(1);
    readyPollTimer_.setTimerType(Qt::PreciseTimer);
    connect(&readyPollTimer_, &QTimer::timeout, this, [this] { tryPresent(false); });

    // videoInfo / gpus の作り置きを捨てる合図（QML の接続より先に張るので、QML が読む前に進む）
    connect(this, &PlayerController::infoChanged,  this, [this] { ++infoGen_; });
    connect(this, &PlayerController::stateChanged, this, [this] { ++infoGen_; });

    // 性能 HUD: 0.5 秒ごとに集計を取り出して QML へ（毎フレーム通知すると描画が増えて計測を乱す）。
    //   0.25 秒ごとだった頃は、1 回の更新（集計 1.4〜2.2ms ＋ QML の評価 2.4〜3.5ms ＋ 次の描画が約 3ms 長くなる）が拍・描画と
    //   重なって、240Hz・2 vblank ごとで描き始めが遅れたコマの多くを占めていた（2026-11-29）
    perfTimer_.setInterval(500);
    connect(&perfTimer_, &QTimer::timeout, this, [this] {
        // 表示のペースの最中は集計も描画の直後へ（onDrawIssuedUi）。集計（PerfMeter::take と GPU 情報）に 1.4〜2.2ms かかり、
        //   タイマーの時刻のまま行うと拍が GUI スレッドに届くのが遅れていた（2026-11-29）
        if (uiPaced()) { perfDue_ = true; return; }
        collectPerf();
    });

    // 計測（診断）: 止めたデコーダの片付けの間、GUI スレッドが塞がったかを測る（onDecoderRetired で出す）
    retireProbe_.setInterval(5);
    retireProbe_.setTimerType(Qt::PreciseTimer);
    stallSampler_ = std::make_unique<GuiStallSampler>();   // GUI スレッドで作る（このスレッドを測る）
    connect(&retireProbe_, &QTimer::timeout, this, [this] {
        stallSampler_->beat();
        const qint64 now = mono_now_ns();
        const qint64 gap = now - retireProbeLastNs_;
        if (gap > retireProbeMaxNs_) {
            retireProbeMaxNs_   = gap;
            retireProbeMaxAtNs_ = retireProbeLastNs_ - retireStartNs_;
            const GuiActivity::Blame b = GuiActivity::blame(retireProbeLastNs_, now);
            retireProbeBlame_ = QString("印 %1 %2ms（中 %3 %4ms）・印のない処理 %5ms")
                                    .arg(b.top ? b.top : "-").arg(b.topMs, 0, 'f', 1)
                                    .arg(b.child ? b.child : "-").arg(b.childMs, 0, 'f', 1)
                                    .arg(b.otherMs, 0, 'f', 1);
        }
        retireProbeLastNs_ = now;
    });

    infoTimer_.setInterval(500);
    connect(&infoTimer_, &QTimer::timeout, this, [this] {
        GuiActivity::Scope gui("infoTimer");
        // エンコード中は動画情報も更新しない（後ろは隠れている）
        if (g_AppSettings.videoInfo_flag && encode_state != STATE_ENCODING) deferUi(UiInfo);
    });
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
    connect(engine_, &VideoEngine::encode_error, this,
            &PlayerController::encode_error_handler, Qt::QueuedConnection);
    connect(engine_, &VideoEngine::histogramChanged, this, &PlayerController::histogramChanged);
    // 表示のペース: コマが画面に入ったら待たせていた HUD / 動画情報の通知を出す。
    //   Queued: 画面に入った知らせの中（PresentHost の処理の途中）で QML を動かさない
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
    if (g_AppSettings.gaussianfilterEnabled == on) return;
    g_AppSettings.gaussianfilterEnabled = on;
    if (engine_) engine_->filter_change_flag = true;
    emit filterChanged();
}

void PlayerController::setSobel(bool on)
{
    if (g_AppSettings.sobelfilterEnabled == on) return;
    g_AppSettings.sobelfilterEnabled = on;
    if (engine_) engine_->filter_change_flag = true;
    emit filterChanged();
}

void PlayerController::setAveraging(bool on)
{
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

void PlayerController::allFiltersOff()
{
    g_AppSettings.gaussianfilterEnabled  = false;
    g_AppSettings.sobelfilterEnabled     = false;
    g_AppSettings.averagingfilterEnabled = false;
    g_AppSettings.zebraEnabled           = false;
    g_AppSettings.colorEnabled           = false;
    g_AppSettings.rgbEnabled             = false;
    g_AppSettings.channelEnabled         = false;
    g_AppSettings.compareEnabled         = false;
    g_AppSettings.seamEnabled            = false;
    g_AppSettings.eyedropperEnabled      = false;
    g_AppSettings.curveEnabled           = false;
    if (engine_) engine_->filter_change_flag = true;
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

// MainWindow::get_jump_value と同じ範囲に丸める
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
// 情報表示
// ==============================================================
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

// ==============================================================
// UI の定期更新を表示のペースの空き時間に寄せる
//   表示のペースの最中に HUD / 動画情報の通知をタイマーの時刻のまま出すと、QML の評価（数 ms）が upload の時刻に重なって
//   タイマーが遅れたり（5→3 vblank）、追加の描画が 1 つの vblank に 3〜4 回重なって swap が 10〜16ms 止まったり（6→2。以前の Qt の窓）した。
//   印だけ付けて、この拍の描画を積んだ直後（drawIssued → onDrawIssuedUi）に出す。印が付いたまま次の刻みが来たら（コマが出ていない）その場で出す
// ==============================================================
bool PlayerController::pacingActive() const
{
    return !presentQueue_.empty() || (engine_ && !engine_->backFree());
}

// UI の定期更新を描画の直後まで待たせるか: 表示のペースの最中か、拍で描いている（描画の直後の知らせ drawIssued が来る）。
//   pacingActive（待ち行列にコマがある・裏のコマがまだ表に入っていない）だけで見ていた頃は、2 vblank ごとで一番新しいコマだけを
//   出すとき、コマとコマの間はどちらも偽になるので、多くの更新が待たずにタイマーの時刻のまま出て、拍と重なっていた
//   （性能 HUD の QML の評価 1〜7.5ms で拍が GUI スレッドに届くのが遅れた 21 回のうち 16 回。2026-11-29）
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

// この拍の描画を積んだ直後（VideoEngine::drawIssued。次のコマの upload の後）: 次の描画の拍まで GUI スレッドが空いているので、
//   止めておいた性能 HUD の集計と UI の定期更新をここで出す。以前はコマが画面に入った知らせ（framePresented）で出していたが、
//   その知らせは vblank のちょうどその時に届くので次の拍と重なり、QML の評価（2.4〜3.5ms）で拍が GUI スレッドに届くのが遅れて
//   描き始めが締め切りに遅れていた（240Hz・2 vblank ごとで遅れたコマの 4 割。2026-11-29）
void PlayerController::onDrawIssuedUi()
{
    GuiActivity::Scope gui("uiFlush");
    if (perfDue_) { perfDue_ = false; collectPerf(); }
    flushDeferredUi();
}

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
    // 再生中（安定して順方向に再生している間）だけ更新する。シーク・コマ送り・一時停止・逆再生の間は
    //   集計を捨てて、直前の再生の値を出したままにする（段が出たり消えたりしてちらつくため）。HUD には frozen で知らせる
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
    // デコードに使っている GPU の NVDEC 使用率（info_thread が 1 秒ごとに更新）。gpus は動画情報が
    //   出ている間しか通知されないので、HUD 用にここで直接読む。表示用 GPU が先頭
    //   nvdecs: [{id, dec}]（マルチ GPU デコードなら複数）、nvdec: その最大（上限 fps の目安に使う。-1 = なし）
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
    m["pixel"]         = srcPixel_.isEmpty() ? QString("%1bit").arg(VideoInfo.bitdepth) : srcPixel_;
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
    // Process / Render Depth: "処理 / 表示"。例 "16bit / 10bit"、途中で落ちていれば "16bit / 10bit → 8bit"
    //   処理: 8bit 経路（RGBA8）= 8bit、10bit 経路（RGBA16）= 16bit
    //   表示（アプリの出力）: 映像の中身の深さ（8bit 素材 8 / 10bit 素材 10）とウィンドウの色バッファの小さい方。
    //     色バッファは起動時に 10bit で固定（実行中に形式は変えられない）なので、8bit 素材は中身どおり 8bit と出す
    //   → の後: 画面に出るまでに一番浅くなる段（画面合成・モニター出力）がアプリの出力より浅いときだけ付ける。
    //     画面合成は「通っているとき」だけ数える（全画面で直接出しているときは関係ない。不明なら通るとみなす）。
    //     通常の SDR デスクトップは 8bit で合成するので、ウィンドウ表示は 10bit → 8bit になる。
    //     HDR / 自動カラー管理が有効なら合成は FP16 なので落ちない。値は DisplayProbe（displayprobe.h）が渡す
    //     NVIDIA の Deep color が有効で色バッファが 10bit なら、ドライバが合成の外で 10bit のまま出すので合成は数えない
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

QObject* PlayerController::gaussianKernel() const  { return gaussKernel_; }
QObject* PlayerController::averagingKernel() const { return avgKernel_; }
QObject* PlayerController::mediaInfo() const       { return mediaInfo_; }

void PlayerController::showProperties()
{
    if (!run_decode_thread || !mediaInfo_) return;
    mediaInfo_->open(QString::fromStdString(VideoInfo.Path));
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

QVariantMap PlayerController::histogram() const
{
    return engine_ ? engine_->histStats() : QVariantMap();
}

// ==============================================================
// ファイル
// ==============================================================
bool PlayerController::isSupportedFile(const QUrl& url) const
{
    const QString ext = QFileInfo(url.toLocalFile()).suffix().toLower();
    return ext == "mp4" || ext == "avi" || ext == "mkv" || ext == "mov";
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
    dlg->setNameFilter(tr("動画ファイル (*.mp4 *.avi *.mkv *.mov)"));
    // 計測（診断）: ファイルを選んでからダイアログが閉じ終わるまでの GUI スレッドの時間。
    //   ファイルの切り替えで GUI スレッドが約 0.3 秒止まり、その間に印のある処理がなかった（2026-12-03）。
    //   Windows のネイティブのダイアログは別スレッドで動き、閉じるときに GUI スレッドがそのスレッドを待つ（最大 500 ms）ので、それかを確かめる
    auto selectedNs = std::make_shared<qint64>(0);
    connect(dlg, &QFileDialog::fileSelected, this, [this, selectedNs](const QString& filePath) {
        *selectedNs = mono_now_ns();
        openFile(QUrl::fromLocalFile(filePath));
        qDebug().noquote() << QString("[open] ファイルのダイアログ: 選んだファイルを開く処理（openFile） %1 ms")
                                  .arg((mono_now_ns() - *selectedNs) / 1e6, 0, 'f', 1);
    });
    connect(dlg, &QDialog::finished, this, [selectedNs](int) {
        if (*selectedNs == 0) return;   // 選ばずに閉じた
        qDebug().noquote() << QString("[open] ファイルのダイアログ: 閉じた（finished）。選んでから %1 ms")
                                  .arg((mono_now_ns() - *selectedNs) / 1e6, 0, 'f', 1);
    });
    connect(dlg, &QObject::destroyed, this, [selectedNs]() {
        if (*selectedNs == 0) return;
        qDebug().noquote() << QString("[open] ファイルのダイアログ: 片付いた（destroyed）。選んでから %1 ms")
                                  .arg((mono_now_ns() - *selectedNs) / 1e6, 0, 'f', 1);
    });
    dlg->open();
}

void PlayerController::openFile(const QUrl& url)
{
    GuiActivity::Scope gui("openFile");
    const QString filePath = url.isLocalFile() ? url.toLocalFile() : url.toString();
    if (!isSupportedFile(QUrl::fromLocalFile(filePath))) {
        QMessageBox::warning(nullptr, tr("非対応フォーマット"), tr("非対応フォーマットです"), QMessageBox::Ok);
        return;
    }
    qDebug() << "Open file:" << filePath;
    openNs_ = mono_now_ns();
    logMemory("開く前");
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
    play_time_ = "00:00";
    srcPixel_.clear();
    srcAudio_.clear();
    srcAudioCh_ = 0;
    range_start_ = range_end_ = 0;
    emit frameChanged();
    emit rangeChanged();
    emit stateChanged();
}

// 映像の画素形式の概要: "10bit 4:2:0 · PQ" など
//   9bit 以上の素材は 10bit 経路（RGBA16）で処理する（画像保存は PNG / TIFF が 16bit、書き出しは HEVC / AV1 で 10bit）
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

// GPU デコードできるか（MainWindow::canUseGpuDecode と同じ判定）
//   MainWindow 版と違い、どの分岐でも avformat_close_input で必ず閉じる
//   ついでに動画情報に出す映像・音声の概要（srcPixel_ / srcAudio_）もここで読む
bool PlayerController::canUseGpuDecode(const QString& filename)
{
    srcPixel_.clear();
    srcAudio_.clear();
    srcAudioCh_ = 0;
    const QByteArray path = filename.toUtf8();
    AVFormatContext* fmt = nullptr;
    if (avformat_open_input(&fmt, path.constData(), nullptr, nullptr) < 0)
        return false;

    bool ok = false;
    if (avformat_find_stream_info(fmt, nullptr) >= 0) {
        for (unsigned i = 0; i < fmt->nb_streams; i++) {
            const AVCodecParameters* par = fmt->streams[i]->codecpar;
            if (par->codec_type != AVMEDIA_TYPE_VIDEO) continue;
            if (par->codec_id == AV_CODEC_ID_H264)
                ok = (par->width <= 4096 && par->height <= 4096);
            else if (par->codec_id == AV_CODEC_ID_HEVC || par->codec_id == AV_CODEC_ID_AV1)
                ok = (par->width <= 8192 && par->height <= 8192);
            srcPixel_ = describePixel(par);
            break;
        }
        const int ai = av_find_best_stream(fmt, AVMEDIA_TYPE_AUDIO, -1, -1, nullptr, 0);
        if (ai >= 0) {
            const AVCodecParameters* par = fmt->streams[ai]->codecpar;
            srcAudio_   = describeAudio(par);
            srcAudioCh_ = par->ch_layout.nb_channels;
        }
    }
    avformat_close_input(&fmt);
    return ok;
}

void PlayerController::start_decode_thread(const QString& filePath)
{
    if (run_decode_thread) return;
    // 前のファイルの後始末（デコーダ・表示側）が全部終わってから開く（tryStartPending が呼び直す）
    if (retiringDecoders_ > 0 || engineReleasing_) {
        pendingOpenPath_ = filePath;
        return;
    }

    QElapsedTimer probeTimer;
    probeTimer.start();
    const bool gpuOk = canUseGpuDecode(filePath);
    qDebug().noquote() << QString("[open] 開く前の確認（canUseGpuDecode、GUI スレッド）: %1 ms")
                              .arg(probeTimer.nsecsElapsed() / 1e6, 0, 'f', 1);
    if (gpuOk) {
        decodestream = new nvgpudecode(filePath);
    } else {
        const QString ext = QFileInfo(filePath).suffix().toLower();
        if (ext == "mp4") {
            decodestream = new cpudecode(filePath);
        } else if (ext == "avi") {
            decodestream = new avidecode(filePath);
        } else {
            QMessageBox::warning(nullptr, tr("ファイルを開けません"), tr("非対応の動画です"), QMessageBox::Ok);
            return;
        }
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
        // 高精度シークの終了。デコーダは最後のコマを送ってからこれを出す（同じスレッドからの
        //   Queued なので順序どおり届く）ので、ここで保持を外せば次の番号は着地したコマになる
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
    // QThread 自体は finished で deleteLater しない。finished はデコーダのデストラクタ（deleteLater。約 0.25 秒）より前に出るので、
    //   GUI スレッドで消すと ~QThread がスレッドの終わりを待ち、片付けの間ずっと GUI スレッドが止まっていた
    //   （2026-12-03。GUI スレッドのスタック: イベントの DeferredDelete → ~QThread → QThread::wait）。
    //   スレッドが本当に終わってから消す（deleteFinishedThreads）

    connect(decodestream, &decode_thread::decode_error, this, [this](const QString& error) {
        closeFile();
        QMetaObject::invokeMethod(this, [error]() {
            QMessageBox::warning(nullptr, tr("デコードエラー"),
                                 tr("デコード中にエラーが発生しました:\n%1").arg(error), QMessageBox::Ok);
        }, Qt::QueuedConnection);
    }, Qt::SingleShotConnection);

    connect(decode__thread, &QThread::started, this, [this]() {
        run_decode_thread = true;
        emit stateChanged();
        QMetaObject::invokeMethod(decodestream, "startProcessing", Qt::QueuedConnection);
    }, Qt::SingleShotConnection);

    decode__thread->start();
}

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
    lastPresentedVNs_ = 0;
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
    QElapsedTimer fpsStopTimer;
    fpsStopTimer.start();
    stop_fps_thread();
    const double fpsStopMs = fpsStopTimer.nsecsElapsed() / 1e6;

    // デコーダは止める合図だけ出し、片付けの終わりは待たない。
    //   片付け（デストラクタ: 音声スレッドの停止、cudaDeviceSynchronize、NVDEC・FFmpeg の解放）はデコードスレッドの上で
    //   QThread::finished → deleteLater のときに走り、16K で約 0.26 秒かかる。GUI スレッドで wait すると、その間
    //   拍・描画・入力が止まり、待機ハンドルの見張り（250 ms）も出ていた（2026-11-30）。
    //   終わりは QObject::destroyed（派生のデストラクタが全部済んだ後に出る）で受け取る
    decodestream->stopProcessing();
    ++retiringDecoders_;
    retireStartNs_ = mono_now_ns();
    deleteFinishedThreads();   // 前に止めたスレッドで、もう終わったものを消す
    retiringThreads_.append(decode__thread);
    connect(decodestream, &QObject::destroyed, this, &PlayerController::onDecoderRetired, Qt::QueuedConnection);
    decode__thread->quit();
    retireProbeLastNs_ = mono_now_ns();
    retireProbeMaxNs_ = retireProbeMaxAtNs_ = 0;
    retireProbeBlame_.clear();
    retireProbe_.start();
    stallSampler_->start();
    qDebug().noquote() << QString("[open] デコーダに止める合図を出した（拍の停止 %1 ms。片付けは待たない）")
                              .arg(fpsStopMs, 0, 'f', 1);

    // デコーダは QThread::finished → deleteLater（デコードスレッドの上で消える）、QThread は deleteFinishedThreads で消す
    decodestream = nullptr;
    decode__thread = nullptr;
    emit stateChanged();
}

// 止めたデコーダの片付けが終わった（デコードスレッドの destroyed。GUI スレッドへ Queued で届く）
void PlayerController::onDecoderRetired()
{
    if (retiringDecoders_ > 0) --retiringDecoders_;
    retireProbe_.stop();
    stallSampler_->stop("前のデコーダの片付けの間");
    qDebug().noquote() << QString("[open] 前のデコーダの片付けが終わった: 止めてから %1 ms（GUI スレッドは待っていない）。"
                                  "その間の GUI スレッド: 5 ms おきのタイマーの間隔 最大 %2 ms（止めてから %3 ms から。%4）")
                              .arg((mono_now_ns() - retireStartNs_) / 1e6, 0, 'f', 1)
                              .arg(retireProbeMaxNs_ / 1e6, 0, 'f', 1)
                              .arg(retireProbeMaxAtNs_ / 1e6, 0, 'f', 1)
                              .arg(retireProbeBlame_.isEmpty() ? QString("-") : retireProbeBlame_);
    deleteFinishedThreads();
    decoderRetireMs_ = (mono_now_ns() - retireStartNs_) / 1e6;
    tryStartPending();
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
    qDebug().noquote() << QString("[open] 前のファイルの後始末が終わった: 開く指示から %1 ms（デコーダ 止めてから %2 ms・表示側 %3 ms）→ 新しいファイルの準備へ")
                              .arg(openNs_ > 0 ? (mono_now_ns() - openNs_) / 1e6 : -1.0, 0, 'f', 1)
                              .arg(decoderRetireMs_, 0, 'f', 1).arg(engineReleaseMs_, 0, 'f', 1);
    logMemory("後始末の後");
    decoderRetireMs_ = engineReleaseMs_ = -1;
    const QString path = std::exchange(pendingOpenPath_, QString());
    start_decode_thread(path);
}

// 止めたデコードスレッドのうち、もう終わったもの（OS のスレッドまで抜けた）の QThread を消す。待たない
//   （wait(0) はスレッドが抜けていれば true。~QThread は終わる途中のスレッドを待つので、抜けたものだけ消す）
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

void PlayerController::init_decodethread_complete()
{
    range_start_ = 0;
    range_end_   = VideoInfo.max_framesNo;
    emit rangeChanged();
    emit stateChanged();
    emit infoChanged();

    qDebug() << "Framerate:" << VideoInfo.fps << "MaxFrames:" << VideoInfo.max_framesNo;

    // 準備がそろうまで再生は始めない（docs/DECODE_CORE.md 3.8）。
    //   以前はここで拍と再生を始めていた。最初のコマのデコードの中で別 GPU の圧縮転送の準備が走り（約 0.6 秒）、
    //   表示側の組も最初のコマが来てから作るので、その間の遅いコマで表示の間隔を 1 → 2 vblank ごとに上げ（戻すまで 0.6 秒）、
    //   音声も 0.25 倍の速さから鳴らし始めていた（2026-12-03）。
    //   ここでは最初のコマを 1 枚だけデコードして止めたまま出す（拍は動かさない。1 回だけ processFrame を呼ぶ）
    logMemory("デコーダの準備の後");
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

// 計測（診断）: GPU のメモリ（全 GPU の使用量と、表示側が持っている組）
void PlayerController::logMemory(const char* when)
{
    qDebug().noquote() << QString("[mem] %1: %2 ／ 表示側: %3")
                              .arg(QString::fromUtf8(when), gpuMemoryText(),
                                   engine_ ? engine_->ringMemoryText() : QString("-"));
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
    qDebug().noquote() << QString("[open] 準備がそろったので再生を始める: 開く指示から %1 ms"
                                  "（デコーダの準備まで %2 ms → 最初のコマまで %3 ms → 組がそろうまで %4 ms）")
                              .arg(ms(openNs_, now), 0, 'f', 1)
                              .arg(ms(openNs_, prepStartNs_), 0, 'f', 1)
                              .arg(ms(prepStartNs_, prepFirstFrameNs_), 0, 'f', 1)
                              .arg(ms(prepStartNs_, prepRingNs_), 0, 'f', 1);
    logMemory("再生を始める");
    // 計測（診断）: 始めた直後のコマごとの出し方と処理に要る時間（[start]）
    startTraceBeginNs_ = now;
    startTraceUntilNs_ = now + kStartTraceNs;
    startWaits_ = {};
    if (engine_) engine_->traceStartup(startTraceUntilNs_);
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

// ==============================================================
// 表示（MainWindow::decode_view と同じ手順）
// ==============================================================
void PlayerController::decode_view(VideoFrame Frame, bool pause, bool reverse)
{
    GuiActivity::Scope gui("decode_view");
    Frame.t_recv_ns = mono_now_ns();   // 表示の計測: GUI が受け取った時刻
    const bool playingBefore = playing();
    const bool reverseBefore = reverse_flag;
    pause_flag   = pause;
    reverse_flag = reverse;

    // 範囲つまみで押し出した後は、実際に表示されたコマを確定位置にする。
    //   押し出しは軽いシークなので狙った番号とずれたコマが出ることがあり、離したときに
    //   狙った番号へ戻すと再生位置が後から動いて見えるため（範囲外のコマは古いので採らない）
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

    // コマ送りでも 1 枚だけ pause=false のフレームが来るので、数枚続いたときだけ
    //   再生中とみなす（止まる側は即反映）。ユーザーが再生を指示していないときは数えない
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
        // リフレッシュより速い再生: 表示は vblank ごとに「データが揃った一番新しいコマ」を出す（揃っていないコマは裏に描かない）。
        //   それより古いコマは upload せずに捨てて返事をする。デコードは再生速度の刻み（fps_thread）で進み、デコーダが
        //   追いつかなければ上限の速さで回る（vsync オフと同じ）。データの遅れ（約 20ms）は待ち行列の 3 枚とリング 8 段で吸収する
        // デコーダが送らずに捨てたコマ（表示に回らないコマ。g_display_queue_busy）もデコードの速さと捨てた数に入れる
        capArrivals_ += 1 + Frame.decode_skipped;             // デコードの速さ（notePresentedForCap）
        ++sumArrived_;                                        // 10 秒のまとめ（notePacingSummary）
        sumDecSkipped_ += Frame.decode_skipped;
        if (decodeCapFps_ > 0 && !capApplied_) applyDecodeCap();   // 一時停止・シークの明け: 覚えた上限を戻す
        Frame.paced_dropped = uint8_t(std::min<int>(Frame.decode_skipped, 255));
        if (overRefresh_) {
            // データが揃ったコマから出す。待ち行列は「揃った一番新しいコマ」とそれより新しい未着のコマ（最大 3 枚。
            //   デコーダの先行の上限 = nvgpudecode::max_decode_ahead）。古いコマは pruneOverRefreshQueue が捨てて返事をする
            presentQueue_.push_back(Frame);
            pruneOverRefreshQueue();
            tryPresent();   // 終わりに syncDecodeSkip
            return;
        }
        if (presentQueue_.size() >= 2) {
            // デコードの先行は 2 枚までなので来ないはず。来たら古い方を捨てて枠を守る
            //   （リフレッシュより速い再生から移った直後は 3 枚あり得る）。返事は次のデコードを促さない
            qWarning() << "[PlayerController] 表示の待ち行列があふれた。古いコマを捨てる FrameNo =" << presentQueue_.front().FrameNo;
            presentQueue_.pop_front();
            replyDecode(false);
        }
        presentQueue_.push_back(Frame);
        tryPresent();   // 終わりに syncDecodeSkip
        return;
    }
    syncDecodeSkip();
    // 待ち行列を使わない経路（一時停止・シーク・逆再生・エンコード・高速再生など）へ移るときは空ける。
    //   一時停止のコマ（pause = true）は入力テクスチャを描き直すだけなので、待っていた最後のコマを出しておく
    flushPresentQueue(pause_flag && encode_state == STATE_NOT_ENCODE);

    // 1 表示フレームにつき 1 本だけ接続する（リング追い越し防止）
    connect(this, &PlayerController::decode_please, decodestream,
            &decode_thread::receve_decode_flag, Qt::SingleShotConnection);

    showFrame(Frame);

    // OpenGL へ画像を渡して描画。一時停止中は再描画だけ（フィルタ変更・画像保存用）。すぐ出す（出してよい時刻なし）
    engine_->setNextRelease(0);
    if (!pause_flag && encode_state != STATE_ENCODE_READY) {
        engine_->upload(Frame);
    } else if (encode_state == STATE_NOT_ENCODE) {
        engine_->rerender(Frame);
    }

    if (encode_state != STATE_ENCODE_READY)
        emit decode_please();
}

void PlayerController::showFrame(const VideoFrame& f)
{
    FrameNo = f.FrameNo;
    play_time_ = (VideoInfo.max_hour > 0)
                     ? QString::asprintf("%02d:%02d:%02d", f.hour, f.minute, f.second)
                     : QString::asprintf("%02d:%02d", f.minute, f.second);
    slider_No = f.FrameNo;
    // エンコード中は後ろの画面（スライダー・時刻・動画情報）を更新しない。
    //   毎フレーム通知するとシーングラフが描き直して NVENC と GPU を取り合う。
    //   終わったら finished_encode() でまとめて 1 回通知する
    if (encode_state != STATE_ENCODING)
        emit frameChanged();
}

// ==============================================================
// 表示のペース（vblank に合わせて出す。docs/DECODE_CORE.md 3.6）
//
//   描画は PresentHost（GUI スレッド）。engine は表示の組を 2〜4 組の輪で持ち、ここは書く組があり処理を始める時刻になったら
//   次のコマを裏に処理しておき、出してよい sync の回数 G（setNextReleaseGen）を付ける。sync の回数 = vblank の拍の回数。
//   描画の sync（VideoItem::updatePaintNode → VideoEngine::syncFront）は、G より前には表に入れない。
//   再生中は拍（VideoEngine::setHeartbeat → onVblankTick）で、出してよいコマがある vblank だけ描く。
//   待つコマ（plannedGen_）は、その vblank の描画を積んだ後（vblankDrawIssued）に処理するので、描画が処理の後ろに並ばない。
//
//   どのコマを出すかは以前と同じ:
//     ・コマ k の理想の表示時刻 = 起点 ＋ k × 1 コマの長さ（計算で決まる。測った時刻の揺れが入らない）。それに一番近い vblank が V
//     ・起点 = 最初のコマが届いた時刻 ＋ max(1 コマ, 25ms か 2 コマの短い方)。キーフレームのデコードの遅れは待ち行列が吸収する
//     ・V は前のコマの vblank より後、今から間に合う一番早い vblank 以降。遅れていれば理想の時刻を過ぎたコマを upload せずに捨てる
//     ・リフレッシュより速い再生は、デコードを再生速度の刻みに任せ（デコーダが追いつかなければ上限の速さ）、vblank ごとに
//       そのとき一番新しいコマを 1 枚出す。出さないコマは decode_view で捨てて返事をする（待ち行列は 1 枚。リングの勘定は変わらない）
//   使わない: 一時停止・シーク・コマ送り・逆再生・エンコード、vsync オフ・高速（ドライバの「垂直同期」。届いたらすぐ描く）、
//            vblank の時刻が取れないとき、CUDA_VIEWER_PACING=0
// ==============================================================
bool PlayerController::updatePacingInner(const char*& why)
{
    if (pacingEnv_ < 0) {
        bool ok = false;
        const int v = qEnvironmentVariableIntValue("CUDA_VIEWER_PACING", &ok);
        pacingEnv_ = ok ? (v != 0 ? 1 : 0) : 1;
        if (!pacingEnv_) qDebug() << "[PlayerController] 表示のペースを使わない（CUDA_VIEWER_PACING=0）";
    }
    if (!pacingEnv_ || !engine_) { why = "CUDA_VIEWER_PACING=0"; return false; }
    if (!g_vsync_paced) { why = "vsync オフ・高速（ドライバ）"; return false; }               // vsync オフ・高速（ドライバの設定）: 届いたらすぐ描く（ティアリングは覚悟）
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
    // 1 コマの長さ: デコードの上限が掛かっていればその速さで（刻みもその速さ）。上限がリフレッシュまで下がれば、
    //   リフレッシュより速い再生ではなく通常のペース（待ち行列 2 枚と理想の時刻）になり、届き方のばらつきを吸収する
    const double fps = decodeCapFps_ > 0 ? std::min(target, decodeCapFps_) : target;
    const qint64 dur = qint64(1e9 / fps);
    // リフレッシュより速い再生か: 1 コマが、出せる間隔（vblank × 表示の間隔 presentEveryN_）の 0.95 倍より短い。
    //   表示の間隔が 2 以上なら、リフレッシュより遅い再生でも出せる速さを超えることがある（240Hz・間隔 2 で 240fps の再生 = 4 倍速）。
    //   そのときも出せない分はデコーダが送らずに捨てる（以前はリフレッシュとだけ比べ、出せないコマもデコード・転送・展開してから
    //   表示の前で捨てていた。16K の 4 倍速で約 84 コマ/秒、表示用 GPU の 1 割強が無駄だった）
    const bool over = dur < qint64(per * presentEveryN_ * 0.95);
    overRefresh_ = over;
    if (dur != pacedFrameDurNs_) {               // 再生速度（またはデコードの上限）が変わったら起点を取り直す
        pacedFrameDurNs_ = dur;
        nextIdealNs_ = 0;
    }
    return true;
}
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
            qDebug().noquote() << QString("[pacing] %1: 目標 %2fps（上限 %3）、1 コマ %4ms、リフレッシュ %5Hz")
                                  .arg(mode == 2 ? QString("出せる速さより速い再生（%1 vblank ごとに一番新しいコマを出す。出ないコマはデコーダが捨てる）").arg(presentEveryN_)
                                                : QString("通常のペース（理想の時刻）"))
                                  .arg(target, 0, 'f', 2).arg(decodeCapFps_ > 0 ? QString::number(decodeCapFps_, 'f', 1) : QString("なし"))
                                  .arg(pacedFrameDurNs_ / 1e6, 0, 'f', 3).arg(hz, 0, 'f', 2);
        else if (pacingLogMode_ > 0)
            qDebug().noquote() << QString("[pacing] 表示のペースを使わない: %1").arg(QString::fromUtf8(why));
        pacingLogMode_  = mode;
        pacingLogDurNs_ = on ? pacedFrameDurNs_ : 0;
    }
    if (on && engine_) engine_->setPacingDiag(VideoInfo.fps * (speed() > 0 ? speed() : 1.0), decodeCapFps_, overRefresh_);
    if (!on && engine_) engine_->setPacingDiag(0, 0, false);
    pacingOn_ = on;
    syncDecodeSkip();
    return on;
}

// ==============================================================
// 表示の間隔（何 vblank ごとに出すか。docs/IMG_PROCESS_CORE.md）
//   決め方: 1 コマに要る時間（VideoEngine::frameCycleMs）が N 周期に収まる一番小さい N。決め打ちの余裕は足さない。
//     1 コマに要る時間 = 拍で描き始めてから次のコマを積んでよくなるまで（その拍の描画を積む）＋ そのコマの処理に要る時間
//     （upload の始めから GPU の処理の終わり。描画を GPU で待つ分を含む）。次のコマは前のコマの描画の後でないと処理しない
//     （描画と処理の順番は GPU で決める。DrawOrderFence）ので、これより短い間隔では次のコマが表に入れない。
//     上げるのは 9 割の値（ほかの測り値と同じ）が収まらないとき（すぐ）、下げるのは直近の最大が 1 つ下に収まるとき（下げてよい状態が
//     presentLowerWaitNs_ 続いてから）。上げる・下げるで見る値が違うので、境目で行き来しない。
//     一時の遅れ（GUI スレッドが塞がって拍が遅れて届く・描画の CPU が一度だけ長い。約 1% のコマ）は上げる理由にしない: 間隔を
//     広げても一時の遅れはなくならず、そのコマが 1 つ遅れるだけで済む。99 パーセンタイル（直近 64 枚の上から 2 番目）で上げていた
//     頃は、それだけで 2 → 3 に上がっては戻るのを繰り返し、表示が 80〜110fps に落ちた（2026-11-29）。
//     処理が予定の sync に間に合わなかったコマがあれば、それでもすぐ 1 つ上げる（notePresentMiss）。
//   測れるまで（ファイルを開いた直後）は 1 コマの GPU の仕事 ＋ 描画（gpuWorkMs ＋ renderGpuMs）で決める。
//   以前の経緯: 1 コマの GPU の仕事 ＋ 描画 で決めていた頃は、描画の後に処理する（直列）ことが入っておらず、240Hz・16K の 4 倍速で
//   3.5ms（1 周期 4.17ms に収まる）から N = 1 を選んだが、実際は拍から描画を積むまで約 2.1ms ＋ 処理に要る時間 約 4.2ms で 1 周期に
//   収まらず、1・2・3 vblank の間隔が混ざって 127〜135fps・再生は約 3.5 倍に落ちた（2026-11-29）。その頃は下げすぎを、
//   表示用 GPU の 3D 使用率（PDH）を今の間隔の倍にして 100% を超えるなら下げない、で止めていた（ドライバ・GPU で意味の違う値で、
//   始めの使用率しだいで N = 1 に落ちたまま戻らなかった）。
//   それより前の経緯: 「間に合えば出す」だけでは、16K のガウシアン 9x9 ＋ 平均化 9x9（GPU の仕事 約 34ms）で 2 vblank と 3 vblank の
//   間隔が不規則に入れ替わって映像ががくがくした。「GPU の仕事 ＋ 1ms が N 周期の 9 割に収まる」は決め打ちの余裕のせいで 240Hz の
//   境目が 2.3〜2.9ms になり 122fps
// ==============================================================

// 表示用 GPU の情報（info_thread が書く。使用率は 1 秒ごと）
static const GPUInfo* displayGpuInfo()
{
    for (const GPUInfo& g : g_GPUInfo)
        if (g.deviceID == g_openglDeviceID) return &g;
    return nullptr;
}

// 下げてから上げるまでが、下げるまで待った長さより短い: 下げたのが早すぎた（境目にいる）ので、次に下げるまでの間を倍に
//   （最大 16 秒。境目で行き来して映像ががくつかない）。下げた後その長さだけ上げずに済んだら、初めの 1 秒に戻す（presentEveryVblanks）
void PlayerController::noteIntervalRaise(qint64 now)
{
    presentLowerSinceNs_ = 0;
    // 下げてすぐ上げた（下げたのが早すぎた = 境目）: 次に下げるまで待つ。待つ長さは初め 0、境目で上げ直すたびに 1 秒 → 倍（最大 16 秒）。
    //   境目で行き来した分だけ待つ（最初から 1 秒待っていた頃は、ファイルを開いた直後や重い処理を外した後の戻りが毎回 1 秒遅れた）
    if (presentLoweredAtNs_ > 0 && now - presentLoweredAtNs_ < std::max(presentLowerWaitNs_, kLowerWaitMinNs))
        presentLowerWaitNs_ = std::clamp(presentLowerWaitNs_ * 2, kLowerWaitMinNs, kLowerWaitMaxNs);
    presentLoweredAtNs_ = 0;
}

int PlayerController::presentEveryVblanks(double perNs, qint64 now)
{
    const double conv = engine_ ? engine_->gpuWorkMs() : -1.0;
    const double expand = std::max(0.0, expandMs_.percentile(0.9, 8));   // 圧縮転送でなければ 0（ログだけ）
    const double draw = engine_ ? std::max(0.0, engine_->renderGpuMs()) : 0.0;
    const double cycUp  = engine_ ? engine_->frameCycleMs(0.9) : -1.0;    // 上げる: 9 割の値（ほかの測り値と同じ）
    const double cycMax = engine_ ? engine_->frameCycleRecentMaxMs() : -1.0;   // 下げる: 直近 16 枚の最大
    const double perMs = perNs / 1e6;
    // 上限は置かない（1 コマに要る時間は 200ms で頭打ち）。以前は 6 で止めていて、240Hz で 1 コマ約 35ms の処理（要るのは 9）が
    //   6 vblank ごとの予定のまま処理が重なり、表示が 9〜16 vblank ごとにばらついて 24fps だった。モニターの周期が短いほど N は大きくなる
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
        // 上げる先: 1 つ上か、下限のうち大きい方。1 コマに要る時間は今の間隔で測った値で、今の間隔が足りないと順番待ちが
        //   積み重なって長く出る（240Hz・16K の 4 倍速で、1 vblank ごとの間に 12.7ms と出て 1 → 4 に上げ、2 に戻るまで約 2 秒
        //   30fps だった。2 で測ると 6〜7ms）。上げた先で測り直して（restartFrameCycle）、まだ足りなければもう 1 つ上げる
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
        // 遅れて上げた分を戻すのは試し: 1 つずつ。最大が 2 つ以上下に収まる（画像処理を外した等）なら重さが変わったので、
        //   初めの 1 秒でそこまで下げる（処理を外したのに戻るのが遅いことがない）
        const bool bigDrop = needDown <= n - 2;
        const bool trial = presentMissRaised_ && !bigDrop && !workChanged_;
        // 1 コマの仕事が変わった直後（測り直した値で決める）は待たない。待つのは境目の揺れを避けるためで、仕事が変わったのは
        //   理由のはっきりした変化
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

// 1 コマの仕事が変わった（画像処理の ON / OFF・カーネルの大きさ・ヒストグラムの表示）: 測り値を取り直し、
//   測れたら待たずにその値で表示の間隔を決める（presentEveryVblanks）。
//   以前は前の仕事で測った値（直近 64 枚）が抜けるまで待ってから、さらに下げるまで待つ長さ（1 秒）待っていたので、
//   重い画像処理を外しても、9 vblank ごと（約 27fps）で 1 コマ 37ms → 2 vblank ごとに戻るまで 1.6〜3.5 秒かかり、
//   途中で 9 → 6 → 5 → 2 と段を踏んでいた（2026-11-29）
void PlayerController::noteWorkChanged()
{
    if (engine_) engine_->restartWorkMeasure();
    workChanged_ = true;
    presentLowerSinceNs_ = 0;
}

// 処理が予定の sync に間に合わず、表に入るのが遅れたコマがあった（missCls 3。VideoEngine::classifyMiss）: すぐ 1 つ上げる。
//   表示側の遅れ（1: 表に入った後に vblank を取りこぼした）と GUI の止まり（2）は、間隔を広げても直らないので上げない
//   （上げていた頃は 240Hz で 2 → 3 → 4 → 5 と上げても遅れが止まらず、fps が乱高下した）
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
    qDebug().noquote() << QString("[pacing] 表示の間隔: %1 → %2 vblank ごと（%3）").arg(presentEveryN_).arg(n).arg(why);
    presentEveryN_ = n;
    presentLowerSinceNs_ = 0;
    presentMissRaised_ = false;
    presentFramesSinceRaise_ = 0;
    if (engine_) engine_->setPlannedPresentInterval(n);
    if (engine_) engine_->restartFrameCycle();   // 1 コマに要る時間は新しい間隔で測り直す（前の間隔の順番待ちを含むので使わない）   // UI だけの更新をまとめる間隔・表示の統計が無いときの取りこぼし
    // 出せる速さ（リフレッシュ ÷ 間隔）が変わったので、リフレッシュより速い再生（デコーダが出ないコマを捨てる）かを決め直す
    updatePacing();
    // 今の区間は前の予定で数えていたので捨てて数え直す。再生の始めは 1 コマに要る時間がまだ測れておらず予定が 1 のまま
    //   なので、重い処理では予定が 3 に上がるまでの約 1 秒が取りこぼし 89% と数えられ、デコードの上限が 60 に下がっていた
    //   （上限が掛かると通常のペースになりデコーダが捨てなくなるので、表示用 GPU の仕事が増えて 3 vblank に収まらず、上限も戻らなかった）
    capWinStartNs_ = 0;
    capBadWins_ = 0;
    // 1 コマの重さが変わった（画像処理の追加・削除）: 覚えたデコードの上限は前の重さで測ったものなので取り直す。
    //   残すと、処理を外しても上限が 10% ずつ戻るのを待つことになり、元の速さに戻るまで約 30 秒かかっていた。
    //   遅れて上げた・それを試しに下げたときは重さは変わっていないので残す
    if (workChanged && decodeCapFps_ > 0) {
        qDebug() << "[pacing] 1 コマの重さが変わったので、デコードの上限を取り直す";
        resetDecodeCap();
        applyDecodeCap();
    }
}

bool PlayerController::frameDataReady(const VideoFrame& f)
{
    if (!f.decode_ready) return true;
    const cudaError_t e = cudaEventQuery(f.decode_ready);
    if (e == cudaSuccess) return true;
    if (e != cudaErrorNotReady) { cudaGetLastError(); return true; }   // 調べられない: 待たずに出す（upload が GPU で待つ）
    return false;
}

// 待ち行列のうち、データが揃った一番新しいコマより古いコマを捨てて返事をする（揃ったコマが先頭に来る）。
//   揃ったコマが 1 枚も無ければ何も捨てない（どれが先に揃うか分からないので、新しい順に 3 枚まで残す）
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

void PlayerController::syncDecodeSkip()
{
    const bool active = pacingOn_ && overRefresh_ && g_vsync_paced && run_decode_thread;
    if (active && engine_) {
        qint64 vb = 0; double per = 0;
        if (engine_->vblankGrid(vb, per) && per > 0) {
            // 出すコマを選ぶ時刻の格子（tryPresent が最後に選んだ時刻 = 出す sync の処理に要る時間前。間隔ごとに来る）。
            //   まだ選んでいなければ vblank の時刻
            g_vblank_anchor_ns.store(pickAnchorNs_ > 0 ? pickAnchorNs_ : vb, std::memory_order_release);
            g_vblank_period_ns.store(int64_t(per * presentEveryN_), std::memory_order_release);   // 出す間隔（表示の間隔の分）
        }
    }
    // 出せる速さより速い再生では、届いたコマはすぐには描かれず、次にコマを選ぶ時刻（間隔ごと。tryPresent）に、そのとき揃った一番新しい
    //   コマが選ばれる。組の輪で書く組はたいてい空いているので、以前の条件（待ち行列にコマがある・裏が埋まっている）では捨てる判断に
    //   入らず、出ないコマも転送・展開していた（16K の 4 倍速・間隔 3 で、届いた 200 コマ/秒・出た 65）。捨てるかはデコーダが、
    //   次に選ぶ時刻までに次のコマも揃うかで決める（can_skip_for_display）
    g_display_back_busy.store(active, std::memory_order_release);
    g_decode_skip_active.store(active, std::memory_order_release);
}


// 裏が空いていれば、待ち行列から次に出すコマを選んで裏に描いておく。
//   force: 裏が空かないまま 100ms 経った（最小化などで描画が止まっている）。まだ出ていないコマを上書きして進める
void PlayerController::tryPresent(bool force)
{
    GuiActivity::Scope gui("tryPresent");
    struct SkipSync { PlayerController* p; ~SkipSync() { p->syncDecodeSkip(); } } skipSync{this};   // 待ち行列が変わる
    const bool tracing = startTracing();
    if (presentQueue_.empty() || !engine_ || !run_decode_thread) {
        if (tracing) ++startWaits_.empty;
        presentTimer_.stop(); readyPollTimer_.stop();
        return;
    }
    if (!engine_->backFree() && !force) {
        if (tracing) ++startWaits_.backBusy;
        if (!presentTimer_.isActive()) presentTimer_.start();
        return;
    }
    presentTimer_.stop();

    // データが揃ったコマだけを裏に描く（どちらのペースでも）。揃っていなければ待つ（1ms おきに見直す）。
    //   揃っていないコマを裏に描くと、表示の GPU の処理がデータを待って vblank に遅れ（入れ替えを見送って同じ絵が続き 30fps、
    //   10bit ではちらつく）、それを見たデコードの上限が等倍まで下がっていた（16K 10bit・4 GPU・圧縮なしでデータが揃うのは
    //   送ってから約 30ms 後）。通常のペースに漏れていて、上限が掛かって通常のペースに移ると 30fps・ちらつきのまま戻らなかった
    if (overRefresh_) pruneOverRefreshQueue();
    if (presentQueue_.empty()) { if (tracing) ++startWaits_.empty; return; }
    if (!force && !frameDataReady(presentQueue_.front())) {
        if (tracing) ++startWaits_.notReady;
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
        lastPresentedVNs_ = 0;
        lastTargetGen_ = 0; pickAnchorNs_ = 0; plannedGen_ = 0;
        return;
    }
    (void)vb;   // 位置は使わない（周期だけ）
    const qint64 iper = qint64(per);
    engine_->setHeartbeat(true);   // 拍: 描くのを vblank の拍で必要なときだけにする（VideoEngine::setHeartbeat）
    // 時計は vblank の拍に揃える: 何回目の sync で表に入れるか（G）で決める。sync g で入ったコマは、その sync の後の
    //   Present で次の vblank に出る。最後の sync（回数 g0、時刻 s0）から先の sync は 1 周期ごとに来るとして数える
    //   （周期は vblank の時計の測り値。使うのは長さだけで、位置（位相）は使わない）。
    //   以前は出してよい時刻を vblank の時計（VblankClock）の位置で決めていて、拍の sync とその時計がずれると入る sync が前後した
    //   （16K のガウシアン＋平均化で 3 vblank ごとのはずが、再生を続けると 2 と 4 の交互になり映像ががくがくした。録画では正常）
    const quint64 g0 = engine_->syncGen();
    const qint64  s0 = engine_->lastSyncNs() > 0 ? engine_->lastSyncNs() : now;
    auto syncAt = [&](quint64 g) { return s0 + qint64(double(qint64(g) - qint64(g0)) * per); };   // sync g の時刻（見込み）
    auto shownAt = [&](quint64 g) { return syncAt(g) + iper; };                                    // sync g で入ったコマが出る時刻
    // 今から描いて間に合う一番早い sync: 処理に要る時間（upload の始めから GPU の処理の終わりまで。順番待ちを含む 99 パーセンタイル。
    //   VideoEngine::readySpanMs）の後の最初の sync。測れるまでは upload（CPU）＋ 0.5ms（間に合わなければ表示側が見送り、間隔を上げる）
    const double spanMs = engine_->readySpanMs();
    const qint64 latencyNs = spanMs > 0 ? qint64(spanMs * 1e6) : qint64(engine_->uploadCpuMs() * 1e6) + 500000;
    quint64 gMin = g0 + quint64(std::max<qint64>(1, qint64(std::ceil(double(now + latencyNs - s0) / per))));
    // 待っていた出す sync（plannedGen_）は、その sync がまだ来ていなければそのまま使う。処理を始める vblank の知らせ
    //   （vblankDrawIssued）が少し遅れて届き、そのとき「今 ＋ 処理に要る時間」が出す sync を越えると、一番早い sync が 1 つ先へ進んで
    //   1 vblank 遅れる（タイマーで待っていた頃、240Hz・2 vblank ごとで 13% のコマが 3 vblank ごとになった）。処理に要る時間は
    //   99 パーセンタイルなので、少し足りなくてもたいてい間に合う（間に合わなければ表示側が見送り、処理の遅れとして間隔を上げる）
    if (plannedGen_ > 0 && plannedGen_ < gMin && syncAt(plannedGen_) > now) gMin = plannedGen_;
    plannedGen_ = 0;

    // 何 vblank ごとに出すか（1 コマの GPU の仕事から。重い処理で 1 周期に収まらないとき、毎回同じ間隔で出す）
    const int everyN = presentEveryVblanks(per, now);
    quint64 G = 0;
    int dropped = 0;
    if (overRefresh_) {
        // リフレッシュより速い再生: 前に入れた sync の N 回後（間に合わなければ今から間に合う一番早い sync）に、
        //   データが揃った一番新しいコマを入れる
        G = gMin;
        if (lastTargetGen_ > 0) G = std::max(G, lastTargetGen_ + quint64(everyN));
        dropped = presentQueue_.front().paced_dropped;   // 先頭 = 揃った一番新しいコマ（pruneOverRefreshQueue）
    } else {
        if (nextIdealNs_ == 0) {
            // 起点 = 届いた時刻 ＋ 遅延（1 コマ、ただし 25ms か 2 コマの短い方以上）。待ち行列は 2 コマまでなので長くしすぎない
            //   データが揃うのを待った（今 = 揃った後）なら今から。届いてから揃うまでの遅れの分、起点を後ろにずらす
            const qint64 recv = presentQueue_.front().t_recv_ns > 0 ? presentQueue_.front().t_recv_ns : now;
            nextIdealNs_ = std::max(now, recv + std::max<qint64>(pacedFrameDurNs_, std::min<qint64>(25000000, 2 * pacedFrameDurNs_)));
        }
        // 理想の時刻に一番近い時刻に出る sync。ただし前に入れた sync の N 回後以降、今から間に合う一番早い sync 以降
        //   （遅れているときは今に合わせ、次のコマの理想の時刻もその時刻に収まれば先頭を捨てる。
        //   理想の時刻だけで決めると、遅れに気付けず 4 倍速が画面 60fps・再生も 60fps のままになった）
        const qint64 k = std::llround(double(nextIdealNs_ - s0) / per) - 1;   // shownAt(g0 + k) が理想の時刻に一番近い
        G = quint64(std::max<qint64>(qint64(g0) + k, 1));
        if (lastTargetGen_ > 0 && G < lastTargetGen_ + quint64(everyN)) G = lastTargetGen_ + quint64(everyN);
        if (G < gMin) G = gMin;
        //   次のコマもデータが揃っているときだけ捨てる（揃っていないコマを裏に描かない）。
        //   捨てたコマの返事は次のデコードを促さない（促すと、捨てるたびにデコードが増え、届く数が表示を上回り続けた）
        while (presentQueue_.size() >= 2 && nextIdealNs_ + pacedFrameDurNs_ <= shownAt(G) + iper / 2
               && frameDataReady(presentQueue_[1])) {
            presentQueue_.pop_front();
            replyDecode(false);
            nextIdealNs_ += pacedFrameDurNs_;
            ++dropped;
        }
    }
    // 出す sync（G）が今から間に合う一番早い sync（gMin）より後なら、まだ処理を始めなくても間に合う: 次の vblank の描画を
    //   GPU に積み終えるまで待つ（VideoEngine::vblankDrawIssued → ここに戻る。そのたびに gMin が進み、G に追いついた vblank で処理する）。
    //   処理（変換・画像処理）は、その vblank の描画の後ろに積まれるので、描画が処理の後ろに並んで vblank に遅れない。
    //   今すぐ処理すると、処理済みのコマを組の数だけ先に抱えて、画面に出るまで（と UI のコマ番号との差）がその分遅れる。
    //   リフレッシュより速い再生では、待つ間に届いたもっと新しいコマを出せる。
    //   G == gMin なら今すぐ（gMin の sync は「今 ＋ 処理に要る時間」より後なので、時刻で比べると必ず待つことになり、
    //   ずっと先送りして映像が止まった）。以前は処理を始める時刻をタイマーで待っていて、描画と処理の積む順は決まっていなかった
    //   描画を待つあいだ（VideoEngine::drawPending: この拍の描画がまだ GPU で終わっていない・処理済みでまだ描いていないコマがある）も、
    //   G == gMin でも待つ。ここへは vblankDrawIssued の知らせだけでなく、裏が空いた（backFreed）・データが揃った（1ms おきの見直し）
    //   でも来るため。その前に upload すると、次のコマの変換・展開・処理が描画の前に GPU で走る（Present ごとの記録で、描画の GPU が
    //   遅れたコマ（B）の 99% が次のコマの upload を描画の前に始めていた。間に合ったコマでは 0.6%。2026-11-29）。描画が終われば
    //   すぐ vblankDrawIssued で戻り（描画の終わりは待つ専用のスレッドが見る）、出す sync（plannedGen_）はその sync が来ていなければそのまま使う
    if (!force && (G > gMin || engine_->drawPending())) {
        if (tracing) { if (G > gMin) ++startWaits_.laterSync; else ++startWaits_.drawPending; }
        plannedGen_ = G;
        return;
    }
    const qint64 V = shownAt(G);   // 出る時刻の見込み（CSV・保険のタイマー）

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
    if (tracing) {
        // 計測（診断）: このコマを入れる sync の決め方（今の次の sync を +1 と数える）と、前のコマからの待ちの理由（回数）
        qDebug().noquote() << QString("[start] +%1 ms コマ %2 を裏へ: 処理に要る時間 %3 ms（使った遅れ %4 ms）→ 間に合う一番早い sync +%5、"
                                      "前の sync の %6 回後 +%7、入れる sync +%8。前のコマからの待ち: 待ち行列が空 %9・裏が空かない %10・"
                                      "データ待ち（1ms おきの見直し） %11・先の sync を待つ %12・描画待ち %13。待ち行列 %14 枚")
                                  .arg((now - startTraceBeginNs_) / 1e6, 0, 'f', 0).arg(f.FrameNo)
                                  .arg(spanMs, 0, 'f', 2).arg(latencyNs / 1e6, 0, 'f', 2)
                                  .arg(qint64(gMin) - qint64(g0)).arg(everyN)
                                  .arg(lastTargetGen_ > 0 ? qint64(lastTargetGen_) + everyN - qint64(g0) : 0)
                                  .arg(qint64(G) - qint64(g0))
                                  .arg(startWaits_.empty).arg(startWaits_.backBusy).arg(startWaits_.notReady)
                                  .arg(startWaits_.laterSync).arg(startWaits_.drawPending).arg(presentQueue_.size());
        startWaits_ = {};
    }
    lastPresentedVNs_ = V;
    lastTargetGen_    = G;
    pickAnchorNs_     = syncAt(G) - latencyNs;   // コマを選ぶ時刻の格子（デコーダが出ないコマを捨てる見込み。syncDecodeSkip）

    // 次のコマの理想の時刻。表示が追いつかないときも起点は取り直さず、次の回で理想の時刻を過ぎたコマを捨てて追いつく
    //   （再生の速さを保つ）。0.25 秒（または 4 コマ）以上遅れたとき（デコードが追いつかない・止まっていた等）だけ取り直す
    if (!overRefresh_) {
        nextIdealNs_ += pacedFrameDurNs_;
        if (nextIdealNs_ < now - std::max<qint64>(250000000, 4 * pacedFrameDurNs_)) nextIdealNs_ = 0;
    }
}

// ==============================================================
// リフレッシュより速い再生のデコードの上限（表示を落とさないための余裕）
//   デコーダを上限で回すと、表示の GPU（タイルを集める GPU）に余裕が無くなり、描画・Present が vblank に間に合わず
//   表示が半分以下に落ちた（16K 60fps・4 GPU・圧縮なしの 4 倍速: デコード 135fps で表示 24〜32fps、2 倍速 = デコード 120fps なら 60fps。
//   vsync オフなら締め切りが無いので 135fps 出る）。GPU が 100% に張り付くと待ち時間が一気に伸びる。
//   約 1 秒ごとに表示の取りこぼし（前のコマから 1.5 周期以上空いた）を数え、1 割を超えたら、刻み（fps_thread）の速さを
//   届いたコマの速さ × 0.9 に下げる（リフレッシュより下げない。取りこぼしが 2 区間続いたときだけ。100ms 以上の止まりを含む区間は
//   捨てる = ウィンドウの移動などは GPU の負荷ではない）。取りこぼしが 2% 未満なら試しに 10% ずつ戻す（2 秒様子を見る）
//   （選んだ再生速度に届いたら上限を外す）。戻して取りこぼしたら、次に戻すまでの間を倍にする（10 → 20 → … 最大 160 秒）
//   上限は表示のペースの 1 コマの長さにも使う（updatePacing）。リフレッシュまで下がれば通常のペース（待ち行列 2 枚と理想の時刻）になる。
//   16K 10bit・4 GPU・圧縮なしでは運ぶ量が PCIe の上限近く（1 コマ約 400MB、69fps で約 27GB/s）でコマの届き方がばらつき、
//   リフレッシュより速い再生のまま（待つのは一番新しい 1 枚だけ）だと、上限を 60 にしても空振りの vblank が出て 47〜52fps だった
// ==============================================================
void PlayerController::notePresentedForCap(qint64 presentNs, int missCls, double swapMaxMs, double guiLagMs)
{
    notePacingSummary(presentNs, missCls, swapMaxMs, guiLagMs);
    // 検証用: CUDA_VIEWER_DECODE_CAP=0 でデコードの上限を使わない（上限なしで表示の締め切りを測るため）
    static const bool capEnabled = [] {
        bool ok = false;
        const int v = qEnvironmentVariableIntValue("CUDA_VIEWER_DECODE_CAP", &ok);
        if (ok && v == 0) qDebug() << "[PlayerController] デコードの上限を使わない（CUDA_VIEWER_DECODE_CAP=0）";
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
        // 取りこぼしは原因で分ける（VideoEngine::classifyMiss）。数えるのは表示側（表に入った後に vblank に Present が間に合わない）と
        //   処理（GPU の処理が予定の sync に間に合わない）だけ。GUI（画面に入った知らせが GUI スレッドに届くのが遅れた = ウィンドウの移動・リサイズ、
        //   ほかの処理で GUI が止まった）はデコードを抑えても直らないので数えない。数えていた頃は、ウィンドウの移動で上限が
        //   下限まで落ち、戻るのに 1 分近くかかっていた（8K 60fps の 4 倍速: 230 → 62 コマ/秒）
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
    // 下げるのは取りこぼしが 2 区間（約 2 秒）続いたときだけ（一時的な乱れでは下げない）。戻して試した分と、
    //   半分以上取りこぼすひどい区間は 1 区間で下げる（16K 10bit・圧縮なしの 4 倍速の再生の始めが約 5 秒 16fps だった）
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
    // 上限が「リフレッシュより速い再生」の判定（1 コマが vblank の 0.95 倍より短い = リフレッシュ ÷ 0.95 より速い）に届かないなら
    //   リフレッシュちょうどにする。通常のペース（理想の時刻・待ち行列 2 枚）は進みがリフレッシュ以下の前提で、その間（16K 10bit で
    //   61.2fps）に止まると届く数が表示を上回り続けて、あふれ・30fps のまま戻らなかった
    if (cap > 0 && refreshHz > 0 && cap < refreshHz / 0.95) cap = refreshHz;
    // 変わったときだけ掛け直す。リフレッシュの測り値は 59.99 / 60.00 と揺れるので、1% 未満の差は同じとみなす
    //   （揺れのたびに掛け直してペースを組み直し、ログも毎秒 2 行出ていた）
    const bool capChanged = (cap > 0) != (decodeCapFps_ > 0)
                            || (cap > 0 && std::abs(cap - decodeCapFps_) > decodeCapFps_ * 0.01);
    if (capChanged) {
        decodeCapFps_ = cap;
        qDebug() << "[PlayerController] リフレッシュより速い再生: デコードの上限" << (cap > 0 ? qRound(cap) : 0)
                 << "fps（届いた" << qRound(arrive) << "fps、表示の取りこぼし" << qRound(missRatio * 100) << "%）";
        applyDecodeCap();
    }
    capWinStartNs_ = now;
    capPresents_ = capMisses_ = capArrivals_ = 0;
}

// 表示のペースのまとめ（10 秒ごとにログ。再生中だけ）
//   表示 = 画面に出たコマの数 / 秒、進み = コンテンツの進み（コマ/秒）、取りこぼし = 分類ごとの数（表示側 / 処理 / GUI）、
//   Present の時間 = 描画の終わりから画面に入るまでの最長の中央値、GUI 遅れ = 画面に入った知らせが GUI スレッドに届くまでの最長、
//   描画を頼んだ vblank = 拍で描いた回数 / 秒（映像のコマと、まとめた UI の更新）
void PlayerController::notePacingSummary(qint64 presentNs, int missCls, double swapMaxMs, double guiLagMs)
{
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
    qDebug().noquote() << QString("[pacing] 10 秒: 表示 %1fps / 進み %2 コマ/秒（目標 %3、上限 %4、%5）、取りこぼし 表示側 %6・処理 %7・GUI %8、"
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
    qDebug().noquote() << QString("[pacing] 10 秒: 表示の間隔 %1 vblank ごと%2（1 コマに要る時間 %10ms・最大 %11ms、展開 %3ms・変換と処理 %4ms・"
                                  "描画 %5ms・処理に要る時間 %6ms）、処理済みのコマの組 %7（処理済み %8 枚）、次に下げるまで %9 秒")
                          .arg(presentEveryN_).arg(presentMissRaised_ ? "（処理の遅れで上げた）" : "")
                          .arg(expandMs_.percentile(0.9, 8), 0, 'f', 2)
                          .arg(engine_->gpuWorkMs(), 0, 'f', 2).arg(engine_->renderGpuMs(), 0, 'f', 2)
                          .arg(engine_->readySpanMs(), 0, 'f', 2)
                          .arg(engine_->ringSize()).arg(engine_->readyCount()).arg(presentLowerWaitNs_ / 1e9, 0, 'f', 0)
                          .arg(engine_->frameCycleMs(0.99), 0, 'f', 2).arg(engine_->frameCycleMs(1.0), 0, 'f', 2);
    // 同じ 10 秒: デコーダから届いたコマと、デコーダが送らずに捨てたコマ（届いたコマは表示用 GPU で展開・変換する）、
    //   表示用 GPU のクロック（最低と今）・下げている理由（0x1 = GPU が暇とドライバが判断）・エンジンごとの使用率（今）
    if (const GPUInfo* g = displayGpuInfo()) {
        qDebug().noquote() << QString("[pacing] 10 秒: 届いた %1 コマ/秒・デコーダが捨てた %2 コマ/秒、表示用 GPU %3: クロック 最低 %4 MHz・今 %5 MHz"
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
    lastPresentedVNs_ = 0;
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

void PlayerController::replyDecode(bool kick)
{
    // decode_please（SingleShotConnection）は 1 回の emit で張ってある接続が全部動くので、待ち行列からは使わない。
    //   1 枚ごとに直接返す（Queued。decode_thread のスレッドで receve_decode_flag が動く）
    if (!decodestream) return;
    QMetaObject::invokeMethod(decodestream, "receve_decode_flag", Qt::QueuedConnection);
    // 表示のペースの最中は、返事のたびに次のデコードも促す（kick）。
    //   デコードは fps_thread の刻みで進むが、返事が来るまでに刻みが 2 回来ると、覚えておけるのは 1 回（drop_flag）なので
    //   1 回分の刻みが消え、再生がその分遅れる。性能 HUD の更新（250ms）で返事が遅れるたびに刻みが消え、
    //   60fps の素材で 60 − 4.2 = 55.8fps に落ちていた（4K でも 16K でも）。
    //   ここでは表示のペースが理想の時刻で消費を決めているので、デコードは待ち行列に空きがあれば進めてよい
    //   （先行は inflight_frames < 2 までなのでリングの勘定は変わらない。刻みはそのまま来ても、空きが無ければ何もしない）
    if (kick)
        QMetaObject::invokeMethod(decodestream, "processFrame", Qt::QueuedConnection);
}

// ==============================================================
// 再生操作（MainWindow の各 *_pushbutton_control と同じ）
// ==============================================================
void PlayerController::togglePlay()
{
    if (!run_decode_thread) return;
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

// 範囲を狭めて再生位置が外に出たら、つまみ側へ押し出す
//   ドラッグ中は軽いシーク（send_manual_slider）で追従し、
//   離したときに rangeDragFinished() で確定する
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
    // 送る番号はそのまま（範囲外の丸めはデコーダ側に任せる）
    // 表示はデコーダが丸める先 = 範囲内に合わせておく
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
// スクリーンショット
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
    // 今のファイルを GPU でデコードしていれば、そのタイル数で割り振りの見込みを出す
    //   （tile_gpu は GPU デコードのときだけ埋まる。CPU デコードの前に開いたファイルの値が残らないよう種類も見る）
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
    shotSettings_->setSourceHighBit(engine_ && engine_->highBitDepth());   // 10bit の動画のときだけ 10bit を選べる
    shotSettings_->open();   // QML 側は opened() で画面を出す
}

// ==============================================================
// スレッド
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
// エンコード（MainWindow と同じ段取り）
// ==============================================================
void PlayerController::openEncodeSettings()
{
    if (!run_decode_thread || !encoder_) return;

    // 閉じたときに戻る位置を覚えておく（エンコードで再生位置が範囲の終端まで進むため）
    flushPresentQueue(true);   // 表示のペースの待ち行列を空けてから止める
    resume_frame_   = frameNo();
    resume_playing_ = play_intent_ && !pause_flag && !reverse_flag;

    encode_state = STATE_ENCODE_READY;
    engine_->encode_mode(encode_state);
    decodestream->encode_state = encode_state;
    emit stateChanged();

    // ここから先はタイマー駆動を切り離す（二重駆動の防止）
    set_fps_driving(false);
    setPlayIntent(false);
    emit send_manual_pause();

    encoder_->setSourceHighBit(engine_->highBitDepth());   // 10bit 経路なら 10bit 出力を選べる
    encoder_->prepare(VideoInfo.end_range_framesNo - VideoInfo.start_range_framesNo);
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

    encode_state = STATE_ENCODING;
    set_fps_driving(false);
    decodestream->encode_state = encode_state;
    engine_->encode_mode(encode_state);
    engine_->MinFrame = VideoInfo.start_range_framesNo;
    engine_->MaxFrame = VideoInfo.end_range_framesNo;
    emit stateChanged();

    emit send_manual_high_res_slider(VideoInfo.start_range_framesNo);
    emit send_manual_resumeplayback();

    // 起動キックは再生状態にしてから 1 回だけ
    emit decode_please();

    // 前回のエラーで残った完了の接続は外す（エラーで終わると encode_finished は来ない）
    disconnect(encodeFinishedConn_);
    encodeFinishedConn_ = connect(engine_, &VideoEngine::encode_finished, this, [this, timer]() {
        wasCanceled = true;
        emit send_manual_pause();

        encode_state = STATE_ENCODE_READY;
        if (decodestream) decodestream->encode_state = encode_state;
        engine_->encode_mode(encode_state);
        emit stateChanged();
        emit frameChanged();

        const double seconds = timer.nsecsElapsed() / 1e9;
        encoder_->encodeEnded(QString::number(seconds, 'f', 3) + " 秒");
    }, Qt::SingleShotConnection);

    // 進捗の更新（MainWindow と同じくイベントを回しながら待つ）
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
}

void PlayerController::encode_error_handler(const QString& error)
{
    wasCanceled = true;
    emit send_manual_pause();

    encode_state = STATE_ENCODE_READY;
    if (decodestream) decodestream->encode_state = encode_state;
    if (engine_) {
        engine_->encode_mode(encode_state);
        engine_->encode_FrameCount = 0;
    }
    emit stateChanged();

    disconnect(encodeFinishedConn_);   // この回の完了は来ない

    qWarning() << "[PlayerController] encode error:" << error;
    // 設定画面の中に出す（文言は save_encode / VideoEngine が作る。VRAM 不足・空き不足などは理由を含む）
    if (encoder_)
        encoder_->encodeFailed(error);
}

void PlayerController::finished_encode()
{
    encode_state = STATE_NOT_ENCODE;
    emit frameChanged();          // エンコード中に止めていた表示をまとめて更新
    emit infoChanged();
    if (fpsstream) fpsstream->change_speed(g_AppSettings.video_speed_ratio * VideoInfo.fps);
    engine_->encode_mode(encode_state);
    if (decodestream) decodestream->encode_state = encode_state;
    emit stateChanged();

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
