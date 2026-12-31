// PlayerController のうち、設定の受け渡し（表示の切り替え・画像処理・スクリーンショット・デコード設定）
#include "src/qmlui/player/playercontroller.h"
#include "cuda_kernels/orientation.h"
#include "src/videoprocess/decode_thread.h"
#include "src/videoprocess/nvgpu/nvgpudecode.h"
#include "src/qmlui/engine/videoengine.h"
#include "src/qmlui/settings/screenshotsettings.h"
#include "src/qmlui/settings/decodesettings.h"
#include "src/qmlui/settings/tonecurve.h"
#include "cuda_kernels/waveform.h"         // WaveMode / waveFromLinear
#include "src/imageprocess/procparams.h"   // hdrGradeScale

#include <QDir>
#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <algorithm>
#include <cmath>
#include <utility>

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

void PlayerController::setWaveVisible(bool on)
{
    if (g_AppSettings.wave_flag == on) return;
    g_AppSettings.wave_flag = on;
    emit displayChanged();
}

void PlayerController::setWaveMode(int mode)
{
    mode = std::clamp(mode, int(WAVE_LUMA), int(WAVE_PARADE));
    if (g_AppSettings.wave_mode == mode) return;
    g_AppSettings.wave_mode = mode;
    emit displayChanged();
}

QVariantList PlayerController::waveTicks() const
{
    QVariantList l;
    if (hdrSource()) {
        for (int nit : { 0, 1, 10, 100, 203, 1000, 4000, 10000 })
            l << QVariantMap{ { "pos", nit == 0 ? 0.0f : waveFromLinear(nit / kHdrWhiteNit) }, { "text", QString::number(nit) } };
    } else {
        for (int p : { 0, 25, 50, 75, 100 }) l << QVariantMap{ { "pos", p / 100.0f }, { "text", QString::number(p) } };
    }
    return l;
}

// ---- VR・立体（IMG_PROCESS_CORE.md 8.2）----
QSize PlayerController::vrSize() const
{
    QSize size(VideoInfo.width * VideoInfo.width_scale, VideoInfo.height * VideoInfo.height_scale);
    if (engine_->turn() & kTurnSwap) size.transpose();
    return size;
}

VrSource PlayerController::exportVr() const
{
    // オフは「展開せずに見る」だけのことがあるので、元のファイルに記載があれば残す
    VrSource s = vrPick_.proj == VR_PICK_OFF && vrPick_.stereo == VR_STEREO_AUTO
                     ? vrResolve(vrFile_, VrInfo(), VrChoice(), vrSize()).source : vrNow_.source;
    s.eye = 0;   // 見ている目は素材の形式ではない
    return s;
}

void PlayerController::applyVr()
{
    if (!engine_) return;
    const QSize size = vrSize();
    // 連番の番号は目印にしない
    const VrInfo name = openSeq_.valid() ? VrInfo() : vrFromName(QFileInfo(g_AppSettings.decode_path).completeBaseName(), size);
    vrNow_ = vrResolve(vrFile_, name, vrPick_, size);
    engine_->setVr(vrNow_.source);
    noteWorkChanged();
    emit vrChanged();
    emit infoChanged();
}

void PlayerController::pickVr(int& field, int value)
{
    if (field == value || !engine_ || !fileOpen() || encoding()) return;
    field = value;
    applyVr();
}
void PlayerController::setVrProj(int v)   { pickVr(vrPick_.proj,   std::clamp(v, int(VR_PICK_AUTO), VR_PICK_COUNT - 1)); }
void PlayerController::setVrStereo(int v) { pickVr(vrPick_.stereo, std::clamp(v, int(VR_STEREO_AUTO), int(VR_STEREO_TB))); }
void PlayerController::setVrEye(int v)    { pickVr(vrPick_.eye,    std::clamp(v, 0, 1)); }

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

void PlayerController::setFilterFast(bool on)
{
    if (g_AppSettings.filter_fast == on) return;
    g_AppSettings.filter_fast = on;
    if (engine_) engine_->filter_change_flag = true;
    filterSlow_ = false;
    filterSlowSecs_ = filterFineSecs_ = 0;
    emit filterChanged();
}

void PlayerController::checkFilterSpeed()
{
    const AppSettings& g = g_AppSettings;
    const bool full = !g.filter_fast && (g.gaussianfilterEnabled || g.sobelfilterEnabled || g.averagingfilterEnabled);
    if (!full) {
        filterSlowSecs_ = filterFineSecs_ = 0;
        if (std::exchange(filterSlow_, false)) emit filterChanged();
        return;
    }
    // 安定した順方向の再生だけ見る（止まっている間は前の判定のまま）
    if (!engine_ || !render_active_ || reverse_flag || encode_state != STATE_NOT_ENCODE || engine_->fps <= 0) {
        filterSlowSecs_ = filterFineSecs_ = 0;
        return;
    }
    double target = VideoInfo.fps * (speed() > 0 ? speed() : 1.0);
    qint64 vb = 0; double per = 0;
    if (engine_->vblankGrid(vb, per) && per > 0) target = std::min(target, 1e9 / per);   // リフレッシュより速くは出ない
    if (target <= 0) return;
    const bool slow = engine_->fps < target * 0.9;
    filterSlowSecs_ = slow ? filterSlowSecs_ + 1 : 0;
    filterFineSecs_ = slow ? 0 : filterFineSecs_ + 1;
    if (!filterSlow_ && filterSlowSecs_ >= 3) {
        filterSlow_ = true;
        emit filterChanged();
        emit filterSlowNotice();
    } else if (filterSlow_ && filterFineSecs_ >= 3) {
        filterSlow_ = false;
        emit filterChanged();
    }
}

bool PlayerController::hasAlpha() const
{
    return sourceReady() && engine_ && engine_->sourceHasAlpha();
}

// ---- HDR のモニターへの出し方（docs/RENDER_CORE.md 1.5〜1.10）----
bool PlayerController::hdrSource() const
{
    return sourceReady() && engine_ && engine_->hdrSource();
}

bool PlayerController::hdrShown() const { return engine_ && engine_->hdrOut().on(); }

void PlayerController::setHdrMode(int mode)
{
    mode = std::clamp(mode, int(HDR_SHOW_SDR), int(HDR_SHOW_FIT));
    if (g_AppSettings.hdr_display_mode == mode) return;
    g_AppSettings.hdr_display_mode = mode;
    emit hdrChanged();    // PresentHost が受けて engine に伝える（qmlapp.cpp）
    emit infoChanged();
}

void PlayerController::setHdrPeakScene(bool on)
{
    if (g_AppSettings.hdr_peak_scene == on) return;
    g_AppSettings.hdr_peak_scene = on;   // 止まっているときは VideoEngine::rerender が描き直す
    updateSceneNit();
    emit hdrChanged();
    emit infoChanged();
}

// 手で決めた最大（「モニターに合わせる」）。PresentHost が hdrChanged を受けて出し方を決め直す（qmlapp.cpp）
void PlayerController::setHdrMaxManual(bool on)
{
    if (g_AppSettings.hdr_max_manual == on) return;
    if (on && g_AppSettings.hdr_max_nit <= 0) g_AppSettings.hdr_max_nit = std::clamp(hdrMaxNit_ > 0 ? hdrMaxNit_ : 1000, 100, 4000);   // 最初は今の値から
    g_AppSettings.hdr_max_manual = on;
    emit hdrChanged();
    emit infoChanged();
}

void PlayerController::setHdrMaxSet(int nit)
{
    nit = std::clamp(nit, 100, 4000);
    if (g_AppSettings.hdr_max_nit == nit) return;
    g_AppSettings.hdr_max_nit = nit;
    emit hdrChanged();
    emit infoChanged();   // 動画情報の Color に出ている
}

// HDR 化（docs/RENDER_CORE.md 1.10）。PresentHost が hdrChanged を受けて出し方を決め直す（qmlapp.cpp）
void PlayerController::setSdrExpand(bool on)
{
    if (g_AppSettings.sdr_expand == on) return;
    g_AppSettings.sdr_expand = on;
    emit hdrChanged();
    emit infoChanged();
}

void PlayerController::setSdrExpandLevel(int percent)
{
    percent = std::clamp(percent, 10, 100);
    if (g_AppSettings.sdr_expand_level == percent) return;
    g_AppSettings.sdr_expand_level = percent;
    emit hdrChanged();
}

void PlayerController::setScreenGamma(int v)
{
    if (v != 22 && v != 24) v = 0;
    if (g_AppSettings.screen_gamma10 == v) return;
    g_AppSettings.screen_gamma10 = v;
    if (engine_) engine_->updateScreenGamma(hdrMonitor_);
    emit hdrChanged();
}

// 次のコマから効く。止まっているときは VideoEngine::rerender が描き直す
void PlayerController::setHdrCurve(int curve)
{
    curve = curve == 1 ? 1 : 0;
    if (g_AppSettings.hdr_curve == curve) return;
    g_AppSettings.hdr_curve = curve;
    emit hdrChanged();
}

void PlayerController::setGamutSoft(bool on)
{
    if (g_AppSettings.gamut_soft == on) return;
    g_AppSettings.gamut_soft = on;
    emit hdrChanged();
}

// 素材の種類（Log は下）: 変換のカーネルが毎コマ見る値を作り直すだけなので、開き直さない
void PlayerController::setSourceKind(int kind)
{
    kind = std::clamp(kind, int(SOURCE_AUTO), int(SOURCE_LOG));
    if (g_AppSettings.source_kind == kind || !canChangeSource()) return;
    if (kind == SOURCE_LOG && g_AppSettings.log_lut && !engine_->hasLogLut() && !loadLogLut(g_AppSettings.log_lut_path))
        g_AppSettings.log_lut = false;   // 前に使った LUT が無くなっている（理由は loadLogLut が出す）
    g_AppSettings.source_kind = kind;
    applySource();
}

void PlayerController::setSourcePrim(int prim)
{
    changeSource(g_AppSettings.source_prim, std::clamp(prim, int(SOURCE_PRIM_AUTO), int(SOURCE_PRIM_2020)));
}

bool PlayerController::canChangeSource() const { return sourceReady() && engine_ && controls_enabled_ && !encoding(); }

// ---- Log 素材（docs/PLAN_HDR.md 8）----
QVariantList PlayerController::logFormats() const
{
    QVariantList l;
    for (int i = 0; i < kLogFormatCount; i++)
        l << QVariantMap{ { "text", QString("%1 / %2").arg(QLatin1String(kLogFormats[i].name), QLatin1String(kLogFormats[i].gamutName)) }, { "value", i } };
    return l;
}

void PlayerController::setLogFormat(int v)  { changeSource(g_AppSettings.log_format, std::clamp(v, 0, kLogFormatCount - 1)); }
void PlayerController::setLogStops10(int v) { changeSource(g_AppSettings.log_stops10, std::clamp(v, -40, 40)); }
void PlayerController::setLogLutOut(int out) { changeSource(g_AppSettings.log_lut_out, std::clamp(out, int(LOG_OUT_LUT_SDR), int(LOG_OUT_LUT_HLG))); }
void PlayerController::setLogLutFull(bool on) { changeSource(g_AppSettings.log_lut_full, on); }

void PlayerController::setLogLut(bool on)
{
    if (g_AppSettings.log_lut == on || !canChangeSource()) return;
    if (on && !engine_->hasLogLut()) {
        const QString& path = g_AppSettings.log_lut_path;
        if (path.isEmpty() || !QFileInfo::exists(path)) {
            pickLogLut();
            return;
        }
        if (!loadLogLut(path)) return;
    }
    g_AppSettings.log_lut = on;
    applySource();
}

QString PlayerController::logLutName() const { return QFileInfo(g_AppSettings.log_lut_path).fileName(); }

void PlayerController::setLogKeep(bool on)
{
    if (g_AppSettings.log_keep == on) return;
    g_AppSettings.log_keep = on;
    emit hdrChanged();
}

void PlayerController::pickLogLut()
{
    if (!canChangeSource()) return;
    const QFileInfo cur(g_AppSettings.log_lut_path.isEmpty() ? g_AppSettings.decode_path : g_AppSettings.log_lut_path);
    auto* dlg = new QFileDialog(nullptr);
    dlg->setAttribute(Qt::WA_DeleteOnClose);
    dlg->setWindowTitle(tr("LUT を開く"));
    dlg->setDirectory(cur.absoluteDir().exists() ? cur.absolutePath() : QDir::homePath());
    dlg->setFileMode(QFileDialog::ExistingFile);
    dlg->setNameFilters({ tr("3D LUT (*.cube)"), tr("すべてのファイル (*)") });
    connect(dlg, &QFileDialog::fileSelected, this, [this](const QString& path) {
        if (!canChangeSource() || !loadLogLut(path)) return;   // 窓を出している間に閉じた・書き出しを始めた
        g_AppSettings.log_lut_path = path;
        g_AppSettings.log_lut = true;
        applySource();
    });
    dlg->open();
}

bool PlayerController::loadLogLut(const QString& path)
{
    QString why;
    QFile f(path);
    if (!f.open(QIODevice::ReadOnly)) {
        why = f.errorString();
    } else if (f.size() > 256 * 1048576) {
        why = tr("ファイルが大きすぎます");
    } else {
        const QByteArray data = f.readAll();
        auto lut = std::make_shared<CubeLut>();
        std::string err;
        if (CubeLut::parse({ data.constData(), size_t(data.size()) }, *lut, err)) {
            qInfo().noquote() << QString("[lut] %1（%2³）").arg(path).arg(lut->size);
            engine_->setLogLut(std::move(lut));
            return true;
        }
        why = QString::fromUtf8(err.c_str());
    }
    qWarning().noquote() << "[lut] 開けない:" << path << why;
    emit alertRequested(QStringLiteral("warning"), tr("LUT を開けません"), QFileInfo(path).fileName() + "\n" + why);
    return false;
}

void PlayerController::applySource()
{
    decode_thread::apply_source_kind();
    if (engine_) engine_->sourceKindChanged();
    emit hdrChanged();
    emit stateChanged();
    emit infoChanged();
}

QString PlayerController::sourceTag() const
{
    if (!sourceReady()) return {};
    if (VideoInfo.tag.dvReadable) return QStringLiteral("Dolby Vision %1").arg(VideoInfo.tag.dvProfile);
    return VideoInfo.tag.trc == HDR_TRC_PQ ? QStringLiteral("PQ") : VideoInfo.tag.trc == HDR_TRC_HLG ? QStringLiteral("HLG") : QStringLiteral("SDR");
}

QString PlayerController::sourcePrimTag() const
{
    if (!sourceReady()) return {};
    if (VideoInfo.color.dovi) return {};   // 色域は決まっているので選べない
    switch (VideoInfo.tag.primaries) {   // AVColorPrimaries の番号
    case 1:                 return QStringLiteral("BT.709");
    case 5: case 6: case 7: return QStringLiteral("BT.601");
    case 9:                 return QStringLiteral("BT.2020");
    case 11: case 12:       return QStringLiteral("P3");
    case 0: case 2: case 3: return tr("記載なし");
    default:                return tr("その他");
    }
}

bool PlayerController::sourceCanBeHdr() const { return sourceReady() && engine_ && engine_->canBeHdr(); }

void PlayerController::setHdrPeakDown10(int v)
{
    v = std::clamp(v, 1, 50);
    if (g_AppSettings.hdr_peak_down10 == v) return;
    g_AppSettings.hdr_peak_down10 = v;   // 次のコマから効く（止まっているときは追いかけないので、描き直さない）
    emit hdrChanged();
}

void PlayerController::updateSceneNit()
{
    const int nit = hdrSource() ? qRound(engine_->scenePeakNit()) : 0;
    if (nit == sceneNit_) return;
    sceneNit_ = nit;
    deferUi(UiScene);
}

int PlayerController::hdrMovieNit() const { return hdrSource() ? qRound(VideoInfo.color.peakNit) : 0; }

QString PlayerController::wideSdr() const
{
    if (!sourceReady() || hdrSource()) return {};
    return VideoInfo.color.sdrPrim == HDR_PRIM_P3 ? QStringLiteral("P3") : VideoInfo.color.sdrPrim == HDR_PRIM_BT2020 ? QStringLiteral("BT.2020") : QString();
}

// 窓があるモニターの HDR の状態（PresentHost::hdrStateChanged から。qmlapp.cpp）
void PlayerController::setHdrMonitor(bool on, int maxNit)
{
    if (on == hdrMonitor_ && maxNit == hdrMaxNit_) return;
    hdrMonitor_ = on;
    hdrMaxNit_ = maxNit;
    if (engine_) engine_->updateScreenGamma(hdrMonitor_);
    emit hdrChanged();
    emit infoChanged();
}

void PlayerController::setAlphaBackground(int bg)
{
    bg = std::clamp(bg, 0, 3);
    if (g_AppSettings.alpha_bg == bg) return;
    g_AppSettings.alpha_bg = bg;   // 止まっているときは VideoEngine::rerender が変換からやり直す
    emit filterChanged();
}

// ---- 向き（回転・反転）。見た目と画像保存だけを変える（全解像度の画像と画像処理はそのまま）----
bool PlayerController::turned() const       { return engine_ && fileOpen() && engine_->turn() != 0; }
bool PlayerController::turnedByUser() const { return engine_ && fileOpen() && engine_->turn() != fileTurn_; }

void PlayerController::turnView(const QString& op)
{
    if (!engine_ || !fileOpen() || encode_state != STATE_NOT_ENCODE || vrOn()) return;   // VR・立体は元の並びのまま
    const int t = engine_->turn();
    if      (op == "right")   engine_->setTurn(turnRight(t));
    else if (op == "left")    engine_->setTurn(turnLeft(t));
    else if (op == "mirrorH") engine_->setTurn(turnMirrorH(t));
    else if (op == "mirrorV") engine_->setTurn(turnMirrorV(t));
    else                      engine_->setTurn(fileTurn_);
    if (engine_->turn() == t) return;
    emit stateChanged();
    emit infoChanged();   // 大きさ・向き
}

QString PlayerController::turnText(int turn)
{
    for (int mirror = 0; mirror < 2; mirror++) {
        int t = mirror ? turnMirrorH(0) : 0;     // 反転してから右へ何回回したか
        for (int k = 0; k < 4; k++, t = turnRight(t)) {
            if (t != turn) continue;
            if (mirror && k == 2) return tr("上下反転");
            const QString rot = k == 0 ? QString() : k == 1 ? tr("右へ 90°") : k == 2 ? tr("180°") : tr("左へ 90°");
            return !mirror ? rot : rot.isEmpty() ? tr("左右反転") : tr("左右反転 ＋ %1").arg(rot);
        }
    }
    return {};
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
        for (const QPoint& p : ToneCurve::parse(activeCurve()[i]))
            pts << QVariantMap{ {"x", p.x()}, {"y", p.y()} };
        all << QVariant(pts);
    }
    return all;
}

double PlayerController::curveNit(double v) const
{
    const HdrGradeArgs a = hdrGradeInit(hdrGradeScale(g_AppSettings));
    return hdrFromGrade(float(v / 255.0) * a.top, a) * kHdrWhiteNit;
}

double PlayerController::curvePosOfNit(double nit) const
{
    const HdrGradeArgs a = hdrGradeInit(hdrGradeScale(g_AppSettings));
    return hdrToGrade(float(nit) / kHdrWhiteNit, a) / a.top * 255.0;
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
    if (s == activeCurve()[ch]) return;
    activeCurve()[ch] = s;
    if (engine_) engine_->filter_change_flag = true;
    emit filterChanged();
}

void PlayerController::resetCurve(int ch)
{
    if (ch < 0 || ch > 3) return;
    activeCurve()[ch] = ToneCurve::serialize(ToneCurve::identity());
    if (engine_) engine_->filter_change_flag = true;
    emit filterChanged();
}

void PlayerController::resetAllCurves()
{
    for (int i = 0; i < 4; ++i) activeCurve()[i] = ToneCurve::serialize(ToneCurve::identity());
    if (engine_) engine_->filter_change_flag = true;
    emit filterChanged();
}

QVariantList PlayerController::curveLut(int ch) const
{
    QVariantList out;
    if (ch < 0 || ch > 3) return out;
    const auto l = ToneCurve::lut(ToneCurve::parse(activeCurve()[ch]));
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
    const bool seq = fileOpen() && openSeq_.valid();
    decodeSettings_->open(tiles, tiles > 0 ? QString::fromStdString(VideoInfo.Codec) : QString(),
                          tiles > 1 ? VideoInfo.tile_chroma : CHROMA_420, seq, fileOpen());
}

// デコード設定の反映: 今のファイルを開き直し、開き終わったら今のフレームへ戻す（init_decodethread_complete）
void PlayerController::reopenForDecodeSettings()
{
    if (!fileOpen() || g_AppSettings.decode_path.isEmpty()) return;
    if (refuseOnGpuFault()) return;
    reopen_frame_ = FrameNo;
    turnWanted_ = engine_->turn();
    keepSourceKind_ = true;
    // 今の開き方のまま（1 枚で開いている連番の画像が、連番に変わらないように）
    openPath(g_AppSettings.decode_path, openSeq_.still() ? OpenAs::Still : openSeq_.valid() ? OpenAs::Sequence : OpenAs::Auto);
}

void PlayerController::openScreenshotSettings()
{
    if (!shotSettings_) return;
    if (fileOpen() && !controls_enabled_) return;   // 保存中・高精度シーク中は開かない（QML もボタンを無効にしている）
    shotSettings_->setSourceHighBit(engine_ && engine_->highBitDepth());   // 10bit の動画のときだけ 10bit を選べる
    shotSettings_->setSourceVr(vrOn());
    shotSettings_->open();   // QML 側は opened() で画面を出す
}
