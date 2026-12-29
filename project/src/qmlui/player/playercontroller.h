#ifndef PLAYERCONTROLLER_H
#define PLAYERCONTROLLER_H

// ==============================================================
// PlayerController（QML 版の中心。context property "player"）
//   再生の制御を QML から使う口（デコード・刻み・情報のスレッド、再生操作、範囲、
//   フィルタ、エンコードの段取り）。映像は VideoEngine → VideoItem が直接やり取りし、ここを通るのは軽い値だけ。
//   画像処理の設定は g_AppSettings に持ち、変えたら engine の filter_change_flag を立てる。
//   表示のペース・表示の間隔・デコードの上限・UI の通知は docs/RENDER_CORE.md 2〜5
// ==============================================================

#include <QSet>
#include <QObject>
#include <QThread>
#include <QTimer>
#include <QUrl>
#include <QVariantMap>
#include <QVariantList>
#include <QElapsedTimer>
#include <QList>
#include <deque>
#include <vector>
#include "src/main/__global__.h"
#include "src/qmlui/diag/recentsamples.h"
#include "src/qmlui/diag/gpufault.h"
#include "src/videoprocess/seq/image_files.h"
#include "src/qmlui/player/vrsource.h"   // VR・立体の形式


class VideoEngine;
class decode_thread;
class fps_thread;
class info_thread;
class logfile_control;
class EncodeController;
class FilterKernel;
class MediaProbe;
class ScreenshotSettings;
class DecodeSettings;

class PlayerController : public QObject
{
    Q_OBJECT

    // ---- 状態 ----
    Q_PROPERTY(bool ready           READ ready           NOTIFY stateChanged)
    Q_PROPERTY(bool fileOpen        READ fileOpen        NOTIFY stateChanged)
    Q_PROPERTY(bool controlsEnabled READ controlsEnabled NOTIFY stateChanged)
    Q_PROPERTY(bool playing         READ playing         NOTIFY stateChanged)
    Q_PROPERTY(bool reversing       READ reversing       NOTIFY stateChanged)
    Q_PROPERTY(bool encoding        READ encoding        NOTIFY stateChanged)
    Q_PROPERTY(bool stillImage      READ stillImage      NOTIFY stateChanged)   // 1 枚の画像を開いている（再生できない。開いている途中も）
    Q_PROPERTY(bool opening         READ opening         NOTIFY stateChanged)   // ファイルを開いている途中（最初のコマが出るまで）
    Q_PROPERTY(bool sequenceOpen    READ sequenceOpen    NOTIFY stateChanged)   // 連番として開いている
    Q_PROPERTY(bool canSwitchSequence READ canSwitchSequence NOTIFY stateChanged)   // 「連番 / この 1 枚」を切り替えられる（同じ並びが 2 枚以上）
    // 向き（回転・反転。cuda_kernels/orientation.h）。開くとファイルに書かれた向きになり、turnView で変える
    Q_PROPERTY(bool turned         READ turned         NOTIFY stateChanged)   // デコードしたままの向きと違う
    Q_PROPERTY(bool turnedByUser   READ turnedByUser   NOTIFY stateChanged)   // 開いたときの向きから変えた
    Q_PROPERTY(QVariantList imageLayers READ imageLayers NOTIFY stateChanged)   // EXR のレイヤー [{text, value}]（2 つ以上あるときだけ）
    Q_PROPERTY(int  imageLayer      READ imageLayer      NOTIFY stateChanged)   // 出しているレイヤーの value
    Q_PROPERTY(int  imageIndex      READ imageIndex      NOTIFY stateChanged)   // 1 枚の画像: フォルダの中で何枚目か（1 起点。0 = 分からない）
    Q_PROPERTY(int  imageCount      READ imageCount      NOTIFY stateChanged)
    Q_PROPERTY(QString imageName    READ imageName       NOTIFY stateChanged)   // imageIndex の画像のファイル名
    Q_PROPERTY(QString prevVideo    READ prevVideo       NOTIFY stateChanged)   // 動画: 同じフォルダの前・次の動画のファイル名（空 = 無い）
    Q_PROPERTY(QString nextVideo    READ nextVideo       NOTIFY stateChanged)
    // 連続して再生している間だけ true（コマ送り 1 枚では立たない）
    //   描画フレームレートの表示はこれを見る
    Q_PROPERTY(bool renderActive    READ renderActive    NOTIFY stateChanged)

    // ---- フレーム・時刻 ----
    Q_PROPERTY(int     frameNo    READ frameNo    NOTIFY frameChanged)
    Q_PROPERTY(QString playTime   READ playTime   NOTIFY frameChanged)
    Q_PROPERTY(int     maxFrames  READ maxFrames  NOTIFY stateChanged)
    Q_PROPERTY(int     rangeStart READ rangeStart NOTIFY rangeChanged)
    Q_PROPERTY(int     rangeEnd   READ rangeEnd   NOTIFY rangeChanged)
    Q_PROPERTY(QString startTime  READ startTime  NOTIFY rangeChanged)
    Q_PROPERTY(QString endTime    READ endTime    NOTIFY rangeChanged)
    Q_PROPERTY(QString rangeTime  READ rangeTime  NOTIFY rangeChanged)
    Q_PROPERTY(int     rangeFrames READ rangeFrames NOTIFY rangeChanged)

    // ---- 表示 ----
    Q_PROPERTY(bool infoVisible READ infoVisible WRITE setInfoVisible NOTIFY displayChanged)
    Q_PROPERTY(bool histVisible READ histVisible WRITE setHistVisible NOTIFY displayChanged)
    // 波形モニター: 表示・種類（WaveMode）・横線の目盛り [{pos: 下から 0..1, text}]（SDR は %、HDR 素材は nit）
    Q_PROPERTY(bool waveVisible READ waveVisible WRITE setWaveVisible NOTIFY displayChanged)
    Q_PROPERTY(int  waveMode    READ waveMode    WRITE setWaveMode    NOTIFY displayChanged)
    Q_PROPERTY(QVariantList waveTicks READ waveTicks NOTIFY stateChanged)
    // 性能 HUD（Ctrl+Shift+P）。perf は 0.25 秒ごとの集計（段ごとの avg / max、フレーム間隔の列など）
    Q_PROPERTY(bool perfVisible READ perfVisible WRITE setPerfVisible NOTIFY displayChanged)
    Q_PROPERTY(QVariantMap perf READ perf NOTIFY perfChanged)

    // ---- VR・立体（IMG_PROCESS_CORE.md 8.2。今のファイルだけ）----
    //   vrProj / vrStereo = 選んだもの（VrPick / VrStereoPick。0 = 自動）。vrProjFrom / vrStereoFrom = 自動で決めた根拠
    Q_PROPERTY(int  vrProj     READ vrProj     WRITE setVrProj     NOTIFY vrChanged)
    Q_PROPERTY(QVariantList vrOthers READ vrOthers CONSTANT)       // vrProj の「その他」の選択肢 [{text, value}]。値は最初のもの以上
    Q_PROPERTY(int  vrStereo   READ vrStereo   WRITE setVrStereo   NOTIFY vrChanged)
    Q_PROPERTY(int  vrEye      READ vrEye      WRITE setVrEye      NOTIFY vrChanged)
    Q_PROPERTY(bool vrOn       READ vrOn       NOTIFY vrChanged)   // 展開しているか、片目だけを映している
    Q_PROPERTY(bool vrTwoEyes  READ vrTwoEyes  NOTIFY vrChanged)   // 立体（目を選べる）
    Q_PROPERTY(QString vrProjFrom   READ vrProjFrom   NOTIFY vrChanged)
    Q_PROPERTY(QString vrStereoFrom READ vrStereoFrom NOTIFY vrChanged)

    // ---- 画像処理（CUDA の処理パス）----
    Q_PROPERTY(bool gaussian  READ gaussian  WRITE setGaussian  NOTIFY filterChanged)
    // 係数（サイズ・σ・直接編集）。中身は FilterKernel を参照
    Q_PROPERTY(QObject* gaussianKernel  READ gaussianKernel  CONSTANT)
    Q_PROPERTY(QObject* averagingKernel READ averagingKernel CONSTANT)
    // 動画ファイルの詳細情報（プロパティ画面）
    Q_PROPERTY(QObject* mediaInfo READ mediaInfo CONSTANT)
    Q_PROPERTY(bool sobel     READ sobel     WRITE setSobel     NOTIFY filterChanged)
    Q_PROPERTY(bool averaging READ averaging WRITE setAveraging NOTIFY filterChanged)
    Q_PROPERTY(bool filterFast READ filterFast WRITE setFilterFast NOTIFY filterChanged)          // 再生中のフィルタ: 速さ重視
    Q_PROPERTY(bool filterSlow READ filterSlow NOTIFY filterChanged)                             // 品質重視のフィルタで再生が間に合っていない
    Q_PROPERTY(bool zebra     READ zebra     WRITE setZebra     NOTIFY filterChanged)
    Q_PROPERTY(bool imageAdjust  READ imageAdjust  WRITE setImageAdjust  NOTIFY filterChanged)   // 画像補正
    Q_PROPERTY(bool colorCorrect READ colorCorrect WRITE setColorCorrect NOTIFY filterChanged)   // 色補正（R/G/B・彩度）
    Q_PROPERTY(bool channelView  READ channelView  WRITE setChannelView  NOTIFY filterChanged)
    Q_PROPERTY(bool compare      READ compare      WRITE setCompare      NOTIFY filterChanged)   // 比較表示
    Q_PROPERTY(bool tileSeam     READ tileSeam     WRITE setTileSeam     NOTIFY filterChanged)   // タイル境界チェック
    Q_PROPERTY(bool eyedropper   READ eyedropper   WRITE setEyedropper   NOTIFY filterChanged)   // スポイト
    // スポイトの最新の値 {frame, x, y, r, g, b, r0, g0, b0}。描画したフレームごとに更新
    Q_PROPERTY(QVariantMap pick  READ pick  NOTIFY pickChanged)
    Q_PROPERTY(bool toneCurve    READ toneCurve    WRITE setToneCurve    NOTIFY filterChanged)   // トーンカーブ
    // 4 本のカーブの点 [[{x,y},...] ×4]（0 = RGB 全体、1 = R、2 = G、3 = B）
    Q_PROPERTY(QVariantList curves READ curves NOTIFY filterChanged)
    // 各ツールの細かいパラメータ（キー名 → 値）。setFilterParam(key, v) で変更
    //   キー一覧と範囲は playercontroller_settings.cpp の setFilterParam を参照
    Q_PROPERTY(bool hasAlpha READ hasAlpha NOTIFY stateChanged)   // 開いている画像に透明度がある
    Q_PROPERTY(int  alphaBackground READ alphaBackground WRITE setAlphaBackground NOTIFY filterChanged)   // 0 見ない / 1 黒 / 2 白 / 3 市松模様
    // HDR 素材の表示（MonitorParams）。hdrMonitor = 窓があるモニターで Windows の HDR がオン、hdrMaxNit = そのモニターの最大の明るさ
    Q_PROPERTY(bool hdrSource   READ hdrSource   NOTIFY stateChanged)
    Q_PROPERTY(int  hdrMode     READ hdrMode     WRITE setHdrMode NOTIFY hdrChanged)   // HdrDisplayMode
    Q_PROPERTY(bool hdrMonitor  READ hdrMonitor  NOTIFY hdrChanged)
    Q_PROPERTY(int  hdrMaxNit   READ hdrMaxNit   NOTIFY hdrChanged)
    Q_PROPERTY(bool hdrMaxManual READ hdrMaxManual WRITE setHdrMaxManual NOTIFY hdrChanged)   // 「モニターに合わせる」の最大を手で決める
    Q_PROPERTY(int  hdrMaxSet    READ hdrMaxSet    WRITE setHdrMaxSet    NOTIFY hdrChanged)   //   その値（nit。100..4000）
    Q_PROPERTY(bool sdrExpand      READ sdrExpand      WRITE setSdrExpand      NOTIFY hdrChanged)   // HDR 化（SDR 素材。hdrMonitor のときだけ効く）
    Q_PROPERTY(int  sdrExpandLevel READ sdrExpandLevel WRITE setSdrExpandLevel NOTIFY hdrChanged)   //   強さ（%。10..100）
    Q_PROPERTY(int  screenGamma  READ screenGamma  WRITE setScreenGamma  NOTIFY hdrChanged)   // 画面のガンマ: 0 そのまま / 22 / 24
    Q_PROPERTY(int  sourceKind   READ sourceKind   WRITE setSourceKind   NOTIFY hdrChanged)   // 素材の種類（SourceKind。今のファイルだけ）
    Q_PROPERTY(QString sourceTag READ sourceTag    NOTIFY stateChanged)                       // 素材に書いてある種類（"SDR"・"PQ"・"HLG"）
    Q_PROPERTY(int  sourcePrim   READ sourcePrim   WRITE setSourcePrim   NOTIFY hdrChanged)   // 素材の色の範囲（SourcePrim。今のファイルだけ）
    Q_PROPERTY(QString sourcePrimTag READ sourcePrimTag NOTIFY stateChanged)                  // 素材に書いてある色の範囲（"記載なし" もある。開いていなければ空）
    // Log 素材（sourceKind が 4 のとき。docs/PLAN_HDR.md 8）
    Q_PROPERTY(QVariantList logFormats READ logFormats CONSTANT)                              // 選べる形式 [{text, value}]
    Q_PROPERTY(int  logFormat    READ logFormat    WRITE setLogFormat    NOTIFY hdrChanged)   // kLogFormats の番号
    Q_PROPERTY(int  logStops10   READ logStops10   WRITE setLogStops10   NOTIFY hdrChanged)   // 露出（0.1 段単位。-40..40）
    Q_PROPERTY(bool logLut       READ logLut       WRITE setLogLut       NOTIFY hdrChanged)   // LUT を使う（まだ選んでいなければファイルを選ぶ窓を出す）
    Q_PROPERTY(QString logLutName READ logLutName  NOTIFY hdrChanged)                         //   選んだ .cube の名前（無ければ空）
    Q_PROPERTY(int  logLutOut    READ logLutOut    WRITE setLogLutOut    NOTIFY hdrChanged)   //   LUT の結果（LogOut の 1..3）
    Q_PROPERTY(bool logLutFull   READ logLutFull   WRITE setLogLutFull   NOTIFY hdrChanged)   //   LUT のレンジがフル
    Q_PROPERTY(bool logKeep      READ logKeep      WRITE setLogKeep      NOTIFY hdrChanged)   // 次のファイルにも使う
    Q_PROPERTY(int  hdrCurve     READ hdrCurve     WRITE setHdrCurve     NOTIFY hdrChanged)   // 明るい所の縮め方（HdrCurve）
    Q_PROPERTY(bool gamutSoft    READ gamutSoft    WRITE setGamutSoft    NOTIFY hdrChanged)   // BT.709 からはみ出す色を、色合いを保って収める
    Q_PROPERTY(int  dolbyOnly    READ dolbyOnly    NOTIFY stateChanged)   // 正しく出せない Dolby Vision なら、そのプロファイル（違えば 0）
    Q_PROPERTY(bool sourceCanBeHdr READ sourceCanBeHdr NOTIFY stateChanged)                   // PQ / HLG として読める（浮動小数・透明度つきの画像でない）
    Q_PROPERTY(bool hdrPeakScene READ hdrPeakScene WRITE setHdrPeakScene NOTIFY hdrChanged)   // 圧縮の基準: 場面ごと（false = 動画全体）
    Q_PROPERTY(int  hdrPeakDown10 READ hdrPeakDown10 WRITE setHdrPeakDown10 NOTIFY hdrChanged)   // 場面が暗くなるときに追いかける時間（0.1 秒単位）
    Q_PROPERTY(int  hdrSceneNit  READ hdrSceneNit  NOTIFY hdrSceneChanged)   // 今の場面の最大の明るさ（0 = 測っていない）
    Q_PROPERTY(int  hdrMovieNit  READ hdrMovieNit  NOTIFY stateChanged)   // 動画全体の最大の明るさ
    Q_PROPERTY(QString wideSdr   READ wideSdr      NOTIFY stateChanged)   // SDR 素材の原色が BT.709 より広ければその名前（画面では BT.709 に直す）
    Q_PROPERTY(QVariantMap filterParams READ filterParams NOTIFY filterChanged)

    // ---- 再生設定 ----
    Q_PROPERTY(int    jumpMode  READ jumpMode  WRITE setJumpMode  NOTIFY jumpChanged)
    Q_PROPERTY(int    jumpValue READ jumpValue WRITE setJumpValue NOTIFY jumpChanged)
    Q_PROPERTY(double speed     READ speed     WRITE setSpeed     NOTIFY speedChanged)
    Q_PROPERTY(int    volume    READ volume    WRITE setVolume    NOTIFY volumeChanged)

    // ---- 情報表示（infoChanged は 500ms ごと）----
    //   videoInfo: ファイル・コーデック・解像度・pixel・audio・fps など
    //   gpus: [{id, name, sm, usage, g3d, cuda, dec, memUsed, memMax, primary}]（g3d / cuda は取れなければ -1）
    Q_PROPERTY(QVariantMap  videoInfo READ videoInfo NOTIFY infoChanged)
    Q_PROPERTY(QVariantList gpus      READ gpus      NOTIFY infoChanged)
    Q_PROPERTY(QVariantMap  histogram READ histogram NOTIFY histogramChanged)

public:
    explicit PlayerController(QObject* parent = nullptr);
    ~PlayerController() override;

    // CUDA の初期化（engine）。QML を読み込む前に呼ぶ
    bool initialize();
    // 表示（ウィンドウの色バッファ）の色深度。main がシーングラフの初期化後に渡す（10 / 8）
    void setDisplayBits(int bits) { displayBits_ = bits; emit infoChanged(); }
    // 窓があるモニターの HDR の状態（PresentHost から）
    void setHdrMonitor(bool on, int maxNit);
    // 画面に出るまでの深さ（DisplayProbe が渡す。displayprobe.h）
    //   モニター出力（NVIDIA の 8bpc / 10bpc。0 = 取れない）
    void setOutputBits(int bits)      { if (bits != outputBits_) { outputBits_ = bits; emit infoChanged(); } }
    //   画面合成の形式（8 / 10 / 16 = FP16。0 = 取れない）
    void setCompositionBits(int bits) { if (bits != compBits_)   { compBits_ = bits;   emit infoChanged(); } }
    //   画面合成を通るか（1 = 通る / 0 = 全画面で直接出している / -1 = 調べている・不明）
    void setComposed(int state)       { if (state != composed_)  { composed_ = state;  emit infoChanged(); } }
    //   NVIDIA の Deep color（10bit のウィンドウを合成の外で出す。名前は OpenGL 向けだが D3D11 にも効く）が有効か
    void setDeepColorScanout(bool on) { if (on != deepColor_)  { deepColor_ = on;    emit infoChanged(); } }

    // エンコード設定（QML には "encoder" として公開する）
    QObject* gaussianKernel() const;
    QObject* averagingKernel() const;
    QObject* mediaInfo() const;
    Q_INVOKABLE void showProperties();     // 開いているファイルの詳細情報を読んで画面を出す
    EncodeController* encoder() const { return encoder_; }
    ScreenshotSettings* screenshotSettings() const { return shotSettings_; }
    DecodeSettings* decodeSettings() const { return decodeSettings_; }   // マルチ GPU デコード（context property "decodeSettings"）

    bool ready() const           { return ready_; }
    bool fileOpen() const        { return run_decode_thread; }
    bool stillImage() const      { return run_decode_thread ? openSeq_.still() : opening_ && openingStill_; }
    bool opening() const         { return opening_; }
    bool sequenceOpen() const    { return run_decode_thread && openSeq_.valid(); }
    bool canSwitchSequence() const { return group_.valid() && (run_decode_thread || opening_); }
    bool turned() const;
    bool turnedByUser() const;
    // op: "right" / "left"（90° 回す）・"mirrorH"（左右反転）・"mirrorV"（上下反転）・"reset"（開いたときの向き）
    Q_INVOKABLE void turnView(const QString& op);
    QVariantList imageLayers() const;
    int  imageLayer() const      { return layerIndex_; }
    int  imageIndex() const      { return stillImage() ? siblingIndex_ + neighborQueue_ + 1 : 0; }   // 連打中は行き先の番号
    QString imageName() const    { const int i = imageIndex() - 1; return i >= 0 && i < siblings_.size() ? siblings_[i] : QString(); }
    int  imageCount() const      { return stillImage() ? int(siblings_.size()) : 0; }
    QString prevVideo() const    { return neighborVideo(-1); }
    QString nextVideo() const    { return neighborVideo(+1); }
    bool controlsEnabled() const { return controls_enabled_; }
    bool playing() const         { return run_decode_thread && !pause_flag; }
    bool reversing() const       { return reverse_flag; }
    bool encoding() const        { return encode_state != STATE_NOT_ENCODE; }
    bool renderActive() const    { return render_active_; }

    // 高精度シーク中は、デコードが目標に着くまで目標の番号を見せる
    //   （途中のコマや古いコマの番号で表示が揺れないように）
    int     frameNo() const    { return seek_hold_ ? seek_target_ : FrameNo; }
    // 時刻も開始・終了と同じくフレーム番号から出す（シーク保持の解除前後で
    //   計算方法が変わると、同じコマでも秒の繰り上がりがずれて表示が揺れる）
    QString playTime() const   { return formatFrames(frameNo()); }
    int     maxFrames() const;
    int     rangeStart() const { return range_start_; }
    int     rangeEnd() const   { return range_end_; }
    QString startTime() const  { return formatFrames(range_start_); }
    QString endTime() const    { return formatFrames(range_end_); }
    QString rangeTime() const  { return formatFrames(range_end_ - range_start_); }
    int     rangeFrames() const { return range_end_ - range_start_; }

    bool infoVisible() const { return g_AppSettings.videoInfo_flag; }
    bool histVisible() const { return g_AppSettings.histgram_flag; }
    void setInfoVisible(bool on);
    void setHistVisible(bool on);
    bool waveVisible() const { return g_AppSettings.wave_flag; }
    void setWaveVisible(bool on);
    int  waveMode() const { return g_AppSettings.wave_mode; }
    void setWaveMode(int mode);
    QVariantList waveTicks() const;
    int  vrProj() const   { return vrPick_.proj; }
    QVariantList vrOthers() const { return vrOtherPicks(); }
    int  vrStereo() const { return vrPick_.stereo; }
    int  vrEye() const    { return vrPick_.eye; }
    void setVrProj(int v);
    void setVrStereo(int v);
    void setVrEye(int v);
    bool vrOn() const      { return vrNow_.source.on(); }
    bool vrProjected() const { return vrNow_.source.proj != VR_FLAT; }   // 展開している（立体だけの映像は false）
    bool vrTwoEyes() const { return vrNow_.source.stereo != VR_MONO; }
    QString vrProjFrom() const   { return vrNow_.projFrom; }
    QString vrStereoFrom() const { return vrNow_.stereoFrom; }
    bool perfVisible() const { return g_AppSettings.perf_hud; }
    void setPerfVisible(bool on);
    QVariantMap perf() const { return perf_; }

    bool gaussian() const  { return g_AppSettings.gaussianfilterEnabled; }
    bool sobel() const     { return g_AppSettings.sobelfilterEnabled; }
    bool averaging() const { return g_AppSettings.averagingfilterEnabled; }
    bool filterFast() const { return g_AppSettings.filter_fast; }
    void setFilterFast(bool on);
    bool filterSlow() const { return filterSlow_; }
    void setGaussian(bool on);
    void setSobel(bool on);
    void setAveraging(bool on);
    bool hasAlpha() const;
    int  alphaBackground() const { return g_AppSettings.alpha_bg; }
    bool hdrSource() const;
    int  hdrMode() const { return g_AppSettings.hdr_display_mode; }
    void setHdrMode(int mode);
    bool hdrMonitor() const { return hdrMonitor_; }
    Q_INVOKABLE bool hdrShown() const;   // 今の素材を HDR の canvas に出しているか（呼んだ時点の値）
    int  hdrMaxNit() const { return hdrMaxNit_; }
    bool hdrMaxManual() const { return g_AppSettings.hdr_max_manual; }
    void setHdrMaxManual(bool on);
    int  hdrMaxSet() const { return g_AppSettings.hdr_max_nit; }
    void setHdrMaxSet(int nit);
    int  screenGamma() const { return g_AppSettings.screen_gamma10; }
    void setScreenGamma(int v);
    int  sourceKind() const { return g_AppSettings.source_kind; }
    void setSourceKind(int kind);
    QString sourceTag() const;
    QVariantList logFormats() const;
    int  logFormat() const { return g_AppSettings.log_format; }
    void setLogFormat(int v);
    int  logStops10() const { return g_AppSettings.log_stops10; }
    void setLogStops10(int v);
    bool logLut() const { return g_AppSettings.log_lut; }
    void setLogLut(bool on);
    QString logLutName() const;
    int  logLutOut() const { return g_AppSettings.log_lut_out; }
    void setLogLutOut(int out);
    bool logLutFull() const { return g_AppSettings.log_lut_full; }
    void setLogLutFull(bool on);
    bool logKeep() const { return g_AppSettings.log_keep; }
    void setLogKeep(bool on);
    Q_INVOKABLE void pickLogLut();          // .cube を選ぶ窓を出す
    bool sdrExpand() const { return g_AppSettings.sdr_expand; }
    void setSdrExpand(bool on);
    int  sdrExpandLevel() const { return g_AppSettings.sdr_expand_level; }
    void setSdrExpandLevel(int percent);
    int  hdrCurve() const { return g_AppSettings.hdr_curve; }
    void setHdrCurve(int curve);
    bool gamutSoft() const { return g_AppSettings.gamut_soft; }
    void setGamutSoft(bool on);
    int  dolbyOnly() const { return sourceReady() && VideoInfo.tag.dvOnly && !VideoInfo.tag.dvReadable ? VideoInfo.tag.dvProfile : 0; }
    int  sourcePrim() const { return g_AppSettings.source_prim; }
    void setSourcePrim(int prim);
    QString sourcePrimTag() const;
    bool sourceCanBeHdr() const;
    bool hdrPeakScene() const { return g_AppSettings.hdr_peak_scene; }
    void setHdrPeakScene(bool on);
    int  hdrPeakDown10() const { return g_AppSettings.hdr_peak_down10; }
    void setHdrPeakDown10(int v);
    int  hdrSceneNit() const { return sceneNit_; }
    int  hdrMovieNit() const;
    QString wideSdr() const;
    QString colorText() const;   // 動画情報の Color の行
    void setAlphaBackground(int bg);
    bool zebra() const { return g_AppSettings.zebraEnabled; }
    void setZebra(bool on);
    bool imageAdjust() const  { return g_AppSettings.colorEnabled; }
    void setImageAdjust(bool on);
    Q_INVOKABLE void resetImageAdjust();    // 明るさ〜ガンマを既定値へ
    bool colorCorrect() const { return g_AppSettings.rgbEnabled; }
    bool channelView() const  { return g_AppSettings.channelEnabled; }
    bool compare() const      { return g_AppSettings.compareEnabled; }
    bool tileSeam() const     { return g_AppSettings.seamEnabled; }
    bool eyedropper() const   { return g_AppSettings.eyedropperEnabled; }
    void setEyedropper(bool on);
    QVariantMap pick() const;
    // スポイト: 映像上の位置（0..1、左上原点。範囲外で停止）を渡し、最後に拾えた値を返す
    Q_INVOKABLE QVariantMap pickPixel(double nx, double ny);
    void setTileSeam(bool on);
    bool toneCurve() const    { return g_AppSettings.curveEnabled; }
    void setToneCurve(bool on);
    QVariantList curves() const;
    // HDR 素材のトーンカーブの横軸・縦軸（0..255）と明るさ（nit）の対応。目盛り（PQ / ログ）は今の設定のもの
    Q_INVOKABLE double curveNit(double v) const;
    Q_INVOKABLE double curvePosOfNit(double nit) const;
    Q_INVOKABLE void setCurvePoints(int ch, const QVariantList& pts);   // [{x,y},...]
    Q_INVOKABLE void resetCurve(int ch);
    Q_INVOKABLE void resetAllCurves();
    Q_INVOKABLE QVariantList curveLut(int ch) const;   // 描画用（そのカーブ単体の 256 段、0..255）
    void setCompare(bool on);
    void setChannelView(bool on);
    void setColorCorrect(bool on);
    Q_INVOKABLE void resetColorCorrect();   // R/G/B と彩度を既定値へ
    QVariantMap filterParams() const;
    Q_INVOKABLE void setFilterParam(const QString& key, const QVariant& value);

    int    jumpMode() const { return g_AppSettings.frame_jump_mode; }
    int    jumpValue() const;
    int    jumpFrameNo() const;
    double speed() const    { return g_AppSettings.video_speed_ratio; }
    int    volume() const   { return g_AppSettings.audio_volume; }
    void setJumpMode(int mode);
    void setJumpValue(int value);
    void setSpeed(double ratio);
    void setVolume(int value);

    QVariantMap  videoInfo() const;   // 作り置き（infoChanged / stateChanged ごとに 1 回だけ作る）
    QVariantList gpus() const;        // 同上
    QVariantMap  histogram() const;

    // ---- QML から呼ぶ操作 ----
    Q_INVOKABLE void openFileDialog();
    Q_INVOKABLE void openFile(const QUrl& url);
    // ほかの起動から渡されたファイルを開く（openrequest.h）。書き出し中・GPU のエラーの後は断る（false。渡した側が新しい窓で開く）。
    //   開いている途中・重い処理の途中なら、終わってから開く（続けて来たら最後のものだけ）
    bool requestOpen(const QString& filePath);
    static const QStringList& videoPatterns();   // 動画とみなす拡張子（"*.mp4" など）
    // 連番 → この 1 枚だけ。selected = 開くときに選んだ画像（false = 今出ている画像）。この並びは次からも 1 枚で開く
    Q_INVOKABLE void setImageLayer(int index);
    Q_INVOKABLE void openAsStill(bool selected);
    // この 1 枚 → 連番（今の画像の位置から）。この並びは次からまた連番で開く
    Q_INVOKABLE void openAsSequence();
    // 1 枚の画像・動画: 同じフォルダの前（-1）・次（+1）の画像・動画へ。端では何もしない（連番にはない）
    Q_INVOKABLE void openNeighbor(int step);
    Q_INVOKABLE bool isSupportedFile(const QUrl& url) const;
    Q_INVOKABLE void closeFile();

    Q_INVOKABLE void togglePlay();
    Q_INVOKABLE void stop();
    void seekBy(double seconds);       // 秒だけ移動（HMD）。再生中なら続ける
    void seekTo(int frame);            // そのコマへ移動（HMD のシークバー）。同上
    Q_INVOKABLE void reverse();
    Q_INVOKABLE void stepBack();       // ◀| ジャンプ量だけ戻る
    Q_INVOKABLE void stepForward();    // |▶ ジャンプ量だけ進む
    Q_INVOKABLE void toRangeStart();   // |◀
    Q_INVOKABLE void toRangeEnd();     // ▶|
    Q_INVOKABLE void cutStart();       // [
    Q_INVOKABLE void cutEnd();         // ]

    Q_INVOKABLE void scrub(int frame);          // スライダー操作中
    Q_INVOKABLE void scrubRelease(int frame);   // 離したとき（高精度シーク）
    Q_INVOKABLE void setRangeStartFrame(int frame);
    Q_INVOKABLE void setRangeEndFrame(int frame);
    // 範囲つまみを離したとき。つまみに押された再生位置を高精度シークで確定する
    Q_INVOKABLE void rangeDragFinished();

    Q_INVOKABLE void screenshot();
    Q_INVOKABLE void openScreenshotSettings();
    Q_INVOKABLE void openDecodeSettings();   // ファイル → デコード設定…
    Q_INVOKABLE void openEncodeSettings();
    // ウィンドウを閉じてよいか（PresentHost の閉じる操作から）。書き出し中なら確認を出して false（docs/ENCODE_CORE.md 3）
    bool allowWindowClose();
    // その確認で「はい」: 書き出しを中断し、ファイルを閉じ終えてからウィンドウを閉じる
    Q_INVOKABLE void cancelEncodeAndQuit();

    Q_INVOKABLE QString jumpLabel(bool forward) const;   // "+3s" / "-1f" など
    Q_INVOKABLE QString formatFrameTime(int frames) const { return formatFrames(frames); }   // "00:06" など（スライダーの吹き出し）
    // 連番を開いているとき、コマ frame の画像の番号（"#1009"。抜けていれば "#0005 抜け→0004"）。それ以外は空（スライダーの吹き出し）
    Q_INVOKABLE QString frameImageLabel(int frame) const;

signals:
    void stateChanged();
    void frameChanged();
    void rangeChanged();
    void displayChanged();
    void filterChanged();
    void hdrSceneChanged();    // 今の場面の最大の明るさ（動画情報を出していなくても 0.5 秒ごとに見て、変わったときだけ）
    void vrChanged();
    void hdrChanged();        // HDR 素材の表示モード・モニターの HDR の状態
    void jumpChanged();
    void speedChanged();
    void volumeChanged();
    void infoChanged();
    // 動画情報の推移グラフの記録の刻み（1 秒ごと。infoChanged 2 回に 1 回。InfoPanel.sample）
    void infoSampleTick();
    void histogramChanged();
    void perfChanged();
    void pickChanged();
    void screenshotStateChanged(bool busy);
    // エンコード設定を開いた（QML がパネルを出す）
    void encodeSettingsOpened();
    // 自動の判定で連番として開いた（MainView が「この 1 枚だけ開く」ボタン付きの知らせを出す）
    void sequenceNotice(const QString& name, int images);
    // 正しい色で出せない Dolby Vision を開いた（MainView が知らせを出す）
    void dolbyNotice(int profile);
    // 品質重視のフィルタで再生が間に合っていない（MainView が「速さ重視にする」ボタン付きの知らせを出す）
    void filterSlowNotice();
    // 警告・エラーを出す（QML の AlertDialog。重なったら順に出す）。level = "warning" / "error"
    void alertRequested(const QString& level, const QString& title, const QString& text);
    // 書き出し中に閉じる操作が来た（QML が「中止して閉じますか？」を出す）/ 中断が済んだので閉じる（qmlapp.cpp が窓を閉じる）
    void closeConfirmRequested();
    void quitRequested();

    // decode_thread へ
    void send_manual_back1frame();
    void send_manual_pause();
    void send_manual_reverse();
    void send_manual_resumeplayback();
    void send_manual_go1frame();
    void send_manual_slider(int value);
    void send_manual_range_end_slider(int value);
    void send_manual_range_start_slider(int value);
    void send_manual_high_res_slider(int value);
    void decode_please();

private:
    QMetaObject::Connection encodeFinishedConn_;   // start_encode の完了の接続（エラーで終わったら外す）
    void start_decode_thread(const QString& filePath);
    void stop_decode_thread();
    // どのデコーダで開くか（docs/DECODE_CORE.md 3.1）。openFile で調べ、start_decode_thread が使う
    enum class DecodeRoute { None, Nvdec, Cpu };
    struct SourceProbe {
        DecodeRoute route = DecodeRoute::None;
        QString why;                  // None のときの理由（警告に出す）
        QString pixel, audio;         // 動画情報に出す映像・音声の概要
        int     audioCh = 0;
        ImageSequence seq;            // 連番（valid()）か 1 枚の画像（still()）。どちらでもなければ空
        std::vector<ImageLayer> layers;   // EXR のレイヤーと、出すもの（添字）
        int layer = -1;
        int turn = 0;                 // ファイルに書かれた向き（TurnBits）
        VrInfo vr;                    // ファイルに書かれた VR・立体の形式
    };
    VrInfo   vrFile_;                     // 今のファイルに書かれた形式
    VrChoice vrPick_;                     // 手で選んだもの（別のファイルを開くと自動に戻る）
    VrResult vrNow_;                      // 今映している形式
    void applyVr();                       // 形式を決め直して engine へ
    QSize vrSize() const;                 // 向きを直した映像の大きさ
    VrSource exportVr() const;            // 書き出しに付ける形式
    void pickVr(int& field, int value);
    int  fileTurn_ = 0;                   // 今のファイルに書かれた向き
    std::optional<int> turnWanted_;       // 同じファイルを開き直すとき: 今の向きのままにする
    static QString turnText(int turn);    // "右へ 90°" など
    std::vector<ImageLayer> layers_;      // 開いている画像のもの
    int layerIndex_ = -1;
    std::optional<QString> layerWanted_;  // 選んだレイヤーの名前。前後の画像へ移っても同じ名前のものを出す（ファイルを開き直したら忘れる）
    // 番号の付いた画像の開き方（DECODE_CORE.md 4.6）。Auto = 同じ並びが 2 枚以上あれば連番。
    //   ただし、このアプリが保存した画像と、前に「この 1 枚」を選んだ並び（stillSeqs_）は 1 枚で開く
    enum class OpenAs { Auto, Still, Sequence };
    bool openPath(const QString& filePath, OpenAs as);   // 開けなければ警告を出して false（今のファイルはそのまま）
    void closeCurrent();              // 今のファイルを閉じる（closeFile と、次のファイルを開く前）
    void flushNeighborQueue();
    void tryRequestedOpen();
    QString requestedPath_;           // requestOpen で渡されて、まだ開いていないファイル
    ImageSequence group_;             // 今のファイルを含む並び（2 枚以上あるとき。1 枚で開いていても持つ）
    QSet<QString> stillSeqs_;         // 「この 1 枚」を選んだ並び（ImageSequence::key。アプリを閉じるまで）
    bool        opening_ = false;     // 開き始めてから最初のコマが出るまで
    bool        openingStill_ = false;
    bool        noticeSequence_ = false;   // 開き終わったら sequenceNotice を出す
    QString     neighborVideo(int step) const;
    bool        startPaused_ = false; // 止めたまま前後の動画へ移った: 最初のコマで止めておく
    QString     siblingDir_;          // 前後の画像・動画: フォルダと、その中の画像か動画の名前順の一覧
    QStringList siblings_;
    int         siblingIndex_ = -1;
    int         neighborQueue_ = 0;   // 開いている途中に押された前後の移動（開き終わってからまとめて動く）
    ImageSequence openSeq_;           // 今開いている連番（連番でなければ valid() == false。1 枚の画像なら still()。スライダーの画像の番号）
    static SourceProbe probeSource(const QString& filename, const ImageSequence& seq, const std::optional<QString>& layer);   // seq: 連番で開くときの並び（空 = 1 つのファイル）
    SourceProbe probe_;               // openFile で調べた結果（probePath_ のもの）
    QString     probePath_;

    // ---- 止めたデコーダの片付け（GUI スレッドは待たない。docs/DECODE_CORE.md 3.7）----
    //   片付けはデコードスレッドで行い destroyed で知らせる。次のファイルは片付けが終わってから開く
    QList<QThread*> retiringThreads_;            // 止めたスレッド（終わったものから消す。アプリの終了時だけ待つ）
    int     retiringDecoders_ = 0;               // 片付けが終わっていないデコーダの数
    QString pendingOpenPath_;                    // 片付けが終わったら開くファイル（空 = なし）
    bool    engineReleasing_ = false;            // 表示側の後始末（VideoEngine::releaseFileResources）が終わっていない
    qint64  engineReleaseStartNs_ = 0;
    double  engineReleaseMs_ = -1, decoderRetireMs_ = -1;   // 後始末にかかった時間（ログ用）
    void    onEngineReleased();
    void    tryStartPending();                   // 後始末が全部終わっていれば、待っていたファイルを開く
    qint64  retireStartNs_ = 0;                  // 止めた時刻（ログ用）
    void onDecoderRetired();

    // ---- 開いた直後の準備（docs/DECODE_CORE.md 3.8）----
    //   最初のコマを 1 枚だけデコードして止めたまま出し、組がそろったら刻み・再生・音声をそろって始める
    bool    preparing_ = false;
    bool    prepFirstFrame_ = false;      // 最初のコマが届いた
    bool    prepRing_ = false;            // 表示側の組がそろった（VideoEngine::ringCompleted）
    qint64  openNs_ = 0;                  // ファイルを開く指示の時刻（ログ用）
    qint64  prepStartNs_ = 0, prepFirstFrameNs_ = 0, prepRingNs_ = 0;
    void    onRingCompleted();
    void    tryFinishPreparing();

    void    logMemory(const char* when);     // 診断（RENDER_DEBUG）: [mem] の行
    // ---- VRAM 不足の扱い（playercontroller_vram.cpp。残し方は vrampolicy.h）----
    QString openVramShortage() const;        // 開いた後の VRAM の残りが足りなければ説明（空 = 足りる）
    // 画像処理の作業用の VRAM 不足: 畳み込み・ソーベルのパスを入れた順の新しい方から切る
    enum class ConvPass { Gaussian, Sobel, Averaging };
    std::vector<ConvPass> convOnOrder_;      // ON にした順（古い → 新しい）
    void noteConvPass(ConvPass p, bool on);
    void onProcVramShortage(const QString& text, int maxConvPasses);
    void waitRetiringDecoders();
    void deleteFinishedThreads();
    void decode_view(VideoFrame Frame, bool pause, bool reverse);
    void showFrame(const VideoFrame& f);   // 表示するコマの番号・時刻を画面へ（frameChanged）

    // ---- 表示のペース（vblank に合わせて出す。docs/RENDER_CORE.md 2）----
    //   安定した順方向の通常再生だけ、届いたコマを待ち行列に置き、出す sync を決めて 1 枚ずつ出す。
    //   受け取りの返事は出したときに 1 枚ずつ返す（待ち行列は「GUI の未受け取り ≦ 2」の枠の中）
    std::deque<VideoFrame> presentQueue_;
    QTimer  presentTimer_;              // 裏が空かないまま 100ms 経ったら上書きして進める（描画が止まっているときの保険）
    qint64  nextIdealNs_ = 0;           // 次のコマの理想の表示時刻（素材の抜けの分 pts_slip を足す前。0 = 起点を取り直す）
    qint64  pacedFrameDurNs_ = 0;       // 1 コマの長さ（fps × 再生速度から）
    int     pacingEnv_ = -1;            // CUDA_VIEWER_PACING（0 で切る）。-1 = 未読
    quint64 lastTargetGen_ = 0;         // 最後に裏に描いたコマを入れる sync の回数（VideoEngine::setNextReleaseGen）
    // 何 vblank ごとに出すか（1 コマに要る時間が 1 周期に収まらないとき 2 以上。docs/RENDER_CORE.md 3）
    int     presentEveryN_ = 1;
    void    resetDecodeCap();           // デコードの上限を忘れて取り直す（前提が変わった: 再生速度・1 コマの GPU の仕事）
    qint64  presentLowerSinceNs_ = 0;   // 下げてよい状態が続いている起点（下げるのは presentLowerWaitNs_ 続いてから）
    qint64  presentLowerWaitNs_ = 0;    // 下げるまで待つ長さ（初め 0。下げた後すぐ上げたら 1 秒 → 倍。最大 16 秒。noteIntervalRaise）
    qint64  presentLoweredAtNs_ = 0;    // 最後に下げた時刻（その後すぐ遅れたら、下げたのが早すぎた）
    bool    presentMissRaised_ = false; // 今の間隔は予定の vblank に遅れて上げたもの（測り値では 1 つ下で足りる）
    int     presentFramesSinceRaise_ = 0;   // 上げてから画面に出たコマの数（上げる前に予定を決めたコマの遅れで重ねて上げない）
    int     presentEveryVblanks(double perNs, qint64 now);   // 測り値（VideoEngine::frameCycleMs）から。下げるのはここだけ
    void    notePresentMiss(int missCls, qint64 now);        // 処理が予定の sync に間に合わなかった: すぐ 1 つ上げる
    void    noteIntervalRaise(qint64 now);                   // 上げる前に: 下げたのが早すぎたら次に下げるまでの間を倍に
    void    noteWorkChanged();                               // 1 コマの仕事が変わった: 測り値を取り直し、測れたら待たずに決める
    bool    workChanged_ = false;                            // 仕事が変わってから、測り直した値でまだ間隔を決めていない
    RecentSamples<32> expandMs_;                             // 展開の時間（圧縮転送。デコーダが測る。presentEveryVblanks）
    void    setPresentInterval(int n, const QString& why, bool workChanged);
    // リフレッシュより速い再生（目標 fps > 画面のリフレッシュ）: デコードは刻みに任せ、vblank ごとに一番新しいコマを 1 枚出す
    bool    overRefresh_ = false;
    bool    pacingOn_ = false;          // 最後の updatePacing の結果
    // 表示に回らないコマをデコーダが送らずに捨ててよいか（g_display_queue_busy）を今の状態に合わせる
    //   vsync オンのリフレッシュより速い再生で、待ち行列にまだ出していないコマがあるとき true
    void    syncDecodeSkip();
    // リフレッシュより速い再生: データが表示用 GPU に揃ったコマだけを出す候補にする（docs/RENDER_CORE.md 2.3）
    static bool frameDataReady(const VideoFrame& f);   // decode_ready を待たずに調べる（無ければ揃っている）
    void    pruneOverRefreshQueue();                   // 揃った一番新しいコマより古いコマを捨てる（新しい未着のコマは残す）
    QTimer  readyPollTimer_;                           // 揃っていないコマしか無いとき 1ms おきに見直す
    quint64 plannedGen_ = 0;                           // 処理を始める vblank を待っているコマの出す sync（tryPresent。vblankDrawIssued で見直す）
    qint64  pickAnchorNs_ = 0;                         // 最後にコマを選んだ時刻の見込み（出す sync − 処理に要る時間。syncDecodeSkip）
    // その間のデコードの上限（表示を落とさないための余裕。notePresentedForCap）
    double  decodeCapFps_ = 0;          // 刻みの上限（0 = 選んだ再生速度のまま）
    qint64  capTargetDurNs_ = 0;        // 上限を決めたときの選んだ再生速度の 1 コマ（変わったら取り直す）
    bool    capApplied_ = false;        // 上限を刻みに反映している
    bool    capProbing_ = false;        // 上限を戻して試している
    double  capGoodFps_ = 0;            // 取りこぼさなかった上限（戻して試してだめなら、ここへ戻す）
    qint64  capWinStartNs_ = 0;         // 見る区間（約 1 秒）の始まり
    qint64  capLastPresentNs_ = 0;      // 前のコマが出た時刻
    int     capPresents_ = 0, capMisses_ = 0, capArrivals_ = 0;   // 区間の表示数・取りこぼし・届いたコマ
    qint64  capProbeAfterNs_ = 0;       // 次に上限を戻して試してよい時刻
    qint64  capBackoffNs_ = 10000000000LL;   // 戻して取りこぼしたら倍にする
    int     capBadWins_ = 0;            // 取りこぼしが続いた区間の数（2 で下げる）
    void    notePresentedForCap(qint64 presentNs, int missCls, double swapMaxMs, double guiLagMs);
    // 表示のペースのまとめ（10 秒ごとのログ）
    void    notePacingSummary(qint64 presentNs, int missCls, double swapMaxMs, double guiLagMs);
    qint64  sumStartNs_ = 0;
    int     sumPresents_ = 0, sumMiss_[4] = {0, 0, 0, 0}, sumFrame0_ = 0;
    std::vector<double> sumSwap_;
    double  sumGuiLagMax_ = 0;
    int     sumArrived_ = 0, sumDecSkipped_ = 0;   // 届いたコマ / デコーダが送らずに捨てたコマ（表示に回らないと見込んだ）
    int     sumClockMin_ = -1;                     // 表示用 GPU のクロックの最低（MHz）
    // 表示のペースの使い方（ログ。0 = 使わない / 1 = 理想の時刻 / 2 = 一番新しいコマ）
    int     pacingLogMode_ = 0;
    qint64  pacingLogDurNs_ = 0;
    bool    updatePacingInner(const char*& why);
    void    applyDecodeCap();

    // ---- UI の通知を描画を積んだ直後へ寄せる（docs/RENDER_CORE.md 5）----
    //   性能 HUD・動画情報・推移の記録の通知は、表示のペースの最中は印だけ付け、drawIssued の後にまとめて出す
    enum UiTick { UiPerf = 1, UiInfo = 2, UiScene = 4 };
    int     pendingUi_ = 0;
    int     infoTicks_ = 0;
    bool    pacingActive() const;       // 待ち行列にコマがあるか、裏のコマがまだ表に入っていない
    bool    uiPaced() const;            // UI の定期更新を描画の直後まで待たせるか（表示のペースの最中・拍で描いている）
    void    deferUi(int what);          // 表示のペースの最中なら印だけ、そうでなければすぐ出す
    void    emitUi(int what);
    void    flushDeferredUi();          // 印の付いた通知を出す（描画を積んだ直後・待ち行列を空けたとき）
    void    onDrawIssuedUi();           // この拍の描画を積んだ直後: 性能 HUD の集計と印の付いた通知を出す
    void    collectPerf();              // 性能 HUD の集計を取り出す（perfTimer_。表示のペースの最中は onDrawIssuedUi で）
    bool    perfDue_ = false;           // 性能 HUD の集計が描画の直後を待っている

    // videoInfo / gpus の作り置き（バインディングごとに作り直すと 1 回の通知で数 ms かかっていた）
    QVariantMap  buildVideoInfo() const;
    QVariantList buildGpus() const;
    int                  sceneNit_ = 0;                // 画面に出している「今の場面」（updateSceneNit）
    void updateSceneNit();
    quint64              infoGen_ = 0;                 // infoChanged / stateChanged ごとに進む
    mutable quint64      videoInfoGen_ = ~0ull, gpusGen_ = ~0ull;
    mutable QVariantMap  videoInfoCache_;
    mutable QVariantList gpusCache_;
    bool    updatePacing();             // このコマを待ち行列に通すか（条件と 1 コマの長さの更新）
    void    tryPresent(bool force = false);   // 裏が空いていれば次に出すコマを選んで裏に描く（出してよい時刻付き）
    void    flushPresentQueue(bool showNewest);   // 待ち行列を空ける（showNewest なら最後のコマを出す）
    void    replyDecode(bool kick = true);   // デコードへ 1 枚受け取ったと返す（kick: 続けて次をデコードさせる）
    void init_decodethread_complete();
    void setControlsEnabled(bool on);

    void start_fps_thread(double target_fps);
    void stop_fps_thread();
    void set_fps_driving(bool on);
    void start_info_thread();
    void stop_info_thread();

    void start_encode();
    void finished_encode();
    void encode_error_handler(const QString& error);
    // エンコードの状態をここ・デコーダ・VideoEngine に揃えて stateChanged（VideoEngine は ENCODING でエンコーダを作る）
    void setEncodeState(int state);

    void jumpBy(bool forward);
    QString formatFrames(int frames) const;

    // ---- 部品 ----
    VideoEngine*     engine_ = nullptr;
    logfile_control* logFile = nullptr;
    FilterKernel* gaussKernel_ = nullptr;   // ガウシアンの係数
    FilterKernel* avgKernel_   = nullptr;   // 平均化の係数
    MediaProbe*   mediaInfo_   = nullptr;   // プロパティ画面
    EncodeController* encoder_ = nullptr;   // エンコード設定（QML 版）
    ScreenshotSettings* shotSettings_ = nullptr;   // 画像保存設定（QML 版）
    DecodeSettings* decodeSettings_ = nullptr;     // デコード設定（マルチ GPU デコード）
    // デコード設定を反映するために開き直したとき、開き終わったらこのフレームへ戻す（-1 = なし）
    int reopen_frame_ = -1;
    bool keepSourceKind_ = false;   // 次の openPath は同じファイルの開き直し（素材の種類・色の範囲を自動に戻さない）
    bool canChangeSource() const;           // 素材の読み方を変えてよいか
    bool loadLogLut(const QString& path);   // .cube を読んで VideoEngine へ渡す。読めなければ知らせて false
    template <class T> void changeSource(T& setting, T v)   // 素材の読み方の設定を 1 つ変えて当てる（変わらない・変えられないなら何もしない）
    {
        if (setting == v || !canChangeSource()) return;
        setting = v;
        applySource();
    }
    void applySource();             // 選んだ素材の種類・色の範囲を、開いているファイルに当てる
    void reopenForDecodeSettings();

    decode_thread* decodestream = nullptr;
    QThread*       decode__thread = nullptr;
    QThread*       fps_view_thread = nullptr;
    fps_thread*    fpsstream = nullptr;
    info_thread*   infostream = nullptr;
    QTimer         infoTimer_;
    QTimer         perfTimer_;      // 性能 HUD の集計を取り出す（ON のときだけ動く）
    // 回復できない GPU のエラー（gpufault.h）。1 秒ごとに見て、見つけたら止めて再起動を促す。以降は開く・再生・書き出しを断る
    GpuFault       gpuFault_;
    QTimer         gpuFaultTimer_;
    QString        gpuFaultText_;   // 空 = 起きていない
    void onGpuFault(const QString& what);
    bool refuseOnGpuFault();         // 起きていたら知らせて true（開く・再生・書き出しの入口で呼ぶ）
    QVariantMap    perf_;
    void applyPerf();               // HUD の ON/OFF を計測とタイマーへ反映

    // ---- 状態 ----
    bool ready_ = false;
    bool run_decode_thread = false;
    bool sourceReady() const { return run_decode_thread && !opening_; }   // 開き終わっていて、素材の情報（VideoInfo）が今のファイルのもの
    bool controls_enabled_ = false;
    bool pause_flag = false;
    bool reverse_flag = false;
    // 一時停止でないフレームが続いた枚数（コマ送りと連続再生の区別用）
    int  steady_play_frames_ = 0;
    bool render_active_ = false;
    static const int kSteadyPlayFrames = 5;

    // ユーザーが再生（順・逆）を指示している間だけ true（シークやコマ送りでも pause=false のコマが流れるため）
    bool play_intent_ = false;
    // エンコード設定を開いた時点の位置と再生状態（閉じたらここへ戻す）
    int  resume_frame_   = -1;
    bool resume_playing_ = false;
    void setPlayIntent(bool on);

    // 高精度シークの表示保持
    bool   seek_hold_ = false;
    int    seek_target_ = 0;
    QTimer seekHoldTimer_;
    void   highResSeek(int frame);     // send_manual_high_res_slider ＋ 表示保持
    void   clearSeekHold();
    int  FrameNo = 0;
    int  slider_No = 0;
    int  range_start_ = 0;
    int  range_end_ = 0;
    // 範囲つまみで再生位置を押し出したか
    bool range_pushed_play_ = false;
    int  pushed_frame_ = 0;
    void pushPlayIntoRange();
    // 開いたファイルの映像・音声の概要（動画情報に出す。probeSource で読む）
    QString srcPixel_;          // "10bit 4:2:0 · PQ" など
    // フィルタを全画素でかけていて、再生が 3 秒続けて目標の 9 割に届かないか（1 秒ごと。勝手には切り替えない）
    void    checkFilterSpeed();
    QTimer  filterSpeedTimer_;
    bool    filterSlow_ = false;
    int     filterSlowSecs_ = 0, filterFineSecs_ = 0;
    bool    hdrMonitor_ = false;   // setHdrMonitor
    bool    curveHdr_ = false;     // トーンカーブの欄が HDR 用のものか（hdrSource に合わせる）
    QString* activeCurve() const { return curveHdr_ ? g_AppSettings.curve_pts_hdr : g_AppSettings.curve_pts; }
    int     hdrMaxNit_ = 0;
    int     displayBits_ = 0;   // ウィンドウの色バッファの深さ（setDisplayBits。0 = まだ分からない）
    int     outputBits_  = 0;   // モニターへの出力の深さ（setOutputBits。0 = 取れない）
    int     compBits_    = 0;   // 画面合成の深さ（setCompositionBits。0 = 取れない）
    int     composed_    = 1;   // 画面合成を通るか（setComposed）
    bool    deepColor_   = false; // NVIDIA Deep color が有効か（setDeepColorScanout）
    QString srcAudio_;          // "AAC LC · 48 kHz" など
    int     srcAudioCh_ = 0;    // 元のチャンネル数

    int  encode_state = STATE_NOT_ENCODE;
    bool wasCanceled = false;
    bool quitAfterEncode_ = false;   // 閉じる確認で「はい」: 書き出しを閉じ終えたら窓を閉じる

    const DecodeInfo& VideoInfo = DecodeInfoManager::getInstance().getSettings();
};

#endif // PLAYERCONTROLLER_H
