#ifndef ENCODECONTROLLER_H
#define ENCODECONTROLLER_H

// ==============================================================
// EncodeController（Qt Quick 版のエンコード設定）
//
//   値の持ち方・制約・換算・GPU 割り当ての規則は encode_setting と同じ。
//   違い:
//     ・コンボの「行を隠す」代わりに、選べる候補だけのリストを渡す
//       （QML 側は value で選択を持つのでインデックスのずれを気にしなくてよい）
//     ・制約の連鎖（タイル → コーデック → B フレーム／チューニング …）は normalize() で一括して解く
//
//   QML へは context property "encoder" として公開する。
// ==============================================================

#include <QObject>
#include <QVariantList>
#include <QVariantMap>
#include <QElapsedTimer>
#include <QTimer>
#include <map>
#include <vector>
#include <algorithm>
#include <cmath>
#include "src/main/__global__.h"
#include "src/videoprocess/encode/encode_chroma.h"

class EncodeController : public QObject
{
    Q_OBJECT

    // ---- 状態 ----
    Q_PROPERTY(bool encoding  READ encoding  NOTIFY stateChanged)
    Q_PROPERTY(QString statusText READ statusText NOTIFY stateChanged)
    Q_PROPERTY(bool finishedOk READ finishedOk NOTIFY stateChanged)
    Q_PROPERTY(int  progressValue READ progressValue NOTIFY progressChanged)
    Q_PROPERTY(int  progressMax   READ progressMax   NOTIFY progressChanged)
    Q_PROPERTY(double encodeFps   READ encodeFps     NOTIFY progressChanged)   // エンコード速度（直近 0.5 秒）
    Q_PROPERTY(QString summary READ summary NOTIFY changed)

    // ---- ファイル ----
    Q_PROPERTY(QString path          READ path          NOTIFY changed)
    Q_PROPERTY(bool    separateFiles READ separateFiles WRITE setSeparateFiles NOTIFY changed)

    // ---- 選択肢（[{text, value}]、選べるものだけ）と現在値 ----
    Q_PROPERTY(QVariantList containerOptions READ containerOptions NOTIFY changed)
    Q_PROPERTY(QVariantList codecOptions     READ codecOptions     NOTIFY changed)
    Q_PROPERTY(QVariantList framerateOptions READ framerateOptions NOTIFY changed)
    Q_PROPERTY(QVariantList splitOptions     READ splitOptions     NOTIFY changed)
    Q_PROPERTY(QVariantList tileOptions      READ tileOptions      NOTIFY changed)
    Q_PROPERTY(QVariantList presetOptions    READ presetOptions    NOTIFY changed)
    Q_PROPERTY(QVariantList tuneOptions      READ tuneOptions      NOTIFY changed)
    Q_PROPERTY(QVariantList gopOptions       READ gopOptions       NOTIFY changed)
    Q_PROPERTY(QVariantList bframeOptions    READ bframeOptions    NOTIFY changed)
    Q_PROPERTY(QVariantList rcOptions        READ rcOptions        NOTIFY changed)
    Q_PROPERTY(QVariantList passOptions      READ passOptions      NOTIFY changed)
    Q_PROPERTY(QVariantList basisOptions     READ basisOptions     NOTIFY changed)
    Q_PROPERTY(QVariantList audioCodecOptions READ audioCodecOptions NOTIFY changed)
    // 書き出しのビット深度。10bit を選べるのは 10bit 経路の素材 × HEVC / AV1 のときだけ
    Q_PROPERTY(QVariantList depthOptions READ depthOptions NOTIFY changed)
    Q_PROPERTY(QVariant depth READ depth NOTIFY changed)          // 実際に使う値（8 / 10）
    // 色差（420 / 422 / 444）。4:2:0 以外を選べるのは HEVC で、表示用の GPU が対応しているときだけ
    Q_PROPERTY(QVariantList chromaOptions READ chromaOptions NOTIFY changed)
    Q_PROPERTY(QVariant chroma READ chromaValue NOTIFY changed)   // 実際に使う値
    Q_PROPERTY(QString chromaNote READ chromaNote NOTIFY changed)   // 希望どおりにならない・再生の条件がある（無ければ空）
    // 8bit 化のディザ（"1" / "0"）。10bit 経路の素材を 8bit で書き出すときだけ出す
    Q_PROPERTY(QVariantList ditherOptions READ ditherOptions CONSTANT)
    Q_PROPERTY(QVariant dither READ dither NOTIFY changed)
    Q_PROPERTY(bool showDither READ showDither NOTIFY changed)
    // HDR 素材の書き出しの色（"source" = 元の動画に合わせる / "sdr"）。HDR 素材のときだけ出す
    Q_PROPERTY(QVariantList colorModeOptions READ colorModeOptions NOTIFY changed)
    Q_PROPERTY(QVariant colorMode READ colorMode NOTIFY changed)
    Q_PROPERTY(bool showColorMode READ showColorMode NOTIFY changed)

    Q_PROPERTY(QVariant container READ container NOTIFY changed)
    Q_PROPERTY(QVariant codec     READ codec     NOTIFY changed)
    Q_PROPERTY(QVariant framerate READ framerate NOTIFY changed)
    Q_PROPERTY(QVariant split     READ split     NOTIFY changed)
    Q_PROPERTY(QVariant tile      READ tile      NOTIFY changed)
    Q_PROPERTY(QVariant preset    READ preset    NOTIFY changed)
    Q_PROPERTY(QVariant tune      READ tune      NOTIFY changed)
    Q_PROPERTY(QVariant gop       READ gop       NOTIFY changed)
    Q_PROPERTY(QVariant bframes   READ bframes   NOTIFY changed)
    Q_PROPERTY(QVariant rc        READ rc        NOTIFY changed)
    Q_PROPERTY(QVariant pass      READ pass      NOTIFY changed)
    Q_PROPERTY(QVariant basis     READ basis     NOTIFY changed)
    Q_PROPERTY(QVariant audioCodec READ audioCodec NOTIFY changed)
    Q_PROPERTY(bool bframeEditable READ bframeEditable NOTIFY changed)

    // ---- ビットレート / 品質 ----
    Q_PROPERTY(bool showTarget  READ showTarget  NOTIFY changed)
    Q_PROPERTY(bool showMax     READ showMax     NOTIFY changed)
    Q_PROPERTY(bool showQuality READ showQuality NOTIFY changed)
    Q_PROPERTY(bool showBasis   READ showBasis   NOTIFY changed)
    Q_PROPERTY(int  targetRate  READ targetRate  NOTIFY changed)
    Q_PROPERTY(int  targetMin   READ rateMin     NOTIFY changed)
    Q_PROPERTY(int  targetMax   READ targetHi    NOTIFY changed)
    Q_PROPERTY(int  maxRate     READ maxRate     NOTIFY changed)
    Q_PROPERTY(int  maxMin      READ rateMin     NOTIFY changed)
    Q_PROPERTY(int  maxMax      READ rateHi      NOTIFY changed)
    Q_PROPERTY(int  quality     READ quality     NOTIFY changed)
    Q_PROPERTY(QString qualityLabel READ qualityLabel NOTIFY changed)
    Q_PROPERTY(QString qualityFlag  READ qualityFlag  NOTIFY changed)
    Q_PROPERTY(QString rateUnit     READ rateUnit     NOTIFY changed)
    Q_PROPERTY(QString rateInfoTarget READ rateInfoTarget NOTIFY changed)
    Q_PROPERTY(QString rateInfoMax    READ rateInfoMax    NOTIFY changed)
    Q_PROPERTY(QString vramInfo       READ vramInfo       NOTIFY changed)
    // 幅・高さが奇数で切り詰めて書き出すときの注記（偶数なら空）
    Q_PROPERTY(QString sizeNote       READ sizeNote       NOTIFY changed)
    Q_PROPERTY(QString blockReason    READ blockReason    NOTIFY changed)   // 空でなければ書き出せない（開始ボタンを無効に）

    // ---- 音声 ----
    Q_PROPERTY(bool audioAvailable READ audioAvailable NOTIFY changed)
    Q_PROPERTY(bool audioEnabled   READ audioEnabled   WRITE setAudioEnabled NOTIFY changed)
    Q_PROPERTY(bool audioLossless  READ audioLossless  NOTIFY changed)
    Q_PROPERTY(int  audioBitrate   READ audioBitrate   NOTIFY changed)   // kbps
    Q_PROPERTY(int  audioGain      READ audioGain      NOTIFY changed)   // dB

    // ---- マルチ GPU ----
    Q_PROPERTY(QVariantList gpus  READ gpus  NOTIFY changed)
    // 使用率・メモリは別プロパティで 1 秒ごとに更新（gpus の行を作り直さないので操作中の重みに影響しない）
    //   gpus と同じ並び。[{id, encUsage, gpuUsage, g3d, cuda, memUsed, memMax}]（g3d / cuda は取れない環境で -1）
    Q_PROPERTY(QVariantList gpuStats READ gpuStats NOTIFY statsChanged)
    Q_PROPERTY(bool multiGpu      READ multiGpu NOTIFY changed)
    // 別 GPU へ送るタイルの圧縮（"none" / "ans" / "bitcomp" / "cascaded"）と差分（"1" / "0"）。
    //   xferUsed = 表示用以外の GPU にタイルを割り当てているか（無ければ転送しないので使わない）
    Q_PROPERTY(QVariantList xferCodecOptions READ xferCodecOptions CONSTANT)
    Q_PROPERTY(QVariantList xferDeltaOptions READ xferDeltaOptions CONSTANT)
    Q_PROPERTY(QVariant xferCodec READ xferCodec NOTIFY changed)
    Q_PROPERTY(QVariant xferDelta READ xferDelta NOTIFY changed)
    Q_PROPERTY(bool     xferUsed  READ xferUsed  NOTIFY changed)
    Q_PROPERTY(QString  xferNote  READ xferNote  NOTIFY changed)     // 使わない理由・「なし」のときの勧め（無ければ空）
    Q_PROPERTY(QString  sourceXferNote READ sourceXferNote NOTIFY changed)   // 元の動画を読む側の転送が圧縮なし（無ければ空）

public:
    explicit EncodeController(QObject* parent = nullptr);

    // ---- PlayerController から ----
    // 設定画面を開くとき。進捗の範囲もここで決める
    void prepare(int progressMax);
    // 素材を 10bit 経路（RGBA16）で処理しているか（prepare の前に PlayerController が渡す）
    void setSourceHighBit(bool on) { src_high_bit_ = on; }
    // HDR 素材の伝達特性（HdrTrc。0 = SDR 素材）。同じく prepare の前に
    void setSourceHdr(int trc) { src_hdr_trc_ = trc; }
    // 元の Log に戻せる素材（LUT を使わない Log）なら、Log の名前。違えば空
    void setSourceLog(const QString& name) { src_log_ = name; }
    // 素材の VR・立体の形式と、向きを直した大きさ。記載の元になり、保存名の末尾に目印を足す（前に足したものは外す）
    void setSourceVr(const VrSource& vr, const QSize& size);
    void setProgress(int value, int framesWritten);   // value: 範囲の先頭から何コマ目まで進んだか
    void noteUncompressed();       // 転送の圧縮を準備できなかった（進捗の所に出す）
    // 最後まで終わった
    void encodeEnded(const QString& elapsed, int framesWritten, int position);   // framesWritten: 実際に書いたコマ数、position: 着いた位置
    // エンコーダの初期化に失敗した（開始前の状態へ戻す）
    void encodeFailed(const QString& message);

    // ---- QML から ----
    Q_INVOKABLE void browsePath();
    Q_INVOKABLE void setValue(const QString& key, const QVariant& value);
    Q_INVOKABLE void setTargetRate(int v);
    Q_INVOKABLE void setMaxRate(int v);
    Q_INVOKABLE void setQuality(int v);
    Q_INVOKABLE void setAudioBitrate(int kbps);
    Q_INVOKABLE void setAudioGain(int db);
    Q_INVOKABLE void setGpuWeight(int deviceId, int weight);
    Q_INVOKABLE void start();
    Q_INVOKABLE void cancel();
    // 閉じる。エンコード中は閉じない（false を返す）
    Q_INVOKABLE bool close();

    // ---- getter ----
    bool encoding() const { return encoding_; }
    QString statusText() const { return status_; }
    bool finishedOk() const { return finished_ok_; }
    int  progressValue() const { return progress_; }
    double encodeFps() const { return encode_fps_; }
    int  progressMax() const { return progress_max_; }
    QString summary() const;

    QString path() const { return es().encode_path; }
    bool separateFiles() const { return es().separate_files; }
    void setSeparateFiles(bool on);

    QVariantList containerOptions() const;
    QVariantList codecOptions() const;
    QVariantList framerateOptions() const;
    QVariantList splitOptions() const;
    QVariantList tileOptions() const;
    QVariantList presetOptions() const;
    QVariantList tuneOptions() const;
    QVariantList gopOptions() const;
    QVariantList bframeOptions() const;
    QVariantList rcOptions() const;
    QVariantList passOptions() const;
    QVariantList basisOptions() const;
    QVariantList audioCodecOptions() const;
    QVariantList depthOptions() const;
    QVariant depth() const { return out10() ? 10 : 8; }
    bool out10() const { return encode_out_10bit(es(), src_high_bit_, src_hdr_trc_ != 0); }
    QVariantList chromaOptions() const;
    ChromaFmt chroma() const { return encode_chroma(es(), out10()); }
    QVariant chromaValue() const { return chromaCode(chroma()); }
    QString chromaNote() const;
    bool keepLog() const { return encode_keep_log(es(), src_hdr_trc_ != 0, !src_log_.isEmpty()); }
    bool keepHdr() const { return encode_keep_hdr(es(), src_hdr_trc_ != 0); }
    QVariantList ditherOptions() const;
    QVariant dither() const { return es().dither ? "1" : "0"; }
    bool showDither() const { return src_high_bit_ && !out10(); }
    QVariantList colorModeOptions() const;
    QVariant colorMode() const { return es().color_mode == "log" && src_log_.isEmpty() ? QStringLiteral("source") : es().color_mode; }
    bool showColorMode() const { return src_hdr_trc_ != 0; }
    QVariantList xferCodecOptions() const;
    QVariantList xferDeltaOptions() const;
    QVariant xferCodec() const { return xferUsed() ? QVariant(es().xfer_codec) : QVariant("none"); }
    QVariant xferDelta() const { return es().xfer_delta ? "1" : "0"; }
    bool xferUsed() const;
    QString xferNote() const;
    QString sourceXferNote() const;

    QVariant container() const { return es().container; }
    QVariant codec() const     { return es().codec; }
    QVariant framerate() const { return es().save_fps; }
    QVariant split() const     { return es().split_encode_mode; }
    QVariant tile() const      { return es().encode_tile; }
    QVariant preset() const    { return es().preset; }
    QVariant tune() const      { return es().tune; }
    QVariant gop() const       { return es().gop_size; }
    QVariant bframes() const   { return es().b_frames; }
    QVariant rc() const        { return es().rc_mode; }
    QVariant pass() const      { return es().pass_mode; }
    QVariant basis() const     { return es().bitrate_basis; }
    QVariant audioCodec() const { return es().audio_codec; }
    bool bframeEditable() const { return bframe_capable_; }

    bool showTarget() const;
    bool showMax() const;
    bool showQuality() const;
    bool showBasis() const { return showTarget() || showMax(); }
    int  targetRate() const { return target_; }
    int  maxRate() const { return max_; }
    int  rateMin() const { return unit(); }
    int  rateHi() const { return 1000 * unit(); }
    int  targetHi() const { return es().rc_mode == "vbr" ? max_ : rateHi(); }
    int  quality() const { return es().cq; }
    QString qualityLabel() const;
    QString qualityFlag() const;
    QString rateUnit() const;
    QString rateInfoTarget() const;
    QString rateInfoMax() const;
    QString vramInfo() const;
    QString sizeNote() const;
    QString blockReason() const;

    bool audioAvailable() const;
    bool audioEnabled() const { return es().audio_enable; }
    void setAudioEnabled(bool on);
    bool audioLossless() const;
    int  audioBitrate() const { return std::clamp(es().audio_bitrate / 1000, 64, 512); }
    int  audioGain() const { return std::clamp(int(std::lround(es().audio_gain_db)), -30, 30); }

    QVariantList gpus() const;
    QVariantList gpuStats() const;
    bool multiGpu() const { return g_GPUInfo.size() > 1 && !encoding_; }

signals:
    void changed();
    void stateChanged();
    void progressChanged();
    void statsChanged();

    // PlayerController へ
    void encodeStartRequested();
    void encodeStopRequested();
    void closed();

private:
    // 書き込みは EncodeSettingsManager の friend としてだけ行う
    EncodeSettings& es() { return EncodeSettingsManager::getInstance().getSettingsNonConst(); }
    const EncodeSettings& es() const { return EncodeSettingsManager::getInstance().getSettings(); }
    const DecodeInfo& VideoInfo = DecodeInfoManager::getInstance().getSettings();

    void loadFromSettings();       // ini → 表示値
    void normalize();              // 選べない値を選べる値へ寄せる（制約の連鎖をまとめて解く）
    void applyRateRange();         // ビットレートの範囲（1 本あたり 1〜1000 Mbps）
    void applyContainerToPath();
    void syncContainerFromPath();
    std::vector<int> encodeWeights() const;   // 割り振りに使う重み（g_GPUInfo の並び）
    void updateTileAllocation();   // 重み → GPU ごとのタイル数
    QString gpuBlock(const GPUInfo& g) const;   // 今の設定で、その GPU をエンコードに使えない理由（空 = 使える）
    void applyGpuRestriction();    // 使えない GPU の重みを 0 に（戻すときは元の重み）
    std::vector<int> buildTileGpuMap() const;
    // VRAM の見積もりと各 GPU の空きを比べる。足りない GPU があればその文言（空 = 足りる）。見積もりはログにも出す
    QString vramShortage(const std::vector<int>& tileGpuMap, bool compact) const;   // compact: 短い待ち行列で始めるとき
    struct VramCost { double encode, send, recv, fixed; };   // バイト。1 タイルあたり: エンコードする GPU・別 GPU へ送る表示用 GPU・受け取る GPU / エンコードする GPU ごと
    VramCost vramCost(bool compact) const;
    static std::map<int, double> vramNeed(const VramCost& c, const std::vector<int>& tileGpuMap);
    bool    weightsCanFit(const VramCost& c, int total, const std::map<int, double>& usable) const;
    QString vramAdvice(const std::vector<int>& shortDevs) const;
    static QString fileCheck(const QString& filePath);

    int  unit() const { return es().bitrate_basis == "total" ? std::max(1, es().encode_tile) : 1; }
    bool primaryAv1() const;
    // 書き出す大きさ = 画面（素材 × タイル）を偶数に切り下げたもの（save_encode と同じ。奇数なら右端・下端を 1 画素捨てる）
    int  rawCanvasW() const { return VideoInfo.width  * VideoInfo.width_scale; }
    int  rawCanvasH() const { return VideoInfo.height * VideoInfo.height_scale; }
    int  canvasW() const { return rawCanvasW() & ~1; }
    int  canvasH() const { return rawCanvasH() & ~1; }
    // 1 タイルの大きさ（書き出す大きさをタイルの並びで割ったもの）と、エンコーダのリングの段数（save_encode と同じ式）
    int  tileW() const { return canvasW() / std::max(1, es().width_tile); }
    int  tileH() const { return canvasH() / std::max(1, es().height_tile); }
    int  encodeRing(bool compact = false) const;
    static const GPUInfo* findGpu(int deviceId);   // g_GPUInfo から（無ければ nullptr）
    void refuseStart(const QString& why);          // 始めない理由を status_ に出す（start の前の確かめ）
    // GeForce（TITAN を含む）は NVENC の同時セッションがシステム全体で 8 本まで（プロ向けの GPU は制限なし）。1 タイル = 1 本
    static constexpr int kGeForceEncodeSessions = 8;
    static bool sessionLimitedGpu(const GPUInfo& g);
    bool allEncodeGpusSessionLimited() const;   // エンコードに使う GPU（重み 1 以上）が全部 GeForce
    bool tileFits(int tiles) const;             // 並び・偶数・NVENC の 1 本の上限（8192）だけを見る
    bool tileAllowed(int tiles) const;          // tileFits ＋ GeForce の本数
    bool codecAllowed(const QString& c) const;
    bool wantHdr() const { return src_hdr_trc_ != 0 && es().color_mode != "sdr"; }   // HDR のまま書き出したい（H.264 は選べない）
    bool bframeAllowed(int bf) const;
    bool tuneAllowed(const QString& t) const;

    // 表示中のビットレート（Mbps）。"total" のときはファイル全体の合計
    //   EncodeSettings へは start() で 1 本あたりに割り戻して入れる
    int target_ = 100;
    int max_    = 1000;

    bool bframe_capable_ = true;    // B フレームを使える GPU（CC 7.5 以上 = Turing 以降）
    bool src_high_bit_ = false;     // 素材が 10bit 経路（10bit 出力を選べる条件の 1 つ）
    int  src_hdr_trc_ = 0;          // HDR 素材の伝達特性（HdrTrc）
    QString src_log_;               // 元の Log に戻せる素材の Log の名前
    QString codecBeforeHdr_;        // HDR のために HEVC へ替える前のコーデック（SDR に戻ったら戻す）
    bool encoding_ = false;
    bool canceled_ = false;
    bool finished_ok_ = false;
    QString status_;
    bool refused_ = false;          // status_ が始められなかった理由（設定を変えたら消す）
    int  progress_ = 0;
    QTimer statsTimer_;               // 設定画面を開いている間だけ動く（1 秒）
    // エンコード速度の計測
    double        encode_fps_ = 0.0;
    QElapsedTimer fpsTimer_;          // 区間計測（0.5 秒ごとに更新）
    int           fpsBase_ = 0;       // 区間の開始フレーム数
    QElapsedTimer totalTimer_;        // 開始からの経過（平均 fps 用）
    int  progress_max_ = 1;

    // GPU ごとの割り当てタイル数（deviceID → tiles）
    std::vector<std::pair<int,int>> gpu_tiles_;
};

#endif // ENCODECONTROLLER_H
