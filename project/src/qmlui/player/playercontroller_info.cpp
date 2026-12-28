// PlayerController のうち、画面に出す情報（動画情報・性能 HUD・GPU の使用率・時刻）
#include "src/qmlui/player/playercontroller.h"
#include "cuda_kernels/orientation.h"
#include "src/videoprocess/decode_thread.h"
#include "src/videoprocess/nvgpu/nvgpudecode.h"
#include "src/videoprocess/seq/image_files.h"
#include "src/qmlui/engine/videoengine.h"
#include "src/qmlui/diag/guiactivity.h"
#include "src/qmlui/settings/filterkernel.h"
#include "src/qmlui/mediaprobe.h"

#include <QStringList>
#include <algorithm>
#include <cmath>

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
    {   // 画面に見えているタイルの列数・行数（タイル分割でなければ 1）と、左上から順に見えているタイルの番号（回転・反転で入れ替わる）
        const int cols = std::max(1, VideoInfo.width_scale), rows = std::max(1, VideoInfo.height_scale), t = engine_ ? engine_->turn() : 0;
        const int dc = (t & kTurnSwap) ? rows : cols, dr = (t & kTurnSwap) ? cols : rows;
        m["tileCols"] = dc;
        m["tileRows"] = dr;
        QVariantList no;
        for (int i = 0; cols * rows > 1 && i < dc * dr; i++) {
            int c, r;
            turnToSourcePixel(t, cols, rows, i % dc, i / dc, c, r);
            no << r * cols + c;
        }
        m["tileNumbers"] = no;
        // 向き（"右へ 90°（ファイルの指定）"。そのままなら空）
        if (fileOpen() && t != 0) m["turn"] = turnText(t) + (t == fileTurn_ ? tr("（ファイルの指定）") : QString());
    }
    const QSize s      = engine_ ? engine_->displaySizeFor(engine_->turn()) : QSize();
    m["vr"]            = vrNow_.text;
    m["width"]         = s.width();
    m["height"]        = s.height();
    m["fps"]           = VideoInfo.fps;
    m["maxFrame"]      = VideoInfo.max_framesNo;
    m["frameNo"]       = frameNo();
    m["hasAudio"]      = VideoInfo.audio;
    m["audioChannels"] = VideoInfo.audio_channels;
    {   // 画素形式 ＋ YUV の色の行列とレンジ（"8bit 4:2:0 · BT.601 (guessed) · Full" など。RGB の素材には付けない）
        QString px = srcPixel_.isEmpty() ? QString("%1bit").arg(VideoInfo.bitdepth) : srcPixel_;
        if (px.contains("モノクロ")) {           // 色の行列は使わない
            if (VideoInfo.color.fullRange) px += " · Full";
        } else if (VideoInfo.color.dovi) {       // Dolby Vision の専用の色形式
            px += " · IPT-PQ";
        } else if (!px.contains("RGB")) {
            px += QString(" · %1").arg(yuvMatrixName(VideoInfo.color.matrix));
            if (VideoInfo.color.matrixGuessed) px += " (guessed)";
            if (VideoInfo.color.fullRange) px += " · Full";
        }
        m["pixel"] = px;
        m["color"] = colorText();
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
    // EXR のレイヤー（"ViewLayer.Depth（Z）· 0.31 = 黒、25.1 = 白"）。1 つだけの普通の画像では出さない
    if (fileOpen() && layerIndex_ >= 0 && layerIndex_ < int(layers_.size())) {
        const ImageLayer& l = layers_[size_t(layerIndex_)];
        QString t = layers_.size() > 1 || !l.name.isEmpty() ? QString("%1（%2）").arg(l.name.isEmpty() ? tr("既定") : l.name, l.channels) : QString();
        if (l.kind != ImageLayer::Kind::Color && VideoInfo.layer_hi > VideoInfo.layer_lo)
            t += tr(" · %1 = 黒、%2 = 白").arg(VideoInfo.layer_lo, 0, 'g', 3).arg(VideoInfo.layer_hi, 0, 'g', 3);
        m["layer"] = t;
    }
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

// 動画情報の Color の行: 素材の色 → 画面への出し方（"HLG 1000 nit → HDR 603 nit"、"P3 (manual) → BT.709" など）。
//   普通の SDR 素材を書いてあるとおりに読んで、そのまま出していれば空（docs/RENDER_CORE.md 1.5・1.8・1.10）
QString PlayerController::colorText() const
{
    const bool hdr = engine_ && engine_->hdrSource();
    const QString wide = wideSdr();
    QStringList src;
    if (VideoInfo.tag.dvProfile > 0)
        src << QString("Dolby Vision %1%2").arg(VideoInfo.tag.dvProfile).arg(VideoInfo.tag.dvOnly && !VideoInfo.tag.dvReadable ? " (unsupported)" : "");
    const bool kindSet = g_AppSettings.source_kind != SOURCE_AUTO;
    if (hdr || kindSet) {
        const bool log = engine_ && engine_->logSource();
        const char* const trc = !hdr ? "SDR" : VideoInfo.color.trc == HDR_TRC_HLG ? "HLG" : "PQ";
        QString kind = log ? logFormatAt(g_AppSettings.log_format).name : trc;
        if (log) {
            if (const int s = g_AppSettings.log_stops10) kind += QString(" %1%2 EV").arg(s > 0 ? "+" : "").arg(s / 10.0, 0, 'f', 1);
            if (VideoInfo.color.logOut != LOG_OUT_LINEAR) kind += QString(" · LUT (%1)").arg(trc);
        } else if (hdr) {
            kind += QString(" %1 nit").arg(qRound(VideoInfo.color.peakNit));
        }
        if (kindSet) kind += " (manual)";
        src << kind;
    }
    if (g_AppSettings.source_prim != SOURCE_PRIM_AUTO && !VideoInfo.color.dovi && !VideoInfo.color.log) {
        static const char* const kPrim[] = { "", "BT.709", "P3", "BT.2020" };
        src << QString("%1 (manual)").arg(QLatin1String(kPrim[std::clamp(g_AppSettings.source_prim, 0, 3)]));
    } else if (!wide.isEmpty()) {
        src << wide;
    }
    QString s = src.join(" · ");
    const VideoEngine::HdrOut out = engine_ ? engine_->hdrOut() : VideoEngine::HdrOut();
    if (!hdr && wide.isEmpty() && !out.on()) return s;
    if (s.isEmpty()) s = "SDR";
    if (!out.on()) return s + (hdr ? " → SDR" : " → BT.709");
    s += " → HDR";
    if (out.maxNit > 0) s += QString(" %1 nit").arg(qRound(out.maxNit));   // 「モニターに合わせる」・HDR 化の最大
    return s;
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
