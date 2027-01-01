#include "src/qmlui/settings/encodecontroller.h"
#include "src/main/vrampolicy.h"
#include "src/videoprocess/nvgpu/decode_gpu_map.h"   // canMoveDecodeTiles
#include "src/qmlui/settings/decodesettings.h"   // 転送の圧縮の選択肢（共用）
#include "src/qmlui/player/vrsource.h"   // vrNameMark
#include "src/qmlui/diag/gpumemlog.h"        // 始める前の VRAM の空き
#include "cuda_kernels/hdr_color.h"   // HdrTrc
#include <map>
#include <numeric>

#include <QFileDialog>
#include <QFileInfo>
#include <QDir>
#include <QStorageInfo>
#include <QFile>
#include <QRegularExpression>
#include <QDebug>

namespace {
QVariantMap opt(const QString& text, const QVariant& value)
{
    QVariantMap m;
    m["text"]  = text;
    m["value"] = value;
    return m;
}
bool av1Capable(const GPUInfo& g) { return g.CC_major > 8 || (g.CC_major == 8 && g.CC_minor >= 9); }
}

EncodeController::EncodeController(QObject* parent)
    : QObject(parent)
{
    // 使用率・メモリの表示更新（info_thread が 1 秒ごとに g_GPUInfo を更新している）
    statsTimer_.setInterval(1000);
    connect(&statsTimer_, &QTimer::timeout, this, &EncodeController::statsChanged);

    // B フレームは Turing（CC 7.5）以降
    if (!g_GPUInfo.empty()) {
        const GPUInfo& g = g_GPUInfo[0];
        bframe_capable_ = (g.CC_major > 7 || (g.CC_major == 7 && g.CC_minor >= 5));
    }
    loadFromSettings();
    normalize();

    // 始められなかった理由は、設定を変えたら消す（前の設定の数字が残るため）
    connect(this, &EncodeController::changed, this, [this] {
        if (!refused_) return;
        refused_ = false;
        status_.clear();
        emit stateChanged();
    });
}

// ==============================================================
// 初期化
// ==============================================================
void EncodeController::loadFromSettings()
{
    EncodeSettings& s = es();

    // 知らない値は既定へ倒す
    auto oneOf = [](const QString& v, const QStringList& list, const QString& def) {
        return list.contains(v) ? v : def;
    };
    s.codec     = oneOf(s.codec, {"h264_nvenc", "hevc_nvenc", "av1_nvenc"}, "h264_nvenc");
    if (s.codec == "av1_nvenc" && !primaryAv1()) s.codec = "hevc_nvenc";
    s.color_mode = oneOf(s.color_mode, {"source", "sdr", "log"}, "source");
    s.split_encode_mode = oneOf(s.split_encode_mode, {"0", "1"}, "0");
    s.preset    = oneOf(s.preset, {"p1","p2","p3","p4","p5","p6","p7"}, "p1");
    s.tune      = oneOf(s.tune, {"default","hq","ll","ull","lossless"}, "default");
    s.rc_mode   = oneOf(s.rc_mode, {"cbr","vbr","cqp","cq"}, "cbr");
    s.pass_mode = oneOf(s.pass_mode, {"1pass","2pass-quarter-res","2pass-full-res"}, "1pass");
    s.bitrate_basis = (s.bitrate_basis == "total") ? "total" : "stream";
    s.container = oneOf(s.container, {"mp4","mkv","mov"}, "mp4");
    if (!QList<int>{1,15,30,60,120,250,300}.contains(s.gop_size)) s.gop_size = 1;
    if (!tileCountSupported(s.encode_tile)) s.encode_tile = 1;
    s.b_frames = std::clamp(s.b_frames, 0, 7);
    if (!bframe_capable_) s.b_frames = 0;
    s.cq = std::clamp(s.cq, 1, 51);
    tileGrid(s.encode_tile, s.width_tile, s.height_tile);

    // 保存値は常に 1 本あたり。表示単位へ戻す
    target_ = s.target_bit_rate / 1000000 * unit();
    max_    = s.max_bit_rate    / 1000000 * unit();

    // コンテナはパスの拡張子から決める（muxer を決めるのは拡張子）
    syncContainerFromPath();
}

// ==============================================================
// 制約
// ==============================================================
bool EncodeController::primaryAv1() const
{
    for (const auto& g : g_GPUInfo)
        if (g.openglEnable) return av1Capable(g);
    return false;
}

// 幅・高さが奇数のときの注記（書き出しは偶数に切り詰める。save_encode）
QString EncodeController::sizeNote() const
{
    const int W = rawCanvasW(), H = rawCanvasH();
    if (W == canvasW() && H == canvasH()) return {};
    QStringList cut;
    if (W != canvasW()) cut << "右端 1 列";
    if (H != canvasH()) cut << "下端 1 行";
    return QString("幅・高さが奇数のため %1×%2 で書き出します（%3 を除く）").arg(canvasW()).arg(canvasH()).arg(cut.join("・"));
}

// GeForce か（NVENC の同時セッションの制限がある GPU。名前で見る。TITAN も GeForce と同じ扱い）
bool EncodeController::sessionLimitedGpu(const GPUInfo& g)
{
    return g.deviceName.contains(QLatin1String("GeForce"), Qt::CaseInsensitive)
        || g.deviceName.contains(QLatin1String("TITAN"), Qt::CaseInsensitive);
}

// エンコードに使う GPU（重み 1 以上。表示用 GPU は、使えない色差のときのほかは必ず 1 以上）が全部 GeForce か。
//   そのときはタイル（= NVENC のセッション）を 8 本までしか出さない。プロ向けの GPU が混ざっていれば 16 本まで出し、
//   GeForce に割り当てた本数は開始の前に確かめる（start）
bool EncodeController::allEncodeGpusSessionLimited() const
{
    const std::vector<int> w = encodeWeights();
    bool any = false;
    for (size_t i = 0; i < w.size(); i++) {
        if (w[i] <= 0) continue;
        if (!sessionLimitedGpu(g_GPUInfo[i])) return false;
        any = true;
    }
    return any;
}

bool EncodeController::tileAllowed(int tiles) const
{
    if (tiles > kGeForceEncodeSessions && allEncodeGpusSessionLimited()) return false;
    return tileFits(tiles);
}

bool EncodeController::tileFits(int tiles) const
{
    const int W = canvasW(), H = canvasH();
    // 1 タイルの幅・高さが偶数で割り切れること（4:2:0。奇数だと NVENC が偶数に切り上げて書き出し、
    //   余った列が未初期化のまま入る。例: 1366 の 2 分割 = 683 → 1368 幅のファイルになり色がにじむ）
    int wt = 1, ht = 1;
    if (!tileGrid(tiles, wt, ht)) return false;   // 並びの決まらない本数（cuda_kernels/tile_layout.h）
    if (tiles > 1 && (W % (2 * wt) != 0 || H % (2 * ht) != 0)) return false;
    // 1 タイルが NVENC の上限（8192）以内（H.264 の 4096 は codecAllowed）
    return W / wt <= 8192 && H / ht <= 8192;
}

// 書き出せない理由（空 = 書き出せる）。選べるタイル数が 1 つも無いとき（32K は 4×4 = 16 本だけ。1 本 8192 まで）
QString EncodeController::blockReason() const
{
    for (int t : {1, 2, 4, 8, 16}) if (tileAllowed(t)) return {};
    int need = 0;   // セッションの制限が無ければ選べる最小の本数
    for (int t : {1, 2, 4, 8, 16}) if (tileFits(t)) { need = t; break; }
    if (need > 0)
        return QString("この GPU 構成では %1×%2 を書き出せません（%3 タイル必要、GeForce は同時 %4 本まで）")
            .arg(canvasW()).arg(canvasH()).arg(need).arg(kGeForceEncodeSessions);
    return QString("%1×%2 は書き出せません（1 タイル 8192×8192 まで）").arg(canvasW()).arg(canvasH());
}

bool EncodeController::codecAllowed(const QString& c) const
{
    if (c == "h264_nvenc") {
        if (wantHdr()) return false;   // NVENC の H.264 は 8bit だけ
        int wt = 1, ht = 1;
        tileGrid(es().encode_tile, wt, ht);
        return !(canvasW() / wt > 4096 || canvasH() / ht > 4096);
    }
    if (c == "av1_nvenc")
        return primaryAv1() && es().container != "mov";   // mov muxer は AV1 を素直に受けない
    return true;
}

bool EncodeController::bframeAllowed(int bf) const
{
    if (!bframe_capable_) return bf == 0;
    const EncodeSettings& s = es();
    if (s.gop_size == 1)        return bf == 0;
    if (s.encode_tile > 1)      return bf == 0;
    if (s.codec == "h264_nvenc") return bf <= 4;
    if (s.codec == "hevc_nvenc") return bf <= 5;
    return true;                                  // av1
}

bool EncodeController::tuneAllowed(const QString& t) const
{
    const EncodeSettings& s = es();
    if (s.gop_size == 1)        return t == "ll" || t == "ull";
    if (s.encode_tile > 1)      return t != "lossless";
    if (s.codec == "av1_nvenc") return t != "lossless";
    return true;
}

// 選べなくなった値を選べる値へ寄せる。順序に意味がある:
//   タイル → (分割数) → コーデック → B フレーム / チューニング → 音声 → GPU → レート
void EncodeController::normalize()
{
    EncodeSettings& s = es();

    // タイル: 選べなければ、それ以上で最初に選べるもの。
    //   それも無ければ（割り切れない解像度）それ未満で一番多いもの、最後は 1
    if (!tileAllowed(s.encode_tile)) {
        int pick = 0;
        for (int t : {1, 2, 4, 8, 16}) if (t >= s.encode_tile && tileAllowed(t)) { pick = t; break; }
        if (!pick) for (int t : {16, 8, 4, 2}) if (t < s.encode_tile && tileAllowed(t)) { pick = t; break; }
        s.encode_tile = pick ? pick : 1;
    }
    tileGrid(s.encode_tile, s.width_tile, s.height_tile);

    // コーデック: H.264 / AV1 が使えないときは HEVC へ
    //   HDR のために替えたものは、HDR で書き出さなくなったら元へ戻す
    if (!codecAllowed(s.codec)) {
        if (wantHdr() && s.codec == "h264_nvenc") codecBeforeHdr_ = s.codec;
        s.codec = "hevc_nvenc";
    } else if (!wantHdr() && !codecBeforeHdr_.isEmpty()) {
        if (codecAllowed(codecBeforeHdr_)) s.codec = codecBeforeHdr_;
        codecBeforeHdr_.clear();
    }

    // B フレーム: 使える範囲の上限まで下げる
    while (s.b_frames > 0 && !bframeAllowed(s.b_frames)) s.b_frames--;

    // チューニング: default/hq は ll へ、lossless は ull へ
    if (!tuneAllowed(s.tune))
        s.tune = (s.tune == "lossless") ? "ull" : "ll";
    if (!tuneAllowed(s.tune)) s.tune = "ull";

    // 音声コーデック: コンテナに入らないものは AAC へ
    {
        const bool pcm_ok  = (s.container != "mp4");
        const bool flac_ok = (s.container != "mov");
        const QString a = s.audio_codec;
        if ((a.startsWith("pcm_") && !pcm_ok) || (a == "flac" && !flac_ok) ||
            !(a == "aac" || a == "flac" || a.startsWith("pcm_")))
            s.audio_codec = "aac";
    }

    s.cq = std::clamp(s.cq, 1, 51);

    applyGpuRestriction();
    updateTileAllocation();
    applyRateRange();
}

// ==============================================================
// 選択肢
// ==============================================================
QVariantList EncodeController::containerOptions() const
{
    return { opt("MP4 (.mp4)", "mp4"), opt("MKV (.mkv)", "mkv"), opt("MOV (.mov)", "mov") };
}

QVariantList EncodeController::codecOptions() const
{
    QVariantList l;
    for (const char* c : {"h264_nvenc", "hevc_nvenc", "av1_nvenc"})
        if (codecAllowed(c)) l << opt(c, QString(c));
    return l;
}

QVariantList EncodeController::framerateOptions() const
{
    QList<double> v = {1, 2, 5, 10, 15, 20, 24, 30, 60, 120, 240, 300};
    if (VideoInfo.fps > 0 && !v.contains(VideoInfo.fps)) v << VideoInfo.fps;
    if (es().save_fps > 0 && !v.contains(es().save_fps)) v << es().save_fps;
    std::sort(v.begin(), v.end());
    QVariantList l;
    for (double f : v) l << opt(QString::number(f), f);
    return l;
}

// 書き出しのプロファイル（= ビット深度。値は 8 / 10）。表記はコーデックのプロファイル名に合わせる
//   HEVC: Main / Main 10、AV1: Main（8bit）/ Main（10bit。AV1 は 10bit も Main プロファイル）、H.264: 8bit のみ
//   10bit は「10bit 経路の素材 × HEVC / AV1」のときだけ並べる。
//   希望（output_depth）は残すので、H.264 に切り替えて戻すと 10bit に戻る
QVariantList EncodeController::depthOptions() const
{
    const QString c = es().codec;
    if (c.contains("h264")) return { opt("8bit", 8) };
    const bool av1 = c.contains("av1");
    if (const ChromaFmt cf = chroma(); cf != CHROMA_420) {   // HEVC の 4:2:2・4:4:4（8bit の 4:2:2 も Main 4:2:2 10 に入る）
        const QString main = QString("Main %1").arg(chromaName(cf));
        QVariantList l;
        if (!keepHdr()) l << opt(main + (cf == CHROMA_422 ? " 10（8bit）" : "（8bit）"), 8);
        if (keepHdr() || src_high_bit_) l << opt(main + " 10（10bit）", 10);
        return l;
    }
    if (keepHdr()) return { opt(av1 ? "Main（10bit）" : "Main 10（10bit）", 10) };   // HDR は 10bit だけ
    QVariantList l{ opt("Main（8bit）", 8) };
    if (src_high_bit_) l << opt(av1 ? "Main（10bit）" : "Main 10（10bit）", 10);
    return l;
}

// 色差。使えるものだけ並べる（対応する GPU が 1 枚でもあれば使える）
QVariantList EncodeController::chromaOptions() const
{
    QVariantList l{ opt("4:2:0（標準）", 420) };
    if (!es().codec.contains("hevc")) return l;
    auto any = [&](ChromaFmt c) {
        return std::any_of(g_GPUInfo.begin(), g_GPUInfo.end(), [&](const GPUInfo& g) { return encodeChromaOk(g, c, out10()); });
    };
    if (any(CHROMA_422)) l << opt("4:2:2", 422);
    if (any(CHROMA_444)) l << opt("4:4:4（間引きなし）", 444);
    return l;
}

QString EncodeController::chromaNote() const
{
    const ChromaFmt want = es().chroma, use = chroma();
    if (want != use)
        return es().codec.contains("hevc") ? QString("%1 に対応する GPU が無いため、4:2:0 で書き出します").arg(chromaName(want))
                                           : QString("%1 は HEVC のときだけ使えます（4:2:0 で書き出します）").arg(chromaName(want));
    if (use == CHROMA_420) return {};
    if (use == CHROMA_422) return es().encode_tile > 1 ? "タイル分割の 4:2:2 の再生には、RTX 50 世代以降の GPU が必要です" : "4:2:2 を GPU で再生するには、RTX 50 世代以降が必要です";
    return {};
}

// 8bit 化のディザ（10bit 経路の素材を NV12 で書き出すとき。縞を抑える / 値そのまま）
QVariantList EncodeController::ditherOptions() const
{
    return { opt("あり（なめらか）", "1"), opt("なし（値そのまま）", "0") };
}

// HDR 素材の書き出しの色
QVariantList EncodeController::colorModeOptions() const
{
    if (!src_log_.isEmpty())
        return { opt("HDR（PQ）", "source"), opt("SDR（BT.709）", "sdr"), opt(src_log_ + " のまま", "log") };
    return { opt(src_hdr_trc_ == HDR_TRC_HLG ? "元の動画に合わせる（HDR・HLG）" : "元の動画に合わせる（HDR・PQ）", "source"),
             opt("SDR にする（BT.709）", "sdr") };
}

// 別 GPU へ送るタイルの圧縮（デコード設定と同じ選択肢）
QVariantList EncodeController::xferCodecOptions() const
{
    return DecodeSettings::xferCodecOptionList();
}

QVariantList EncodeController::xferDeltaOptions() const
{
    return { opt("あり", "1"), opt("なし", "0") };
}

// 表示用以外の GPU にタイルを割り当てているか（転送があるか）
bool EncodeController::xferUsed() const
{
    for (const auto& [id, tiles] : gpu_tiles_)
        if (id != g_openglDeviceID && tiles > 0) return true;
    return false;
}

QString EncodeController::xferNote() const
{
    if (!xferUsed()) return "全タイルを表示用 GPU で書き出すので使いません";
    return es().xfer_codec == "none" ? "遅くなることがあります（ANS か Bitcomp を推奨）" : QString();
}

// 元の動画のタイルを別の GPU でデコードしていて、その転送が圧縮なし: 書き出しの速さがそこで決まることがある
//   （16K 10bit の実測 36 → 83fps。docs/PLAN_CHROMA.md 4）
QString EncodeController::sourceXferNote() const
{
    const bool remote = std::any_of(VideoInfo.tile_gpu.begin(), VideoInfo.tile_gpu.end(), [](int g) { return g != g_openglDeviceID; });
    if (!remote || g_AppSettings.decode_xfer_codec != "none") return {};
    return "元の動画の読み込みで、GPU 間の転送が圧縮なしです。デコード設定の「転送の圧縮」を使うと速くなることがあります";
}

QVariantList EncodeController::splitOptions() const
{
    return { opt("Disable", "0"), opt("Enable", "1") };
}

QVariantList EncodeController::tileOptions() const
{
    QVariantList l;
    const struct { const char* t; int v; } items[] = {
        {"1 Tile (通常)", 1}, {"2 Tiles (2 × 1)", 2}, {"4 Tiles (2 × 2)", 4}, {"8 Tiles (4 × 2)", 8}, {"16 Tiles (4 × 4)", 16} };
    for (const auto& i : items)
        if (tileAllowed(i.v)) l << opt(QString::fromUtf8(i.t), i.v);
    return l;
}

QVariantList EncodeController::presetOptions() const
{
    QVariantList l;
    for (int i = 1; i <= 7; i++) {
        QString t = QString("p%1").arg(i);
        if (i == 1) t += " (最速・低品質)";
        if (i == 7) t += " (最高品質・低速)";
        l << opt(t, QString("p%1").arg(i));
    }
    return l;
}

QVariantList EncodeController::tuneOptions() const
{
    QVariantList l;
    const struct { const char* t; const char* v; } items[] = {
        {"default (汎用)", "default"}, {"hq (高品質)", "hq"}, {"ll (低遅延)", "ll"},
        {"ull (超低遅延)", "ull"}, {"lossless (可逆圧縮)", "lossless"} };
    for (const auto& i : items)
        if (tuneAllowed(i.v)) l << opt(QString::fromUtf8(i.t), QString(i.v));
    return l;
}

QVariantList EncodeController::gopOptions() const
{
    QVariantList l;
    for (int g : {1, 15, 30, 60, 120, 250, 300}) l << opt(QString::number(g), g);
    return l;
}

QVariantList EncodeController::bframeOptions() const
{
    QVariantList l;
    for (int b = 0; b <= 7; b++)
        if (bframeAllowed(b)) l << opt(QString::number(b), b);
    return l;
}

QVariantList EncodeController::rcOptions() const
{
    return { opt("CBR", "cbr"), opt("VBR", "vbr"), opt("CQP", "cqp"), opt("CQ (品質指定VBR)", "cq") };
}

QVariantList EncodeController::passOptions() const
{
    return { opt("1 pass", "1pass"), opt("2 pass quarter", "2pass-quarter-res"), opt("2 pass full", "2pass-full-res") };
}

QVariantList EncodeController::basisOptions() const
{
    return { opt("1 ストリームあたり", "stream"), opt("合計（ファイル全体）", "total") };
}

// コンテナに入る音声コーデックだけ
//   MP4: PCM 不可（ipcm になり再生環境を選ぶ）／ MOV: FLAC 不可
QVariantList EncodeController::audioCodecOptions() const
{
    const QString c = es().container;
    QVariantList l;
    l << opt("AAC (非可逆)", "aac");
    if (c != "mov") l << opt("FLAC (可逆圧縮)", "flac");
    if (c != "mp4") {
        l << opt("PCM 16bit (非圧縮)", "pcm_s16le");
        l << opt("PCM 24bit (非圧縮)", "pcm_s24le");
        l << opt("PCM 32bit float (非圧縮)", "pcm_f32le");
    }
    return l;
}

// ==============================================================
// 値の変更
// ==============================================================
void EncodeController::setValue(const QString& key, const QVariant& value)
{
    if (encoding_) return;
    EncodeSettings& s = es();

    if (key == "container") {
        s.container = value.toString();
        applyContainerToPath();
    } else if (key == "codec") {
        s.codec = value.toString();
        codecBeforeHdr_.clear();   // 自分で選んだ
    } else if (key == "framerate") {
        s.save_fps = value.toDouble();
    } else if (key == "split") {
        s.split_encode_mode = value.toString();
    } else if (key == "tile") {
        // 合計基準のときは合計値を据え置く（= 1 本あたりが変わる）
        s.encode_tile = value.toInt();
    } else if (key == "preset") {
        s.preset = value.toString();
    } else if (key == "tune") {
        s.tune = value.toString();
    } else if (key == "gop") {
        s.gop_size = value.toInt();
    } else if (key == "bframes") {
        s.b_frames = value.toInt();
    } else if (key == "rc") {
        s.rc_mode = value.toString();
    } else if (key == "pass") {
        s.pass_mode = value.toString();
    } else if (key == "basis") {
        // 単位を変えても実際のビットレートは変えない。表示値だけ換算する
        const QString next = (value.toString() == "total") ? "total" : "stream";
        if (next != s.bitrate_basis) {
            const int tiles = std::max(1, s.encode_tile);
            if (next == "total") { target_ *= tiles; max_ *= tiles; }
            else { target_ = std::max(1, target_ / tiles); max_ = std::max(1, max_ / tiles); }
            s.bitrate_basis = next;
        }
    } else if (key == "audioCodec") {
        s.audio_codec = value.toString();
    } else if (key == "depth") {
        s.output_depth = (value.toInt() >= 10) ? 10 : 8;
    } else if (key == "chroma") {
        s.chroma = chromaFromCode(value.toInt());
    } else if (key == "colorMode") {
        const QString m = value.toString();
        s.color_mode = m == "sdr" || m == "log" ? m : QStringLiteral("source");
    } else if (key == "dither") {
        s.dither = (value.toString() != "0");
    } else if (key == "xferCodec") {
        s.xfer_codec = value.toString();
    } else if (key == "xferDelta") {
        s.xfer_delta = (value.toString() != "0");
    } else {
        qWarning() << "[EncodeController] unknown key" << key;
        return;
    }
    normalize();
    emit changed();
}

void EncodeController::setSeparateFiles(bool on)
{
    if (encoding_ || es().separate_files == on) return;
    es().separate_files = on;
    emit changed();
}

void EncodeController::setAudioEnabled(bool on)
{
    if (encoding_ || es().audio_enable == on) return;
    es().audio_enable = on;
    emit changed();
}

void EncodeController::setTargetRate(int v)
{
    if (encoding_) return;
    target_ = std::clamp(v, rateMin(), targetHi());
    emit changed();
}

void EncodeController::setMaxRate(int v)
{
    if (encoding_) return;
    max_ = std::clamp(v, rateMin(), rateHi());
    // VBR は 目標 <= 最大
    if (es().rc_mode == "vbr" && target_ > max_) target_ = max_;
    emit changed();
}

void EncodeController::setQuality(int v)
{
    if (encoding_) return;
    es().cq = std::clamp(v, 1, 51);
    emit changed();
}

void EncodeController::setAudioBitrate(int kbps)
{
    if (encoding_) return;
    // 刻みは 16 kbps
    kbps = std::clamp((kbps + 8) / 16 * 16, 64, 512);
    es().audio_bitrate = kbps * 1000;
    emit changed();
}

void EncodeController::setAudioGain(int db)
{
    if (encoding_) return;
    es().audio_gain_db = std::clamp(db, -30, 30);
    emit changed();
}

// 1 本あたりが常に 1〜1000 Mbps に収まるよう範囲を決め直す
void EncodeController::applyRateRange()
{
    max_    = std::clamp(max_, rateMin(), rateHi());
    target_ = std::clamp(target_, rateMin(), targetHi());
}

// ==============================================================
// ビットレート / 品質の表示
// ==============================================================
bool EncodeController::showTarget() const  { const QString r = es().rc_mode; return r == "cbr" || r == "vbr"; }
bool EncodeController::showMax() const     { const QString r = es().rc_mode; return r == "vbr" || r == "cq"; }
bool EncodeController::showQuality() const { const QString r = es().rc_mode; return r == "cq"  || r == "cqp"; }

QString EncodeController::qualityLabel() const { return es().rc_mode == "cqp" ? "量子化 (QP)" : "目標品質 (CQ)"; }
QString EncodeController::qualityFlag() const  { return es().rc_mode == "cqp" ? "-qp" : "-cq"; }

QString EncodeController::rateUnit() const
{
    const int tiles = std::max(1, es().encode_tile);
    return (es().bitrate_basis == "total" || tiles == 1) ? "Mbps" : "Mbps/本";
}

// 換算は常に 1 本あたり（NVENC が受け取るのがその値）
static QString rateLine(const QString& name, int shown, int unitDiv, int tiles)
{
    const int ps = std::max(1, shown / unitDiv);
    return (tiles <= 1) ? QString("%1 %2 Mbps").arg(name).arg(ps)
                        : QString("%1 %2 Mbps/本 × %3 タイル = 合計 %4 Mbps")
                              .arg(name).arg(ps).arg(tiles).arg((qint64)ps * tiles);
}

QString EncodeController::rateInfoTarget() const
{
    return showTarget() ? rateLine("目標", target_, unit(), std::max(1, es().encode_tile)) : QString();
}

QString EncodeController::rateInfoMax() const
{
    return showMax() ? rateLine("最大", max_, unit(), std::max(1, es().encode_tile)) : QString();
}

// エンコーダのリングの段数（式は __global__.h。save_encode と共有して、表示・見積もりと実体をずらさない）
int EncodeController::encodeRing(bool compact) const
{
    const EncodeSettings& s = es();
    return encode_ring_size(std::clamp(std::min(s.b_frames, nvenc_max_bframes(s.codec)), 0, 7), compact);
}

// 今の設定で始めるのに要る VRAM（GPU ごと。表示用 GPU を先に）。足りないときの警告の「必要」と同じ数字にするため、
//   短い待ち行列（compact_ring）で始めたときの量を出す。空きがあれば待ち行列を長くするので、使う量はこれより多くなる
QString EncodeController::vramInfo() const
{
    QStringList list;
    for (const auto& [dev, bytes] : vramNeed(vramCost(true), buildTileGpuMap())) {
        const QString one = QString("GPU%1 %2 GB").arg(dev).arg(needGB(bytes));
        if (dev == g_openglDeviceID) list.prepend(one);
        else                         list.append(one);
    }
    return "必要 VRAM  " + list.join(" · ");
}

// 始める前の VRAM の見積もり（GPU ごと）。save_encode が確保するもののうち大きいものを数える:
//   タイルのフレームのプール（ring 面）
//   NVENC の中で使う分（参照フレーム・出力のバッファなど）: エンコーダ 1 本あたり 10 面
//   エンコーダを置く GPU ごとの決まった分（コンテキスト・作業領域など）: 1.6 GB
//   別 GPU へ送るタイル: 圧縮あり → 表示用 GPU に XferCodec の組 2 つ（詰めた並び・圧縮先・作業領域 ≒ 5 面）、
//                                     受け取る GPU に取り込み・展開の作業領域（≒ 2 面）
//                        圧縮なし → 表示用 GPU に変換の書き込み先の中継（ring 面）
//   NVENC・決まった分・表示用 GPU の 5 面は実測（2026-12-09、32K・16 タイル、1 タイル 7680x4320 NV12 ≒ 50 MB、
//   av1_nvenc p1、Bitcomp）から: 準備の後の増えが 別 GPU 3 本 5.71 GB・5 本 8.44 GB（→ 1 本 1.37 GB・決まった分 1.6 GB）、
//   表示用 GPU は 5 本 + 送る 11 本で 9.22 GB・1 本 + 送る 15 本で 6.21 GB。この式だと 4 つとも
//   +0.1〜+1.6 GB（多めに見る側）に入る。コーデック・プリセットで NVENC の分は変わるので、ずれたら測り直す
//   残しは 0.5 GB（全体の 1 割にすると、余裕のある GPU まで断っていた）。
//   見積もりと実際は [encode] VRAM: と [mem] エンコードの準備の後: で比べられる
EncodeController::VramCost EncodeController::vramCost(bool compact) const
{
    constexpr int nvencFrames = 10, sendFrames = 5, recvFrames = 2;   // 実測（上の説明）
    const double frame = double(tileW()) * double(tileH()) * chromaElemsPerPixel(chroma()) * (out10() ? 2 : 1);   // 1 面
    const int    ring  = encodeRing(compact);
    const bool   comp  = es().xfer_codec != "none";
    return { (ring + nvencFrames) * frame, (comp ? sendFrames : ring) * frame, (comp ? recvFrames : 0) * frame, 1.6e9 };
}

// CUDA のデバイス → 要る量（バイト）
std::map<int, double> EncodeController::vramNeed(const VramCost& c, const std::vector<int>& tileGpuMap)
{
    std::map<int, int> tiles;   // CUDA のデバイス → エンコードするタイル数
    for (int dev : tileGpuMap) tiles[dev]++;
    std::map<int, double> need;
    for (const auto& [dev, n] : tiles) {
        need[dev] += n * c.encode + c.fixed;
        if (dev == g_openglDeviceID) continue;
        need[dev] += n * c.recv;
        need[g_openglDeviceID] += n * c.send;
    }
    return need;
}

QString EncodeController::vramShortage(const std::vector<int>& tileGpuMap, bool compact) const
{
    const VramCost c = vramCost(compact);
    const std::map<int, double> need = vramNeed(c, tileGpuMap);

    // 使える量（空き − 残す分）。測れない GPU は入れない（足りるとみなす）
    std::map<int, double> usable;
    for (const auto& g : g_GPUInfo) {
        unsigned long long freeB = 0, totalB = 0;
        if (gpuMemoryInfo(g.deviceID, freeB, totalB)) usable[g.deviceID] = double(freeB) - kVramKeepOnce;
    }

    QStringList shortList, logList;
    std::vector<int> shortDevs;
    for (const auto& [dev, bytes] : need) {
        const auto u = usable.find(dev);
        if (u == usable.end()) {
            logList << QString("GPU%1 見積もり %2 GB（空きは不明）").arg(dev).arg(bytes / 1e9, 0, 'f', 2);
            continue;
        }
        logList << QString("GPU%1 見積もり %2 GB / 使える %3 GB").arg(dev).arg(bytes / 1e9, 0, 'f', 2).arg(u->second / 1e9, 0, 'f', 2);
        if (bytes <= u->second) continue;
        shortDevs.push_back(dev);
        shortList << QString("GPU%1: 必要 %2 GB / 使える %3 GB").arg(dev).arg(needGB(bytes), freeGB(u->second));
    }
    qInfo().noquote() << "[encode] VRAM" << (compact ? "（待ち行列を短く）:" : ":") << logList.join("・");
    if (shortList.isEmpty()) return {};
    return QString("VRAM が足りません（%1）。%2ください")
        .arg(shortList.join("・"), weightsCanFit(c, int(tileGpuMap.size()), usable) ? QString("その GPU の重みを下げて") : vramAdvice(shortDevs));
}

// エンコードの重みを変えれば、全部の GPU に収まる割り振りがあるか
bool EncodeController::weightsCanFit(const VramCost& c, int total, const std::map<int, double>& usable) const
{
    const auto usableOf = [&](int dev) { const auto u = usable.find(dev); return u == usable.end() ? 1e15 : u->second; };
    bool   displayEncodes = false;
    int    others = 0;      // 表示用のほかに使える GPU の数
    double room   = 0.0;    // そこに入るタイルの数
    for (const auto& g : g_GPUInfo) {
        if (!gpuBlock(g).isEmpty()) continue;
        if (g.deviceID == g_openglDeviceID) { displayEncodes = true; continue; }
        others++;
        room += std::floor(std::max(0.0, usableOf(g.deviceID) - c.fixed) / (c.encode + c.recv));
    }
    int least = 0;          // 表示用 GPU の一番少ないタイル数（重み 1・ほかは 10。updateTileAllocation と同じ丸め）
    if (displayEncodes) {
        const int sum = 1 + 10 * others, own = total / sum;
        least = own + (own + others * (10 * total / sum) < total ? 1 : 0);
    }
    for (int n = least; n <= (displayEncodes ? total : 0); n++)
        if (total - n <= room && n * c.encode + (total - n) * c.send + (n ? c.fixed : 0.0) <= usableOf(g_openglDeviceID)) return true;
    return false;
}

// エンコードの重みを変えても足りないときの案内（「…て」まで）
QString EncodeController::vramAdvice(const std::vector<int>& shortDevs) const
{
    QString decode;   // 元の動画のデコードを減らせるとき。表示用 GPU を先に
    for (int dev : shortDevs) {
        if (!canMoveDecodeTiles(VideoInfo, dev)) continue;
        if (decode.isEmpty() || dev == g_openglDeviceID)
            decode = QString("デコード設定で%1 GPU の重みを下げて").arg(dev == g_openglDeviceID ? "表示用" : "その");
    }
    if (chroma() == CHROMA_420) return decode.isEmpty() ? QString("ほかのアプリを閉じて") : decode;
    return decode.isEmpty() ? QString("色差を変えて") : "色差を変えるか、" + decode;
}

QString EncodeController::summary() const
{
    const EncodeSettings& s = es();
    return QString("%1×%2 · %3fps  →  %4 · %5bit %10%9 · %6 タイル · %7×%8/本")
        .arg(canvasW()).arg(canvasH()).arg(VideoInfo.fps)
        .arg(s.codec).arg(out10() ? 10 : 8).arg(s.encode_tile).arg(tileW()).arg(tileH())
        .arg(keepLog() ? " " + src_log_ : keepHdr() ? (src_hdr_trc_ == HDR_TRC_HLG ? " HDR（HLG）" : " HDR（PQ）") : "")
        .arg(chromaName(chroma()));
}

// ==============================================================
// 音声
// ==============================================================
bool EncodeController::audioAvailable() const { return VideoInfo.audio; }

bool EncodeController::audioLossless() const
{
    const QString a = es().audio_codec;
    return a.startsWith("pcm_") || a == "flac";
}

// ==============================================================
// ファイル
// ==============================================================
void EncodeController::browsePath()
{
    if (encoding_) return;
    const QString ext = es().container;
    const QString filter = QString("%1 Files (*.%2);;All Files (*.*)").arg(ext.toUpper(), ext);
    const QFileInfo fi(es().encode_path);
    const QString fileName = QFileDialog::getSaveFileName(nullptr, tr("名前を付けて保存"),
                                                          fi.absoluteFilePath(), filter);
    if (fileName.isEmpty()) return;
    es().encode_path = fileName;
    // 別の拡張子で保存されたらコンテナをそちらへ合わせる（パスが正）
    syncContainerFromPath();
    normalize();
    emit changed();
}

void EncodeController::applyContainerToPath()
{
    const QFileInfo fi(es().encode_path);
    es().encode_path = fi.absolutePath() + "/" + fi.completeBaseName() + "." + es().container;
}

// 知らない拡張子のときはコンテナを正として付け直す
void EncodeController::syncContainerFromPath()
{
    const QString ext = QFileInfo(es().encode_path).suffix().toLower();
    if (ext == "mp4" || ext == "mkv" || ext == "mov") es().container = ext;
    else applyContainerToPath();
}

// ファイルの重複チェック
QString EncodeController::fileCheck(const QString& filePath)
{
    const QFileInfo fileInfo(filePath);
    const QString dir = fileInfo.absolutePath();
    const QString baseName = fileInfo.completeBaseName();
    const QString ext = fileInfo.suffix();

    QString baseNameOnly = baseName;
    int counter = 1;
    const QRegularExpression re(R"(^(.*)\((\d+)\)$)");
    const QRegularExpressionMatch match = re.match(baseName);
    if (match.hasMatch()) {
        baseNameOnly = match.captured(1);
        counter = match.captured(2).toInt();
    }

    QString newPath = filePath;
    const QDir qDir(dir);
    while (QFile::exists(newPath))
        newPath = qDir.filePath(QString("%1(%2).%3").arg(baseNameOnly).arg(counter++).arg(ext));
    return newPath;
}

void EncodeController::setSourceVr(const VrSource& vr, const QSize& size)
{
    EncodeSettings& s = es();
    s.vr = vr;
    const QFileInfo fi(s.encode_path);
    QString base = fi.completeBaseName();
    if (!s.name_mark.isEmpty() && base.endsWith(s.name_mark)) base.chop(s.name_mark.size());
    s.name_mark.clear();
    const QString mark = vrNameMark(base, vr, size);
    QString path = QDir(fi.absolutePath()).filePath(base + mark + "." + (fi.suffix().isEmpty() ? s.container : fi.suffix()));
    if (!mark.isEmpty()) {   // 自動で付けた名前で、前からあるファイルを上書きしない
        path = fileCheck(path);
        s.name_mark = QFileInfo(path).completeBaseName().mid(base.size());
    }
    if (path != fi.absoluteFilePath()) s.encode_path = path;
}

// ==============================================================
// マルチ GPU
// ==============================================================
QString EncodeController::gpuBlock(const GPUInfo& g) const
{
    if (!encodeChromaOk(g, chroma(), out10())) return QString("%1 非対応").arg(chromaName(chroma()));   // 表示用の GPU も外す
    if (g.openglEnable) return {};   // そのほかの理由では、表示用は必ず使う（使えない設定は選べない）
    if (es().codec == "av1_nvenc" && primaryAv1() && !av1Capable(g)) return "AV1 非対応";
    return {};
}

void EncodeController::applyGpuRestriction()
{
    for (auto& g : g_GPUInfo) {
        if (!gpuBlock(g).isEmpty()) {
            if (g.backup_tile_weight < 0) g.backup_tile_weight = g.tile_weight;   // 重みは退避しておく
            g.encode_forced_disabled = true;
            g.tile_weight = 0;
        } else if (g.backup_tile_weight >= 0) {
            g.tile_weight = g.backup_tile_weight;
            g.backup_tile_weight = -1;
            g.encode_forced_disabled = false;
        }
    }
}

// 割り振りに使う重み（g_GPUInfo の並び）。今の設定で使えない GPU は 0。
//   使える GPU の重みが全部 0（表示用の GPU が選んだ色差に対応しないとき）なら、使える先頭の GPU に任せる（設定の重みは変えない）
std::vector<int> EncodeController::encodeWeights() const
{
    std::vector<int> w(g_GPUInfo.size(), 0);
    int usable = -1, sum = 0;
    for (size_t i = 0; i < w.size(); i++) {
        const GPUInfo& g = g_GPUInfo[i];
        if (!gpuBlock(g).isEmpty()) continue;
        if (usable < 0 || g.openglEnable) usable = int(i);
        w[i] = std::max(0, g.backup_tile_weight >= 0 ? g.backup_tile_weight : g.tile_weight);   // 退避したまま（applyGpuRestriction の前）のことがある
        sum += w[i];
    }
    if (sum == 0 && usable >= 0) w[usable] = 1;
    return w;
}

void EncodeController::updateTileAllocation()
{
    // 並びは表示用 GPU（ini の openglEnable）を先頭に
    std::vector<int> order;
    for (int i = 0; i < (int)g_GPUInfo.size(); i++) if (g_GPUInfo[i].openglEnable)  order.push_back(i);
    for (int i = 0; i < (int)g_GPUInfo.size(); i++) if (!g_GPUInfo[i].openglEnable) order.push_back(i);

    const int totalTiles = std::max(1, es().encode_tile);
    const std::vector<int> weights = encodeWeights();
    const int totalWeight = std::max(1, std::accumulate(weights.begin(), weights.end(), 0));

    gpu_tiles_.clear();
    int used = 0;
    for (int i : order) {
        const int t = weights[i] * totalTiles / totalWeight;
        used += t;
        gpu_tiles_.push_back({ g_GPUInfo[i].deviceID, t });
    }
    // 余りは weight>0 の行へ上から 1 枚ずつ
    int remain = totalTiles - used;
    for (size_t r = 0; r < gpu_tiles_.size() && remain > 0; r++) {
        if (weights[order[r]] <= 0) continue;
        gpu_tiles_[r].second++;
        remain--;
    }
}

// 表示用の GPU 名（CUDA 必須アプリなので先頭の "NVIDIA " は省く）
static QString displayGpuName(QString name)
{
    name = name.trimmed();
    if (name.startsWith(QLatin1String("NVIDIA "), Qt::CaseInsensitive))
        name.remove(0, 7);
    return name;
}

const GPUInfo* EncodeController::findGpu(int deviceId)
{
    for (const auto& g : g_GPUInfo) if (g.deviceID == deviceId) return &g;
    return nullptr;
}

QVariantList EncodeController::gpuStats() const
{
    QVariantList list;
    for (const auto& [id, tiles] : gpu_tiles_) {
        (void)tiles;
        const GPUInfo* g = findGpu(id);
        if (!g) continue;   // gpus() と同じ条件で飛ばす → 並びが一致する
        QVariantMap m;
        m["id"]       = id;
        m["encUsage"] = g->Encoder_Usage;
        m["gpuUsage"] = g->GPU_Usage;
        m["g3d"]      = g->Graphics3D_Usage;   // -1 = 取れない環境
        m["cuda"]     = g->Cuda_Usage;         // -1 = 取れない環境
        m["memUsed"]  = g->Memory_Usage;
        m["memMax"]   = g->Max_Memory_Usage;
        list << m;
    }
    return list;
}

QVariantList EncodeController::gpus() const
{
    QVariantList list;
    const int totalTiles = std::max(1, es().encode_tile);
    for (const auto& [id, tiles] : gpu_tiles_) {
        const GPUInfo* g = findGpu(id);
        if (!g) continue;

        QVariantMap m;
        m["id"]       = id;
        m["name"]     = displayGpuName(g->deviceName);
        m["memory"]   = QString("%1 / %2").arg(g->Memory_Usage).arg(g->Max_Memory_Usage);
        m["primary"]  = g->openglEnable;
        m["weight"]   = g->tile_weight;
        m["minWeight"] = g->openglEnable ? 1 : 0;   // Primary は必ず使う
        m["locked"]   = g->encode_forced_disabled;
        m["tiles"]    = tiles;

        QString status;
        bool used = true;
        if (g->encode_forced_disabled)   { status = QString("未使用（%1）").arg(gpuBlock(*g)); used = false; }
        else if (tiles <= 0)             { status = g->tile_weight > 0 ? "0 (0%)" : "未使用"; used = false; }
        else status = QString("%1 (%2%)").arg(tiles).arg(int(double(tiles) / totalTiles * 100.0 + 0.5));
        m["status"] = status;
        m["used"]   = used;
        list << m;
    }
    return list;
}

void EncodeController::setGpuWeight(int deviceId, int weight)
{
    if (encoding_) return;
    for (auto& g : g_GPUInfo) {
        if (g.deviceID != deviceId) continue;
        if (g.encode_forced_disabled) return;
        g.tile_weight = std::clamp(weight, g.openglEnable ? 1 : 0, 10);
        break;
    }
    normalize();   // 使う GPU が GeForce だけになると選べるタイル数が変わる（tileAllowed）。割り当ても作り直す
    emit changed();
}

std::vector<int> EncodeController::buildTileGpuMap() const
{
    std::vector<int> map;
    const int totalTiles = std::max(1, es().encode_tile);
    for (const auto& [id, tiles] : gpu_tiles_)
        for (int t = 0; t < tiles; t++) map.push_back(id);
    while ((int)map.size() < totalTiles) map.push_back(g_openglDeviceID);   // 念のため不足補正
    if ((int)map.size() > totalTiles) map.resize(totalTiles);
    return map;
}

// ==============================================================
// 開始・キャンセル・完了
// ==============================================================
void EncodeController::prepare(int progressMax)
{
    progress_max_ = std::max(1, progressMax);
    progress_ = 0;
    status_.clear();
    finished_ok_ = false;
    encoding_ = false;
    // GPU ごとに書き出せる色差（encode_chroma.h。世代と FFmpeg の対応形式で決まる）
    for (const GPUInfo& g : g_GPUInfo) {
        auto mark = [&](ChromaFmt c) { return QString("%1 %2 / %3").arg(chromaName(c), encodeChromaOk(g, c, false) ? "可" : "不可", encodeChromaOk(g, c, true) ? "可" : "不可"); };
        qInfo().noquote() << QString("[encode] GPU%1 %2（%3.%4）HEVC の色差（8bit / 10bit）: %5、%6")
                                 .arg(g.deviceID).arg(g.deviceName).arg(g.CC_major).arg(g.CC_minor).arg(mark(CHROMA_422), mark(CHROMA_444));
    }
    // 保存フレームレートの初期値は素材の fps
    es().save_fps = VideoInfo.fps;
    statsTimer_.start();
    emit statsChanged();
    normalize();
    emit changed();
    emit stateChanged();
    emit progressChanged();
}

void EncodeController::setProgress(int value, int framesWritten)
{
    if (value == progress_) return;
    progress_ = std::clamp(value, 0, progress_max_);

    // エンコード速度: 0.5 秒ごとに「その区間で書いたフレーム数 / 経過時間」
    if (encoding_) {
        if (!fpsTimer_.isValid()) { fpsTimer_.start(); fpsBase_ = framesWritten; }
        const qint64 ms = fpsTimer_.elapsed();
        if (ms >= 500) {
            encode_fps_ = (framesWritten - fpsBase_) * 1000.0 / ms;
            fpsBase_ = framesWritten;
            fpsTimer_.restart();
        }
    }
    emit progressChanged();
}

void EncodeController::refuseStart(const QString& why)
{
    status_ = why;
    refused_ = true;
    finished_ok_ = false;
    emit stateChanged();
}

void EncodeController::start()
{
    if (encoding_) return;
    EncodeSettings& s = es();

    // 保存は常に 1 ストリームあたり。合計基準ならタイル数で割り戻す
    const int u = unit();
    qint64 tgt = (qint64)target_ / u;
    qint64 mx  = (s.rc_mode == "cbr") ? tgt : ((qint64)max_ / u);
    tgt = std::max<qint64>(1, tgt) * 1000 * 1000;
    mx  = std::max<qint64>(1, mx)  * 1000 * 1000;
    // target と max は別々に通す
    const qint64 cap = codec_max_bitrate(s.codec);
    s.target_bit_rate = (int)std::min(tgt, cap);
    s.max_bit_rate    = (int)std::min(mx,  cap);

    // 保存先フォルダがあるか
    if (!QDir(QFileInfo(s.encode_path).absolutePath()).exists()) {
        refuseStart("保存先のフォルダがありません");
        return;
    }
    // 空き容量の見込み（CBR / VBR は目標ビットレート × 本数 × 長さ。CQ / CQP は中身次第なので見ない）
    //   足りなくなったときは書き込みの失敗で止まる（save_encode::fail）。ここは始める前に分かる分だけ
    if (s.rc_mode == "cbr" || s.rc_mode == "vbr") {
        const double sec  = progress_max_ / std::max(1.0, s.save_fps);
        const double need = double(s.target_bit_rate) * std::max(1, s.encode_tile) * sec / 8.0 * 1.05;
        QStorageInfo si(QFileInfo(s.encode_path).absolutePath());
        si.refresh();
        if (si.isValid() && si.bytesAvailable() >= 0 && need > double(si.bytesAvailable())) {
            refuseStart(QString("保存先の空き容量が足りません（必要 %1 GB / 空き %2 GB）")
                            .arg(needGB(need), freeGB(double(si.bytesAvailable()))));
            return;
        }
    }
    // 入力ファイルへの上書きは避ける
    if (QString::fromStdString(VideoInfo.Path) == s.encode_path)
        s.encode_path = fileCheck(s.encode_path);

    s.tile_gpu_map = buildTileGpuMap();

    // 書き出せる並びが無い（32K を GeForce だけで等。blockReason）・GeForce に割り当てた本数が同時エンコードの上限を超える
    if (const QString why = blockReason(); !why.isEmpty()) {
        refuseStart(why);
        return;
    }
    int limited = 0;
    for (int dev : s.tile_gpu_map) {
        const GPUInfo* g = findGpu(dev);
        if (g && sessionLimitedGpu(*g)) limited++;
    }
    if (limited > kGeForceEncodeSessions) {
        refuseStart(QString("GeForce のタイルが %1 本あります（同時 %2 本まで）。GeForce の重みを下げてください")
                        .arg(limited).arg(kGeForceEncodeSessions));
        return;
    }

    // VRAM が足りなければ始めない（途中の確保の失敗で止まるより先に、どの GPU が足りないかを出す）
    //   足りなければ、NVENC へ先に渡しておく枚数を減らして（compact_ring。B フレームなしのとき）もう一度見る
    s.compact_ring = false;
    QString vram = vramShortage(s.tile_gpu_map, false);
    if (!vram.isEmpty() && encodeRing(true) < encodeRing(false)) {
        vram = vramShortage(s.tile_gpu_map, true);
        s.compact_ring = vram.isEmpty();
    }
    if (!vram.isEmpty()) {
        refuseStart(vram);
        return;
    }

    encoding_ = true;
    canceled_ = false;
    finished_ok_ = false;
    progress_ = 0;
    encode_fps_ = 0.0;
    fpsTimer_.invalidate();
    totalTimer_.start();
    status_ = "エンコード中";
    refused_ = false;
    emit changed();
    emit stateChanged();
    emit progressChanged();
    emit encodeStartRequested();
}

void EncodeController::cancel()
{
    if (!encoding_) return;
    canceled_ = true;
    emit encodeStopRequested();
    encoding_ = false;
    status_ = "キャンセルしました";
    emit changed();
    emit stateChanged();
}

void EncodeController::noteUncompressed()
{
    status_ = "エンコード中 · 転送の圧縮を使えないため遅くなります（VRAM 不足の可能性）";
    emit stateChanged();
}

void EncodeController::encodeEnded(const QString& elapsed, int framesWritten, int position)
{
    // キャンセルしても途中までのファイルは閉じて書き終える
    encoding_ = false;
    finished_ok_ = !canceled_;
    // 進捗は実際に着いた位置にする（以前は完了なら総数で埋めていて、範囲の終わりより前でファイルが終わっても 100% と出た）
    progress_ = std::clamp(position, 0, progress_max_);
    // 平均速度 = 書き出したフレーム数 / 開始からの時間
    const double sec = totalTimer_.isValid() ? totalTimer_.nsecsElapsed() / 1e9 : 0.0;
    const QString avg = sec > 0.0 ? QString(" · 平均 %1 fps").arg(framesWritten / sec, 0, 'f', 2) : QString();
    encode_fps_ = 0.0;
    fpsTimer_.invalidate();
    // ファイルが範囲の終わりより前で終わった（docs/DECODE_CORE.md 3.1）: 書いた分は正しいが、足りないことを出す
    const QString shortNote = (!canceled_ && progress_ < progress_max_)
        ? QString(" · 範囲の途中でファイル終了（%1 / %2 フレーム）").arg(progress_).arg(progress_max_)
        // 範囲の終わりまで書いたが、素材にコマの抜けがある（画面録画など）。抜けた分は前のコマが続く
        : (!canceled_ && framesWritten < progress_max_)
        ? QString(" · 素材に無いコマ %1").arg(progress_max_ - framesWritten)
        : QString();
    status_ = canceled_ ? QString("キャンセル · 途中まで保存（%1%2）").arg(elapsed, avg)
                        : QString("完了 · 処理時間 %1%2%3").arg(elapsed, avg, shortNote);
    canceled_ = false;
    updateTileAllocation();
    emit changed();
    emit stateChanged();
    emit progressChanged();
}

void EncodeController::encodeFailed(const QString& message)
{
    encoding_ = false;
    finished_ok_ = false;
    progress_ = 0;
    status_ = message;   // 「開始できません: …」「中断: …」（VideoEngine が付ける）
    emit changed();
    refused_ = message.startsWith("開始できません");   // changed で消えないよう、その後に
    emit stateChanged();
    emit progressChanged();
}

bool EncodeController::close()
{
    if (encoding_) return false;
    statsTimer_.stop();
    emit closed();
    return true;
}
