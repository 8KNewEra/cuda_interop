// PlayerController のうち、ファイルを開く・閉じる・切り替える所（連番と 1 枚・前後の画像・EXR のレイヤー・後始末・準備）
#include "src/qmlui/player/playercontroller.h"
#include "cuda_kernels/orientation.h"
#include "src/main/ffmpeglog.h"
#include "src/main/renderdebug.h"
#include "src/main/fps_thread.h"
#include "src/videoprocess/decode_thread.h"
#include "src/videoprocess/common/stream_info.h"
#include "src/videoprocess/cpu/cpudecode.h"
#include "src/videoprocess/cpu/pixfmt_layout.h"
#include "src/videoprocess/nvgpu/nvgpudecode.h"
#include "src/videoprocess/nvgpu/nvdec_probe.h"
#include "src/videoprocess/nvgpu/decode_gpu_map.h"
#include "src/videoprocess/seq/image_files.h"
#include "src/videoprocess/seq/seqdecode.h"
#include "src/qmlui/engine/videoengine.h"
#include "src/qmlui/diag/guiactivity.h"
#include "src/qmlui/diag/gpumemlog.h"

#include <QDebug>
#include <QDir>
#include <QFileDialog>
#include <QFileInfo>
#include <algorithm>
#include <utility>

extern "C" {
#include <libavformat/avformat.h>
#include <libavcodec/avcodec.h>
#include <libavutil/pixdesc.h>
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

// 動画とみなす拡張子（ファイル選択の絞り込み、前後の動画と HMD の一覧）
const QStringList& PlayerController::videoPatterns()
{
    static const QStringList list = QStringLiteral("*.mp4 *.m4v *.mov *.mkv *.webm *.avi *.mxf *.ts *.m2ts *.mts *.mpg *.mpeg *.wmv *.flv *.nut *.y4m *.ivf").split(' ');
    return list;
}

// フォルダの中の動画のファイル名を名前順で。current（今のファイル）は拡張子によらず入れる
static QStringList videosIn(const QString& dir, const QString& current)
{
    QStringList list = QDir(dir).entryList(PlayerController::videoPatterns(), QDir::Files, QDir::Unsorted);
    if (!list.contains(current, Qt::CaseInsensitive)) list << current;
    ImageSequence::sortByName(list);
    return list;
}

void PlayerController::openFileDialog()
{
    QString startDir = QFileInfo(g_AppSettings.decode_path).absolutePath();
    if (startDir.isEmpty() || !QDir(startDir).exists())
        startDir = QDir::homePath();

    auto* dlg = new QFileDialog(nullptr);
    dlg->setAttribute(Qt::WA_DeleteOnClose);
    dlg->setWindowTitle(tr("ファイルを開く"));
    dlg->setDirectory(startDir);
    dlg->setFileMode(QFileDialog::ExistingFile);
    // 画像は番号が付いていて同じ並びが 2 枚以上あれば連番（1 枚選べばよい）、そうでなければ 1 枚の画像として開く
    const QString videos = videoPatterns().join(' ');
    const QString images = QStringLiteral("*.png *.jpg *.jpeg *.tif *.tiff *.exr *.dpx *.cin *.bmp *.tga *.webp *.hdr *.jp2 *.j2k *.jxl");
    dlg->setNameFilters({ tr("動画・画像ファイル (%1 %2)").arg(videos, images),
                          tr("動画ファイル (%1)").arg(videos),
                          tr("画像・連番 (%1)").arg(images),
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
    siblingDir_.clear();   // 前後の画像・動画の一覧はここで取り直す（移動の間は使い回す）
    layerWanted_.reset();
    turnWanted_.reset();
    openPath(url.isLocalFile() ? url.toLocalFile() : url.toString(), OpenAs::Auto);
}

bool PlayerController::openPath(const QString& filePath, OpenAs as)
{
    const bool sameFile = std::exchange(keepSourceKind_, false);
    const ImageSequence group = ImageSequence::detect(filePath);
    const bool asSequence = group.valid() && as != OpenAs::Still
        && (as == OpenAs::Sequence || (!group.sparse() && !ImageSequence::isScreenshotName(filePath) && !stillSeqs_.contains(group.key())));
    // 開けないファイルなら、今のファイルは閉じずに理由を出す
    probe_ = probeSource(filePath, asSequence ? group : ImageSequence(), layerWanted_);
    probePath_ = filePath;
    if (probe_.route == DecodeRoute::None) {
        probePath_.clear();
        reopen_frame_ = -1;
        turnWanted_.reset();
        emit alertRequested(QStringLiteral("warning"), tr("ファイルを開けません"), probe_.why);
        return false;
    }
    qDebug() << "Open file:" << filePath;
    if (!sameFile && !(g_AppSettings.log_keep && g_AppSettings.source_kind == SOURCE_LOG)) {   // 素材の種類・色の範囲・露出は開いたファイルだけのもの（「次のファイルにも使う」を除く）
        g_AppSettings.source_kind = SOURCE_AUTO;
        g_AppSettings.source_prim = SOURCE_PRIM_AUTO;
        g_AppSettings.log_stops10 = 0;
        emit hdrChanged();
    }
    if (!sameFile) vrPick_ = VrChoice();
    openNs_ = mono_now_ns();
    g_AppSettings.decode_path = filePath;
    group_ = group.valid() ? group : ImageSequence();
    noticeSequence_ = asSequence && as == OpenAs::Auto;
    openingStill_ = probe_.seq.still();
    startPaused_ = false;
    siblingIndex_ = -1;
    if (const QFileInfo fi(filePath); openingStill_ || (!probe_.seq.valid() && fi.isFile())) {
        const QString dir = fi.absolutePath();
        if (siblingDir_ != dir) { siblingDir_ = dir; siblings_ = openingStill_ ? ImageSequence::imagesIn(dir) : videosIn(dir, fi.fileName()); }
        for (int i = 0; i < int(siblings_.size()); i++)
            if (siblings_[i].compare(fi.fileName(), Qt::CaseInsensitive) == 0) { siblingIndex_ = i; break; }
    }
    opening_ = true;   // 閉じている間も「開いている途中」の見た目にする（1 枚の画像の移動で操作パネルが切り替わらないように）
    closeCurrent();
    start_decode_thread(filePath);
    return true;
}

bool PlayerController::requestOpen(const QString& filePath)
{
    if (!ready_ || encoding() || !gpuFaultText_.isEmpty() || !QFileInfo(filePath).isFile()) return false;
    requestedPath_ = filePath;
    // 送った側は返事を待っているので、開くのは返事の後
    QMetaObject::invokeMethod(this, &PlayerController::tryRequestedOpen, Qt::QueuedConnection);
    return true;
}

void PlayerController::tryRequestedOpen()
{
    if (requestedPath_.isEmpty()) return;
    if (encoding()) { requestedPath_.clear(); return; }   // 待っている間に書き出しを始めた: 今のファイルを優先する
    if (opening_ || (run_decode_thread && !controls_enabled_)) return;   // 終わると stateChanged でまた来る
    openFile(QUrl::fromLocalFile(std::exchange(requestedPath_, QString())));
}

// EXR のレイヤーの一覧。全部に共通する前の部分（Blender の "ViewLayer."）は省く。代表のものを先頭に
QVariantList PlayerController::imageLayers() const
{
    if (!run_decode_thread && !opening_) return {};
    QString common;
    bool first = true;
    int usable = 0;
    for (const ImageLayer& l : layers_) {
        if (!l.usable) continue;
        usable++;
        const QString head = l.name.left(l.name.indexOf('.') + 1);   // '.' が無ければ空
        if (first) common = head;
        else if (head != common) common.clear();
        first = false;
    }
    if (usable < 2) return {};
    QVariantList out;
    for (int i = 0; i < int(layers_.size()); i++) {
        const ImageLayer& l = layers_[size_t(i)];
        if (!l.usable) continue;
        const QString name = l.name.isEmpty() ? tr("既定") : l.name.mid(common.size());
        const QVariantMap m{ { "text", name == l.channels ? name : QString("%1（%2）").arg(name, l.channels) }, { "value", i } };
        if (l.isDefault) out.prepend(m);
        else out.append(m);
    }
    return out;
}

// 今のコマのまま、別のレイヤーで開き直す
void PlayerController::setImageLayer(int index)
{
    if (!run_decode_thread || !controls_enabled_ || encoding() || refuseOnGpuFault()) return;
    if (index < 0 || index >= int(layers_.size()) || !layers_[size_t(index)].usable || index == layerIndex_) return;
    layerWanted_ = layers_[size_t(index)].name;
    reopenForDecodeSettings();
}

void PlayerController::openAsStill(bool selected)
{
    if (!sequenceOpen() || !controls_enabled_ || encoding() || refuseOnGpuFault()) return;
    const QString chosen = g_AppSettings.decode_path;
    const QString path = selected && openSeq_.frameOf(chosen) >= 0 ? chosen : openSeq_.pathForFrame(frameNo());
    stillSeqs_.insert(openSeq_.key());
    turnWanted_ = engine_->turn();
    siblingDir_.clear();
    openPath(path, OpenAs::Still);
}

void PlayerController::openAsSequence()
{
    if (!run_decode_thread || !openSeq_.still() || !group_.valid() || !controls_enabled_ || encoding() || refuseOnGpuFault()) return;
    const QString path = openSeq_.firstPath();
    stillSeqs_.remove(group_.key());
    turnWanted_ = engine_->turn();
    reopen_frame_ = group_.frameOf(path);   // 今の画像から（先頭なら 0 = ふつうに開く）
    openPath(path, OpenAs::Sequence);
}

void PlayerController::openNeighbor(int step)
{
    if (siblingIndex_ < 0 || encoding() || step == 0) return;
    if (opening_) {   // 開いている途中: 行き先の番号だけ進めて、開き終わってから 1 回で動く（連打しても開くのは重ならない）
        const int to = std::clamp(siblingIndex_ + neighborQueue_ + step, 0, std::max(0, int(siblings_.size()) - 1));
        if (to - siblingIndex_ != neighborQueue_) { neighborQueue_ = to - siblingIndex_; emit stateChanged(); }
        return;
    }
    if (!run_decode_thread || !controls_enabled_ || refuseOnGpuFault()) return;
    const int to = std::clamp(siblingIndex_ + step, 0, int(siblings_.size()) - 1);
    if (to == siblingIndex_) return;
    const bool still = openSeq_.still(), paused = !still && !play_intent_;
    if (openPath(siblingDir_ + '/' + siblings_[to], still ? OpenAs::Still : OpenAs::Auto)) { startPaused_ = paused; return; }
    // 開けないもの（壊れている・消された）は一覧から外す（もう一度押すとその先へ進める）
    siblings_.removeAt(to);
    if (to < siblingIndex_) --siblingIndex_;
    emit stateChanged();
}

QString PlayerController::neighborVideo(int step) const
{
    if (stillImage() || siblingIndex_ < 0 || (!run_decode_thread && !opening_)) return QString();
    const int i = siblingIndex_ + neighborQueue_ + step;
    return i >= 0 && i < siblings_.size() ? siblings_[i] : QString();
}

void PlayerController::flushNeighborQueue()
{
    const int step = std::exchange(neighborQueue_, 0);
    if (step != 0) openNeighbor(step);
}

void PlayerController::closeFile()
{
    opening_ = false;
    neighborQueue_ = 0;
    group_ = ImageSequence();
    layers_.clear();
    layerIndex_ = -1;
    turnWanted_.reset();
    closeCurrent();
}

void PlayerController::closeCurrent()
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
    emit jumpChanged();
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
//   NVDEC   : H.264（4096 以下・8bit）/ HEVC・AV1・VP9（8192 以下・10bit まで）の 4:2:0 はそのまま。
//             H.264 / HEVC の 4:4:4・4:2:2・12bit・H.264 の 10bit と 4096 超は、映像 1 本のときと、タイル分割の 4:4:4・4:2:2（10bit まで）で、
//             表示用 GPU に聞いて最初の 1 コマを試してから（nvdecTryStream。世代で違う。扱えなければ、1 本なら CPU、タイル分割なら断る）
//   CPU     : 映像 1 本のときだけ。コーデックは FFmpeg にデコーダがあれば何でも（cpudecode）。画素形式は CPU デコードの経路が
//             読めるもの（直接か swscale 経由。pixfmt_readable。入れ物に書いていなければ開いて最初のコマで決める）
//   タイル分割（映像 2 本以上）は NVDEC で扱えるものだけ
PlayerController::SourceProbe PlayerController::probeSource(const QString& filename, const ImageSequence& seq, const std::optional<QString>& layer)
{
    FfmpegLog::startNewFile();   // FFmpeg のログの「同じ内容は 1 回」をここから数え直す（開くたびに最初に通る所）
    SourceProbe r;
    r.seq = seq;   // 連番は最初の画像で調べる（連番にするかは openPath が決める。DECODE_CORE.md 4.6）
    const QString source = r.seq.valid() ? r.seq.firstPath() : filename;
    // GPU で読める画像はヘッダだけで決める（FFmpeg で調べると 1 枚を丸ごと CPU でデコードし、その間 GUI が止まる。image_files.h）
    if (ImageSequence::isImageFile(source)) r.turn = turnFromExif(imageOrientation(source));   // 連番は最初の 1 枚の向きで全部を出す
    ImageHeader h;
    if (ImageSequence::isImageFile(source) && readImageHeader(source, h, layer)) {
        if (!r.seq.valid()) r.seq = ImageSequence::single(filename);
        r.route = DecodeRoute::Cpu;
        r.pixel = h.pixel;
        if (h.layer >= 0) r.seq.layer = h.layers[size_t(h.layer)].name;
        r.layers = std::move(h.layers);
        r.layer  = h.layer;
        return r;
    }
    // EXR: GPU で読めず、FFmpeg が読める名前の無い色も無い（Blender のレイヤーなど）。開き始める前に断る（今の画像を閉じない）
    if (!h.layers.empty() && std::none_of(h.layers.begin(), h.layers.end(), [](const ImageLayer& l) {
            return l.kind == ImageLayer::Kind::Color && !l.name.contains('.'); })) {
        const ImageLayer& l = h.layers.front();
        const bool outside = l.x < 0 || l.y < 0 || qint64(l.x) + l.dataW > l.width || qint64(l.y) + l.dataH > l.height;
        r.why = outside ? tr("絵のデータが画像の範囲の外にはみ出している EXR（オーバースキャン）は、レイヤー入りのものは開けません。")
                        : tr("この EXR の作り（圧縮形式・タイルなど）は、レイヤー入りのものは開けません。");
        return r;
    }
    const QByteArray path = source.toUtf8();
    AVFormatContext* fmt = nullptr;
    if (avformat_open_input(&fmt, path.constData(), nullptr, nullptr) < 0) {
        r.why = tr("動画ファイルとして読み込めません。");
        return r;
    }
    if (readStreamInfo(fmt) < 0) {
        avformat_close_input(&fmt);
        r.why = tr("動画ファイルとして読み込めません。");
        return r;
    }

    const AVCodecParameters* par = nullptr;
    int videoStreams = 0, videoIndex = -1;
    // タイル分割: 色差・ビット深度・コーデックがはっきり違う映像が混ざっていないか（形式が分からないままの映像は見ない）
    bool sameFormat = true;
    auto differs = [](const AVCodecParameters* a, const AVCodecParameters* b) {
        const AVPixFmtDescriptor* x = av_pix_fmt_desc_get(static_cast<AVPixelFormat>(a->format));
        const AVPixFmtDescriptor* y = av_pix_fmt_desc_get(static_cast<AVPixelFormat>(b->format));
        return a->codec_id != b->codec_id
            || (x && y && (x->log2_chroma_w != y->log2_chroma_w || x->log2_chroma_h != y->log2_chroma_h || x->comp[0].depth != y->comp[0].depth));
    };
    for (unsigned i = 0; i < fmt->nb_streams; i++) {
        const AVStream* st = fmt->streams[i];
        if (st->codecpar->codec_type != AVMEDIA_TYPE_VIDEO || (st->disposition & AV_DISPOSITION_ATTACHED_PIC)) continue;
        if (!par) { par = st->codecpar; videoIndex = int(i); }
        sameFormat = sameFormat && !differs(st->codecpar, par);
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
#if LIBAVFORMAT_VERSION_MAJOR >= 61
    // HEIC / AVIF の、1 枚を小さな画像に分けて持つもの（iPhone の写真など）: 映像が何本もあるように見えるが、タイル分割の動画ではない
    for (unsigned i = 0; i < fmt->nb_stream_groups; i++) {
        if (fmt->stream_groups[i]->type != AV_STREAM_GROUP_PARAMS_TILE_GRID) continue;
        avformat_close_input(&fmt);
        r.why = tr("HEIC / AVIF の、小さな画像に分けて保存された写真には対応していません。");
        return r;
    }
#endif
    r.pixel = describePixel(par);
    // 動画に書かれた向き（スマホの縦の動画など）
    if (const AVPacketSideData* sd = av_packet_side_data_get(par->coded_side_data, par->nb_coded_side_data, AV_PKT_DATA_DISPLAYMATRIX);
        sd && sd->size >= 9 * sizeof(int32_t) && r.turn == 0)
        r.turn = turnFromMatrix(reinterpret_cast<const int*>(sd->data));
    r.vr = vrFromFile(par, (fmt->streams[videoIndex]->disposition & AV_DISPOSITION_MULTILAYER) != 0);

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

    // タイル分割の 4:2:2 / 4:4:4（10bit まで）。GPU に聞いて、1 本目の最初のコマを試してから
    const bool wideTiles = videoStreams > 1 && d && !(d->flags & AV_PIX_FMT_FLAG_RGB) && d->nb_components >= 3
                        && d->log2_chroma_h == 0 && d->log2_chroma_w <= 1 && d->comp[0].depth <= 10;
    //   試す GPU: 表示用。扱えなければ、扱えるほかの GPU（タイルはその GPU だけに割り振る。decode_gpu_map.h）
    int tryGpu = g_openglDeviceID;
    if (wideTiles) {
        auto can = [&](int gpu) { return nvdecEngines(gpu, par->codec_id, d->log2_chroma_w, d->log2_chroma_h, d->comp[0].depth) > 0; };
        if (!can(tryGpu))
            for (int id : assignDecodeTiles(videoStreams, avcodec_get_name(par->codec_id), chromaFromLog2(d->log2_chroma_w, d->log2_chroma_h)))
                if (id != g_openglDeviceID && can(id)) { tryGpu = id; break; }
    }

    if (videoStreams > 1 && !sameFormat) {
        r.why = tr("タイルごとに形式の違う動画は開けません。");
    } else if (nvdecSize && yuv420upTo10) {
        r.route = DecodeRoute::Nvdec;
    } else if ((videoStreams == 1 || wideTiles) && nvdecTryStream(fmt, videoIndex, tryGpu)) {
        r.route = DecodeRoute::Nvdec;
    } else if (wideTiles) {
        r.why = d->log2_chroma_w == 1 ? tr("タイル分割の 4:2:2 は、この PC の GPU では再生できません（RTX 50 世代などが必要です）。\n\n%1").arg(what)
                                      : tr("タイル分割の 4:4:4 は、この PC の GPU では再生できません（HEVC で、RTX 20 世代以降が必要です）。\n\n%1").arg(what);
    } else if (videoStreams > 1) {
        r.why = tr("タイル分割の動画（映像 %1 本）は NVDEC で扱える形式のみ対応しています。\n"
                   "HEVC / AV1 / VP9: 4:2:0（HEVC は 4:2:2・4:4:4 も）, 10bit 以下, 1 本 8192 以下\n"
                   "H.264: 4:2:0, 8bit, 1 本 4096 以下\n\n"
                   "%2").arg(videoStreams).arg(what);
    } else if (pf == AV_PIX_FMT_NONE || pixfmt_readable(pf)) {
        r.route = DecodeRoute::Cpu;
    } else {
        r.why = tr("未対応の画素形式です。\n\n%1").arg(what);
    }
    // 連番でない画像: 1 枚の画像として連番と同じ道（seqdecode。GPU デコード・32K）で開く。
    //   画像の形式で開いたものだけ（動く PNG（apng）・動く JPEG XL などは今までどおり cpudecode が動画として開く）
    if (!r.seq.valid()) {
        const QByteArray ifmt = fmt->iformat ? fmt->iformat->name : "";
        const bool image = ifmt == "image2" || ifmt.endsWith("_pipe");
        r.seq = r.route == DecodeRoute::Cpu && videoStreams == 1 && image && ImageSequence::isImageFile(filename)
              ? ImageSequence::single(filename) : ImageSequence();
    }
    avformat_close_input(&fmt);
    return r;
}

QString PlayerController::frameImageLabel(int frame) const
{
    if (!fileOpen() || !openSeq_.valid() || frame < 0 || frame >= openSeq_.frames()) return QString();
    const int n = openSeq_.numberForFrame(frame), shown = openSeq_.shownNumber(frame);
    QString t = "#" + openSeq_.formatNumber(n);
    if (shown != n) t += QString(" 抜け→%1").arg(openSeq_.formatNumber(shown));
    return t;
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
    const SourceProbe pr = probePath_ == filePath ? probe_ : probeSource(filePath, ImageSequence(), layerWanted_);
    probePath_.clear();
    srcPixel_   = pr.pixel;
    srcAudio_   = pr.audio;
    srcAudioCh_ = pr.audioCh;
    layers_     = pr.layers;
    layerIndex_ = pr.layer;
    fileTurn_   = pr.turn;
    if (engine_) engine_->setTurn(turnWanted_.value_or(pr.turn));   // 前のファイルの絵はもう片付いている
    turnWanted_.reset();
    vrFile_ = pr.vr;
    vrNow_ = VrResult();       // 大きさが分かってから決める（init_decodethread_complete の applyVr）
    if (engine_) engine_->setVr(vrNow_.source);
    emit vrChanged();
    openSeq_ = ImageSequence();
    switch (pr.route) {
    case DecodeRoute::Nvdec:      decodestream = new nvgpudecode(filePath); break;
    case DecodeRoute::Cpu:
        openSeq_ = pr.seq;
        if (pr.seq.valid() || pr.seq.still()) {
            int threads = 0, pBind = -1;
            seqdecode::threadsFromSettings(&threads, &pBind);
            decodestream = new seqdecode(pr.seq, g_AppSettings.seq_fps, threads, pBind);
        } else {
            decodestream = new cpudecode(filePath);
        }
        break;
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
    connect(decodestream, &decode_thread::transfer_uncompressed, this, [this] {
        emit alertRequested(QStringLiteral("warning"), tr("転送の圧縮を使えません"),
                            tr("GPU 間の転送を圧縮なしで続けます。動きがカクつくことがあります。\n\n"
                               "VRAM が不足している可能性があります。ほかのアプリを閉じてから、ファイルを開き直してください。"));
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
    applyVr();   // 最初のコマを描く前に
    emit rangeChanged();
    emit jumpChanged();   // 指定フレームの番号は、動画の長さに収めて出す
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
    if (!openSeq_.still() && !std::exchange(startPaused_, false)) {   // 1 枚の画像は最初のコマを出したまま止めておく（回すと同じ画像を毎コマ処理し続ける）
        setPlayIntent(true);
        emit send_manual_resumeplayback();
    }
    start_fps_thread(VideoInfo.fps * g_AppSettings.video_speed_ratio);
    opening_ = false;
    emit stateChanged();
    if (std::exchange(noticeSequence_, false) && openSeq_.valid())
        emit sequenceNotice(openSeq_.displayName(), int(openSeq_.numbers.size()));
    if (dolbyOnly() > 0) emit dolbyNotice(dolbyOnly());
    if (neighborQueue_ != 0) QTimer::singleShot(0, this, &PlayerController::flushNeighborQueue);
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
