#include "src/qmlui/settings/decodesettings.h"
#include "src/main/__global__.h"
#include "src/videoprocess/nvgpu/decode_gpu_map.h"
#include "src/videoprocess/seq/seqdecode.h"
#include "src/videoprocess/seq/cpu_cores.h"

#include <QVariantMap>
#include <algorithm>
#include <set>

DecodeSettings::DecodeSettings(QObject* parent)
    : QObject(parent)
{
}

// GPU 名から先頭の "NVIDIA " を省く（他の画面と同じ）
static QString shortGpuName(QString n)
{
    if (n.startsWith("NVIDIA ")) n.remove(0, 7);
    return n;
}

// 見込みに使うコーデック名（decode_gpu_map.h の gpuCanDecode と同じ名前に）
static std::string codecKey(const QString& c)
{
    if (c.contains("av1"))  return "av1";
    if (c.contains("hevc")) return "hevc";
    if (c.contains("h264")) return "h264";
    return std::string();
}

// g_GPUInfo に編集中の重みを当てたもの（割り振りの見込み用）
static std::vector<GPUInfo> editedGpus(const std::map<int, int>& weights)
{
    std::vector<GPUInfo> tmp = g_GPUInfo;
    for (GPUInfo& g : tmp) {
        auto it = weights.find(g.deviceID);
        if (it != weights.end()) g.decode_weight = it->second;
    }
    return tmp;
}

bool DecodeSettings::multiGpu() const
{
    // 開いているファイルがあればその割り振りで、無ければ「重みが 1 以上でデコードできる GPU」の数で判断する
    const std::vector<GPUInfo> tmp = editedGpus(weights_);
    const std::string key = codecKey(fileCodec_);
    const char* codec = key.empty() ? nullptr : key.c_str();
    std::set<int> used;
    if (fileTiles_ > 0) {
        for (int id : assignDecodeTiles(fileTiles_, codec, fileChroma_, tmp)) used.insert(id);
    } else {
        for (const GPUInfo& g : tmp)
            if (effectiveDecodeWeight(g) > 0 && gpuCanDecode(g, codec, fileChroma_)) used.insert(g.deviceID);
    }
    return used.size() > 1;
}

QString DecodeSettings::weightsNote() const
{
    if (g_GPUInfo.size() <= 1) return QStringLiteral("GPU が 1 基のため使用できません");
    return QString();
}

QVariantList DecodeSettings::gpus() const
{
    const std::vector<GPUInfo> tmp = editedGpus(weights_);
    const std::string key = codecKey(fileCodec_);
    const char* codec = key.empty() ? nullptr : key.c_str();
    std::map<int, int> tiles;
    if (fileTiles_ > 0)
        for (int id : assignDecodeTiles(fileTiles_, codec, fileChroma_, tmp)) tiles[id]++;

    std::vector<const GPUInfo*> order;   // 表示用 GPU を先頭に、残りは番号順
    for (const GPUInfo& g : tmp) order.push_back(&g);
    std::stable_sort(order.begin(), order.end(), [](const GPUInfo* a, const GPUInfo* b) {
        const bool pa = a->deviceID == g_openglDeviceID, pb = b->deviceID == g_openglDeviceID;
        if (pa != pb) return pa;
        return a->deviceID < b->deviceID;
    });

    QVariantList list;
    for (const GPUInfo* g : order) {
        QVariantMap m;
        m["id"]        = g->deviceID;
        m["name"]      = shortGpuName(g->deviceName);
        m["sm"]        = QString("sm_%1%2").arg(g->CC_major).arg(g->CC_minor);
        m["weight"]    = effectiveDecodeWeight(*g);
        m["minWeight"] = minDecodeWeight(*g);
        m["canDecode"] = gpuCanDecode(*g, codec, fileChroma_);
        m["primary"]   = (g->deviceID == g_openglDeviceID);
        m["dec"]       = g->Decoder_Usage;
        m["tiles"]     = fileTiles_ > 0 ? tiles[g->deviceID] : -1;
        list << m;
    }
    return list;
}

// 転送の圧縮の選択肢（エンコード設定も同じものを使う。EncodeController::xferCodecOptions）
QVariantList DecodeSettings::xferCodecOptionList()
{
    auto opt = [](const char* t, const char* v) { return QVariantMap{ {"text", QString::fromUtf8(t)}, {"value", QString::fromUtf8(v)} }; };
    // ANS = 圧縮率重視（PCIe が細い構成向け）、Bitcomp = 速さ重視（PCIe が太い構成向け）
    return { opt("なし", "none"), opt("ANS（圧縮率重視）", "ans"), opt("Bitcomp（速さ重視）", "bitcomp"), opt("Cascaded", "cascaded") };
}

// 連番画像のフレームレートの選択肢（値は FFmpeg の framerate の書き方）
QVariantList DecodeSettings::seqFpsOptions()
{
    auto opt = [](const char* t, const char* v) { return QVariantMap{ {"text", QString::fromUtf8(t)}, {"value", QString::fromUtf8(v)} }; };
    return { opt("23.976", "24000/1001"), opt("24", "24"), opt("25", "25"), opt("29.97", "30000/1001"), opt("30", "30"),
             opt("48", "48"), opt("50", "50"), opt("59.94", "60000/1001"), opt("60", "60"), opt("120", "120") };
}

void DecodeSettings::setSeqFps(const QString& v)
{
    if (v == seqFps_) return;
    bool known = false;
    for (const QVariant& o : seqFpsOptions()) known = known || o.toMap().value("value").toString() == v;
    if (!known) return;
    seqFps_ = v;
    emit changed();
}

int  DecodeSettings::seqThreadsAuto() const { return seqdecode::autoThreads(); }
int  DecodeSettings::seqThreadsMaxP() const { return std::clamp(cpuCores().pCount, 1, seqdecode::kMaxThreads); }
int  DecodeSettings::seqThreadsMaxE() const { return std::clamp(cpuCores().eCount, 0, seqdecode::kMaxThreads); }
bool DecodeSettings::cpuHybrid() const { return cpuCores().hybrid; }
int  DecodeSettings::cpuPCount() const { return cpuCores().pCount; }
int  DecodeSettings::cpuECount() const { return cpuCores().eCount; }

void DecodeSettings::setSeqThreadsManual(bool on)
{
    if (on == seqManual_) return;
    seqManual_ = on;
    const bool hy = cpuHybrid();
    if (on && seqP_ + (hy ? seqE_ : 0) <= 0) {
        const int a = seqThreadsAuto();
        if (hy) {
            seqP_ = std::min(a, seqThreadsMaxP());
            seqE_ = std::min(a - seqP_, seqThreadsMaxE());
        } else {
            seqP_ = std::min(a, seqThreadsMaxP());
            seqE_ = 0;
        }
    }
    emit changed();
}

// 合わせて 1 本以上（P / E に分かれていない CPU は P が 1 本以上）
void DecodeSettings::setSeqThreadsP(int n)
{
    const bool hy = cpuHybrid();
    n = qBound(hy ? 0 : 1, n, seqThreadsMaxP());
    if (hy && n + seqE_ == 0) n = 1;
    if (n == seqP_) return;
    seqP_ = n;
    emit changed();
}

void DecodeSettings::setSeqThreadsE(int n)
{
    if (!cpuHybrid()) return;
    n = qBound(0, n, seqThreadsMaxE());
    if (seqP_ + n == 0) n = 1;
    if (n == seqE_) return;
    seqE_ = n;
    emit changed();
}

void DecodeSettings::setXferCodec(const QString& v)
{
    if (v == xferCodec_ || (v != "none" && v != "cascaded" && v != "bitcomp" && v != "ans")) return;
    xferCodec_ = v;
    emit changed();
}

void DecodeSettings::setXferDelta(bool on)
{
    if (on == xferDelta_) return;
    xferDelta_ = on;
    emit changed();
}

bool DecodeSettings::dirty() const
{
    if (xferCodec_ != g_AppSettings.decode_xfer_codec || xferDelta_ != g_AppSettings.decode_xfer_delta) return true;
    if (seqFps_ != g_AppSettings.seq_fps) return true;
    if (seqManual_ != g_AppSettings.seq_threads_manual) return true;
    if (seqManual_ && (seqP_ != g_AppSettings.seq_threads_p || seqE_ != g_AppSettings.seq_threads_e)) return true;
    for (const GPUInfo& g : g_GPUInfo) {
        auto it = weights_.find(g.deviceID);
        if (it != weights_.end() && it->second != effectiveDecodeWeight(g)) return true;
    }
    return false;
}

void DecodeSettings::open(int tiles, const QString& codec, ChromaFmt chroma, bool seq, bool fileOpen)
{
    weights_.clear();
    for (const GPUInfo& g : g_GPUInfo) weights_[g.deviceID] = effectiveDecodeWeight(g);
    fileTiles_ = tiles;
    fileCodec_ = codec;
    fileChroma_ = chroma;
    xferCodec_ = g_AppSettings.decode_xfer_codec;
    xferDelta_ = g_AppSettings.decode_xfer_delta;
    seqFps_    = g_AppSettings.seq_fps;
    seqManual_ = g_AppSettings.seq_threads_manual;
    seqP_      = qBound(0, g_AppSettings.seq_threads_p, seqThreadsMaxP());   // 別の PC の ini なら、この CPU の数まで
    seqE_      = cpuHybrid() ? qBound(0, g_AppSettings.seq_threads_e, seqThreadsMaxE()) : 0;
    fileSeq_   = seq;
    fileOpen_  = fileOpen;
    emit changed();
    emit opened();
}

void DecodeSettings::setWeight(int deviceId, int weight)
{
    auto it = weights_.find(deviceId);
    if (it == weights_.end()) return;
    int lo = 0;
    for (const GPUInfo& g : g_GPUInfo) if (g.deviceID == deviceId) lo = minDecodeWeight(g);
    weight = qBound(lo, weight, 10);
    if (it->second == weight) return;
    it->second = weight;
    emit changed();
}

void DecodeSettings::apply(bool reopen)
{
    const bool wasDirty = dirty();
    g_AppSettings.decode_xfer_codec = xferCodec_;
    g_AppSettings.decode_xfer_delta = xferDelta_;
    g_AppSettings.seq_fps           = seqFps_;
    g_AppSettings.seq_threads_manual = seqManual_;
    g_AppSettings.seq_threads_p      = seqP_;
    g_AppSettings.seq_threads_e      = seqE_;
    for (GPUInfo& g : g_GPUInfo) {
        auto it = weights_.find(g.deviceID);
        if (it != weights_.end()) g.decode_weight = it->second;
    }
    emit closed();
    if (reopen && wasDirty) emit reopenRequested();
}

void DecodeSettings::cancel()
{
    emit closed();
}
