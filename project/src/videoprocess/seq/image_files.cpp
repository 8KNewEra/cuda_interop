#include "src/videoprocess/seq/image_files.h"

#include <QDir>
#include <QBuffer>
#include <QFile>
#include <QFileInfo>
#include <QRegularExpression>
#include <algorithm>
#include <cstring>
#include <gpuimg/gpuimg_decode.h>

// ---------------------------------------------------------------- 連番・1 枚・フォルダの一覧（ImageSequence）
namespace {
// FFmpeg の image2 が読める静止画のうち、よく使うもの
const char* const kImageExts[] = {
    "png", "jpg", "jpeg", "tif", "tiff", "exr", "dpx", "cin", "bmp", "tga", "webp", "hdr",
    "jp2", "j2k", "jxl", "pgm", "ppm", "pbm", "pfm", "sgi", "qoi", "pcx",
};
constexpr int kMaxDigits = 9;   // int に収まる桁数
}

bool ImageSequence::isImageFile(const QString& path)
{
    const QString ext = QFileInfo(path).suffix().toLower();
    for (const char* e : kImageExts)
        if (ext == QLatin1String(e)) return true;
    return false;
}

ImageSequence ImageSequence::detect(const QString& path)
{
    ImageSequence s;
    if (!isImageFile(path)) return s;
    const QFileInfo fi(path);

    // 番号 = 拡張子の直前の数字の並び
    static const QRegularExpression nameRe(QStringLiteral("^(.*?)(\\d+)(\\.[^.]+)$"));
    const QRegularExpressionMatch m = nameRe.match(fi.fileName());
    if (!m.hasMatch() || m.captured(2).size() > kMaxDigits) return s;
    const QString digits = m.captured(2);
    // 0 埋め（先頭が 0 で 2 桁以上）なら同じ桁数のものだけ。そうでなければ 0 埋めの無い番号と、同じ桁数のもの
    const bool padded = digits.size() > 1 && digits.front() == QLatin1Char('0');

    s.dir    = fi.absolutePath();
    s.prefix = m.captured(1);
    s.suffix = m.captured(3);
    s.digits = int(digits.size());

    const QRegularExpression sib(
        QStringLiteral("^") + QRegularExpression::escape(s.prefix) + QStringLiteral("(\\d+)")
            + QRegularExpression::escape(s.suffix) + QStringLiteral("$"),
        QRegularExpression::CaseInsensitiveOption);   // Windows は大文字小文字を区別しない

    std::vector<std::pair<int, QString>> found;
    const QStringList all = QDir(s.dir).entryList(QStringList{ QStringLiteral("*") + s.suffix }, QDir::Files);
    for (const QString& name : all) {
        const QRegularExpressionMatch sm = sib.match(name);
        if (!sm.hasMatch()) continue;
        const QString d = sm.captured(1);
        if (d.size() > kMaxDigits) continue;
        const bool samePad = d.size() == digits.size();
        const bool noPad   = d.size() == 1 || d.front() != QLatin1Char('0');
        if (padded ? !samePad : !(samePad || noPad)) continue;
        found.emplace_back(d.toInt(), name);
    }
    std::sort(found.begin(), found.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    // 同じ番号が 2 つ（a_1.png と a_01.png など）は先のものだけ
    found.erase(std::unique(found.begin(), found.end(), [](const auto& a, const auto& b) { return a.first == b.first; }), found.end());
    for (auto& [n, name] : found) {
        s.numbers.push_back(n);
        s.names.push_back(std::move(name));
    }
    return s;
}

ImageSequence ImageSequence::single(const QString& path)
{
    const QFileInfo fi(path);
    ImageSequence s;
    s.dir    = fi.absolutePath();
    s.prefix = fi.fileName();   // 表示名はファイル名のまま（digits = 0 なので # は付かない）
    s.numbers.push_back(0);
    s.names.push_back(fi.fileName());
    return s;
}

QString ImageSequence::key() const
{
    return (dir + '/' + prefix + QLatin1Char('*') + suffix).toLower();   // * はファイル名に使えない
}

int ImageSequence::frameOf(const QString& path) const
{
    const QString name = QFileInfo(path).fileName();
    for (size_t i = 0; i < names.size(); i++)
        if (names[i].compare(name, Qt::CaseInsensitive) == 0) return numbers[i] - first();
    return -1;
}

// 名前は VideoEngine の画像保存（videoengine_screenshot.cpp）と合わせる
bool ImageSequence::isScreenshotName(const QString& path)
{
    static const QRegularExpression re(QStringLiteral("^screenshot_.*_No\\.\\d+(_\\d+)?\\.[^.]+$"), QRegularExpression::CaseInsensitiveOption);
    return re.match(QFileInfo(path).fileName()).hasMatch();
}

// 数字の続きは大きさで、ほかは大文字小文字を区別せずに比べる（QCollator の数字の扱いは OS の言語の設定で変わるので使わない）
static int compareNatural(const QString& a, const QString& b)
{
    auto digit = [](QChar c) { return c >= QLatin1Char('0') && c <= QLatin1Char('9'); };
    qsizetype i = 0, j = 0;
    while (i < a.size() && j < b.size()) {
        if (digit(a[i]) && digit(b[j])) {
            while (i < a.size() && a[i] == QLatin1Char('0')) i++;
            while (j < b.size() && b[j] == QLatin1Char('0')) j++;
            const qsizetype i0 = i, j0 = j;
            while (i < a.size() && digit(a[i])) i++;
            while (j < b.size() && digit(b[j])) j++;
            if (i - i0 != j - j0) return i - i0 < j - j0 ? -1 : 1;   // 桁の多い方が大きい
            for (qsizetype k = 0; k < i - i0; k++)
                if (a[i0 + k] != b[j0 + k]) return a[i0 + k] < b[j0 + k] ? -1 : 1;
            continue;
        }
        const QChar x = a[i].toCaseFolded(), y = b[j].toCaseFolded();
        if (x != y) return x < y ? -1 : 1;
        i++; j++;
    }
    const qsizetype ra = a.size() - i, rb = b.size() - j;
    return ra == rb ? 0 : ra < rb ? -1 : 1;
}

QStringList ImageSequence::imagesIn(const QString& dir)
{
    QStringList list;
    const QStringList all = QDir(dir).entryList(QDir::Files, QDir::Unsorted);
    for (const QString& name : all)
        if (isImageFile(name)) list << name;
    sortByName(list);
    return list;
}

void ImageSequence::sortByName(QStringList& names)
{
    std::sort(names.begin(), names.end(), [](const QString& a, const QString& b) {
        const int c = compareNatural(a, b);
        return c != 0 ? c < 0 : a < b;   // 図2 と 図02 などの順も決まるように
    });
}

// n 以下で最も大きい番号の位置（抜けていれば手前の画像）
static int indexAtOrBefore(const std::vector<int>& numbers, int n)
{
    const auto it = std::upper_bound(numbers.begin(), numbers.end(), n);
    return std::max(0, int(it - numbers.begin()) - 1);
}

QString ImageSequence::pathForFrame(int frame) const
{
    if (numbers.empty()) return QString();
    return path(indexAtOrBefore(numbers, first() + std::clamp(frame, 0, frames() - 1)));
}

int ImageSequence::shownNumber(int frame) const
{
    if (numbers.empty()) return 0;
    return numbers[size_t(indexAtOrBefore(numbers, first() + std::clamp(frame, 0, frames() - 1)))];
}

QString ImageSequence::formatNumber(int n) const
{
    return QString("%1").arg(n, digits, 10, QLatin1Char('0'));
}

QString ImageSequence::displayName() const
{
    return prefix + QString(digits, QLatin1Char('#')) + suffix;
}

QString ImageSequence::missingSummary(int maxRuns) const
{
    QStringList runs;
    int more = 0;
    for (size_t i = 1; i < numbers.size(); i++) {
        const int a = numbers[i - 1] + 1, b = numbers[i] - 1;
        if (a > b) continue;
        if (int(runs.size()) >= maxRuns) { more++; continue; }
        runs << (a == b ? QString::number(a) : QString("%1-%2").arg(a).arg(b));
    }
    QString t = runs.join(QStringLiteral(", "));
    if (more > 0) t += QString(" ほか %1 か所").arg(more);
    return t;
}

// ---------------------------------------------------------------- ヘッダだけ読む（readImageHeader）
namespace {
unsigned be16(const uchar* p) { return (unsigned(p[0]) << 8) | p[1]; }
unsigned be32(const uchar* p) { return (be16(p) << 16) | be16(p + 2); }

QString pixelText(int bits, bool gray) { return QString("%1bit %2").arg(bits).arg(gray ? QStringLiteral("モノクロ") : QStringLiteral("RGB")); }

// PNG: 画像データ（IDAT）の手前まで。gpuimg_probe は全部の IDAT をたどるので、大きなファイルでは遅い
bool pngHeader(QFile& f, ImageHeader& h)
{
    f.seek(8);
    int depth = 0, color = -1;
    for (int n = 0; n < 1000; n++) {
        uchar c[8];
        if (f.read(reinterpret_cast<char*>(c), 8) != 8) return false;
        const unsigned len = be32(c);
        if (std::memcmp(c + 4, "IDAT", 4) == 0) break;
        if (std::memcmp(c + 4, "acTL", 4) == 0) return false;   // 動く PNG
        if (std::memcmp(c + 4, "IHDR", 4) == 0) {
            uchar d[13];
            if (len != 13 || f.read(reinterpret_cast<char*>(d), 13) != 13) return false;
            h.width  = int(std::min(be32(d), 0x7fffffffu));
            h.height = int(std::min(be32(d + 4), 0x7fffffffu));
            depth = d[8];
            color = d[9];
            if ((depth != 8 && depth != 16) || color == 3 || d[12] != 0) return false;   // 1〜4bit・パレット・インターレース
            if (!f.seek(f.pos() + 4)) return false;
        } else if (!f.seek(f.pos() + qint64(len) + 4)) {
            return false;
        }
    }
    if (color < 0) return false;
    h.kind  = ImageHeader::Kind::Png;
    h.pixel = pixelText(depth, color == 0 || color == 4);
    return true;
}

// JPEG の色の間引き（"4:2:0" など）。分からなければ空
QString jpegChroma(const uchar* d, size_t size)
{
    for (size_t pos = 2; pos + 4 <= size && d[pos] == 0xFF;) {
        const uchar m = d[pos + 1];
        if (m == 0xFF) { pos++; continue; }
        if (m == 0xDA) break;
        const size_t len = be16(d + pos + 2);
        if (m >= 0xC0 && m <= 0xCF && m != 0xC4 && m != 0xC8 && m != 0xCC) {
            const uchar* s = d + pos + 4;
            if (len < 17 || pos + 2 + len > size || s[5] != 3) break;
            const int hs = s[7] >> 4, vs = s[7] & 15, hc = s[10] >> 4, vc = s[10] & 15;
            if (hs == hc && vs == vc)         return QStringLiteral("4:4:4");
            if (hs == 2 * hc && vs == vc)     return QStringLiteral("4:2:2");
            if (hs == 2 * hc && vs == 2 * vc) return QStringLiteral("4:2:0");
            if (hs == 4 * hc && vs == vc)     return QStringLiteral("4:1:1");
            break;
        }
        pos += 2 + len;
    }
    return QString();
}
}

namespace {
// TIFF の形（EXIF も同じ）の最初の IFD から Orientation（0x0112）を読む。d は TIFF の頭から
int tiffOrientation(QIODevice& d)
{
    auto at = [&d](qint64 pos, int n) { return pos >= 0 && d.seek(pos) ? d.read(n) : QByteArray(); };
    const QByteArray h = at(0, 16);
    if (h.size() < 8) return 1;
    const bool le = h[0] == 'I';
    if (!(le ? h.startsWith("II") : h.startsWith("MM"))) return 1;
    auto num = [le](const QByteArray& b, int pos, int n) {
        quint64 v = 0;
        for (int i = 0; i < n; i++) v |= quint64(uchar(b[pos + i])) << (8 * (le ? i : n - 1 - i));
        return v;
    };
    const quint64 magic = num(h, 2, 2);
    const bool big = magic == 43;            // BigTIFF
    if ((magic != 42 && !big) || (big && h.size() < 16)) return 1;
    const quint64 ifd = big ? num(h, 8, 8) : num(h, 4, 4);
    if (ifd > quint64(d.size())) return 1;
    const int cn = big ? 8 : 2, en = big ? 20 : 12;
    const QByteArray c = at(qint64(ifd), cn);
    if (c.size() < cn) return 1;
    const int count = int(std::min<quint64>(num(c, 0, cn), 4096));
    const QByteArray e = at(qint64(ifd) + cn, count * en);
    for (int i = 0; (i + 1) * en <= e.size(); i++) {
        if (num(e, i * en, 2) != 0x0112) continue;
        const int v = int(num(e, i * en + (big ? 12 : 8), 2));   // SHORT 1 つ
        return v >= 1 && v <= 8 ? v : 1;
    }
    return 1;
}
}

int imageOrientation(const QString& path)
{
    QFile f(path);
    if (!f.open(QIODevice::ReadOnly)) return 1;
    const QByteArray head = f.peek(8);
    if (head.size() < 8) return 1;
    auto blob = [](QByteArray b) { QBuffer d(&b); return d.open(QIODevice::ReadOnly) ? tiffOrientation(d) : 1; };
    if (head.startsWith("II") || head.startsWith("MM")) return tiffOrientation(f);
    if (head.startsWith("\xFF\xD8")) {       // JPEG: 画像データの手前の APP1（Exif）
        for (qint64 pos = 2; f.seek(pos);) {
            const QByteArray m = f.read(4);
            if (m.size() < 4 || uchar(m[0]) != 0xFF) return 1;
            const uchar id = uchar(m[1]);
            if (id == 0xFF) { pos++; continue; }             // 詰め物
            if (id == 0xDA || id == 0xD9) return 1;
            const int len = int(be16(reinterpret_cast<const uchar*>(m.constData()) + 2));
            if (len < 2) return 1;
            if (id == 0xE1) {
                const QByteArray b = f.read(len - 2);
                if (b.startsWith(QByteArrayLiteral("Exif\0\0"))) return blob(b.mid(6));
            }
            pos += 2 + len;
        }
        return 1;
    }
    if (head.startsWith("\x89PNG")) {        // PNG: 画像データ（IDAT）の手前の eXIf
        qint64 pos = 8;
        for (int n = 0; n < 1000 && f.seek(pos); n++) {
            const QByteArray c = f.read(8);
            if (c.size() < 8 || c.endsWith("IDAT")) return 1;
            const qint64 len = qint64(be32(reinterpret_cast<const uchar*>(c.constData())));
            if (c.endsWith("eXIf")) return len < (1 << 20) ? blob(f.read(len)) : 1;
            pos += 12 + len;
        }
    }
    return 1;
}

std::vector<ImageLayer> imageLayers(const void* data, size_t size)
{
    int32_t n = 0;
    if (gpuimg_list_layers(data, size, nullptr, 0, &n) != GPUIMG_OK || n <= 0) return {};
    std::vector<gpuimg_layer_info> v(static_cast<size_t>(n));
    v[0].struct_size = sizeof(gpuimg_layer_info);
    if (gpuimg_list_layers(data, size, v.data(), n, &n) != GPUIMG_OK) return {};
    std::vector<ImageLayer> out;
    for (const gpuimg_layer_info& l : v) {
        ImageLayer o;
        o.name      = QString::fromUtf8(l.name);
        o.channels  = QString::fromUtf8(l.channels);
        o.kind      = static_cast<ImageLayer::Kind>(l.kind);
        o.isDefault = l.is_default != 0;
        o.width = l.display_width; o.height = l.display_height;
        o.x = l.data_x;            o.y = l.data_y;
        o.dataW = l.width;         o.dataH = l.height;
        // データが表示の範囲からはみ出すもの（オーバースキャン）は切り取れない。32bit の整数（番号）は画面に出せない
        const bool inside = o.x >= 0 && o.y >= 0 && qint64(o.x) + o.dataW <= o.width && qint64(o.y) + o.dataH <= o.height;
        o.usable = l.gpu_supported && inside && l.sample != GPUIMG_SAMPLE_UINT32;
        out.push_back(o);
    }
    return out;
}

int pickLayer(const std::vector<ImageLayer>& layers, const std::optional<QString>& name, bool exact)
{
    int def = -1;
    for (int i = 0; i < int(layers.size()); i++) {
        if (!layers[size_t(i)].usable) continue;
        if (name && layers[size_t(i)].name == *name) return i;
        if (layers[size_t(i)].isDefault) def = i;
    }
    return name && exact ? -1 : def;
}

bool readImageHeader(const QString& path, ImageHeader& out, const std::optional<QString>& layer)
{
    out = ImageHeader();
    QFile f(path);
    if (!f.open(QIODevice::ReadOnly)) return false;
    QByteArray head = f.peek(16);
    if (head.size() < 16) return false;
    const uchar* p = reinterpret_cast<const uchar*>(head.constData());
    if (std::memcmp(p, "\x89PNG\r\n\x1a\n", 8) == 0) return pngHeader(f, out) && out.width > 0 && out.height > 0;

    using Kind = ImageHeader::Kind;
    const bool jpeg = p[0] == 0xFF && p[1] == 0xD8;
    if (jpeg)                                                                      out.kind = Kind::Jpeg;
    else if (std::memcmp(p, "\x76\x2f\x31\x01", 4) == 0)                           out.kind = Kind::Exr;
    else if (std::memcmp(p, "SDPX", 4) == 0 || std::memcmp(p, "XPDS", 4) == 0)     out.kind = Kind::Dpx;
    else if (std::memcmp(p, "II", 2) == 0 || std::memcmp(p, "MM", 2) == 0)         out.kind = Kind::Tiff;
    else return false;

    gpuimg_decode_info info{};
    info.struct_size = sizeof(info);
    bool ok = false;
    if (jpeg) {   // ヘッダは画像データの手前にそろっている。先頭だけで足りなければ全部を見る
        head = f.peek(1 << 20);
        ok = gpuimg_probe(head.constData(), size_t(head.size()), &info) == GPUIMG_OK && info.gpu_supported;
    }
    if (!ok) {
        const uchar* m = f.map(0, f.size());   // 触った所だけ読まれる（位置の表など）
        if (!m) return false;
        info = {};
        info.struct_size = sizeof(info);
        QByteArray name;
        if (out.kind == Kind::Exr) {
            out.layers = imageLayers(m, size_t(f.size()));
            out.layer  = pickLayer(out.layers, layer);
            if (out.layer < 0) return false;
            name = out.layers[size_t(out.layer)].name.toUtf8();
        }
        if (gpuimg_probe_layer(m, size_t(f.size()), out.layer >= 0 ? name.constData() : nullptr, &info, nullptr) != GPUIMG_OK
            || !info.gpu_supported) return false;
    }
    if (info.width <= 0 || info.height <= 0) return false;
    const ImageLayer* l = out.layer >= 0 ? &out.layers[size_t(out.layer)] : nullptr;
    out.width  = l ? l->width : info.width;
    out.height = l ? l->height : info.height;
    const bool gray = info.layout == GPUIMG_GRAY || info.layout == GPUIMG_GRAY_ALPHA;
    if (jpeg && !gray) {
        const QString c = jpegChroma(reinterpret_cast<const uchar*>(head.constData()), size_t(head.size()));
        out.pixel = c.isEmpty() ? QStringLiteral("8bit") : QStringLiteral("8bit ") + c;
    } else {
        const int bits = out.kind == Kind::Dpx ? info.compression   // DPX は素材のビット数が入る
                       : info.sample == GPUIMG_SAMPLE_UINT8 ? 8 : info.sample == GPUIMG_SAMPLE_FLOAT ? 32 : 16;
        out.pixel = pixelText(bits, gray);
        if (l && l->kind != ImageLayer::Kind::Color && !gray) out.pixel += QStringLiteral("（%1）").arg(l->channels);
    }
    return true;
}
