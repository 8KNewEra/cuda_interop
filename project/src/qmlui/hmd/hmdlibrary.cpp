#include "src/qmlui/hmd/hmdlibrary.h"
#include "src/main/__global__.h"
#include "src/qmlui/player/playercontroller.h"
#include "src/videoprocess/common/thumbnail.h"
#include "src/videoprocess/seq/image_files.h"

#include <QCryptographicHash>
#include <QDateTime>
#include <QDir>
#include <QFileDialog>
#include <QFileInfo>
#include <QStandardPaths>
#include <algorithm>

namespace {
constexpr int kRecent = 40;               // 覚えておく数
constexpr int kThumbFiles = 2000;         // PC に残すサムネイルの数
constexpr int kThumbsInMemory = 300;
const QSize   kThumb(HmdPanel::kThumbW, HmdPanel::kThumbH);

QString thumbDir() { return QStandardPaths::writableLocation(QStandardPaths::CacheLocation) + QStringLiteral("/thumbnails"); }

// 中身が変われば別のものになる名前
QString thumbFile(const QFileInfo& fi)
{
    const QString key = QStringLiteral("%1|%2|%3").arg(fi.absoluteFilePath().toLower()).arg(fi.size()).arg(fi.lastModified().toMSecsSinceEpoch());
    return thumbDir() + '/' + QString::fromLatin1(QCryptographicHash::hash(key.toUtf8(), QCryptographicHash::Md5).toHex()) + QStringLiteral(".png");
}

QImage loadOrMake(const QString& path, const std::atomic<bool>& stop)
{
    const QFileInfo fi(path);
    if (!fi.isFile()) return {};
    const QString file = thumbFile(fi);
    if (QImage image; image.load(file)) return image;
    const QImage image = videoThumbnail(path, kThumb, stop);
    if (!image.isNull() && QDir().mkpath(thumbDir())) image.save(file);   // 残せなくても、今回は出せる
    return image;
}

// 古いものから消す
void trimThumbs()
{
    const QFileInfoList all = QDir(thumbDir()).entryInfoList({ QStringLiteral("*.png") }, QDir::Files, QDir::Time);   // 新しい順
    for (int i = kThumbFiles; i < int(all.size()); ++i) QFile::remove(all[i].absoluteFilePath());
}

bool samePath(const QString& a, const QString& b) { return QDir::cleanPath(a).compare(QDir::cleanPath(b), Qt::CaseInsensitive) == 0; }
} // namespace

HmdLibrary::HmdLibrary(QObject* parent) : QObject(parent)
{
    folderPool_.setMaxThreadCount(1);
    thumbPool_.setMaxThreadCount(1);
    thumbPool_.setThreadPriority(QThread::LowestPriority);   // 再生の邪魔をしない
}

HmdLibrary::~HmdLibrary()
{
    stop_ = true;
    folderPool_.waitForDone();
    thumbPool_.waitForDone();
}

QStringList HmdLibrary::folders() const { return g_AppSettings.hmd_folders; }

void HmdLibrary::addFolder()
{
    const QStringList& have = g_AppSettings.hmd_folders;
    auto* dlg = new QFileDialog(nullptr, tr("HMD の一覧に出すフォルダを選択"), have.isEmpty() ? QFileInfo(g_AppSettings.decode_path).absolutePath() : have.last());
    dlg->setAttribute(Qt::WA_DeleteOnClose);
    dlg->setFileMode(QFileDialog::Directory);
    dlg->setOption(QFileDialog::ShowDirsOnly);
    connect(dlg, &QFileDialog::fileSelected, this, [this](const QString& dir) {
        QStringList& list = g_AppSettings.hmd_folders;
        if (dir.isEmpty() || std::any_of(list.begin(), list.end(), [&](const QString& d) { return samePath(d, dir); })) return;
        list << QDir::cleanPath(dir);
        emit foldersChanged();
    });
    dlg->open();
}

void HmdLibrary::removeFolder(int index)
{
    if (index < 0 || index >= g_AppSettings.hmd_folders.size()) return;
    g_AppSettings.hmd_folders.removeAt(index);
    emit foldersChanged();
}

void HmdLibrary::noteOpened(const QString& path)
{
    if (path.isEmpty() || path == current_) return;
    current_ = path;
    QStringList& list = g_AppSettings.recent_files;
    list.removeIf([&](const QString& p) { return samePath(p, path); });
    list.prepend(path);
    if (list.size() > kRecent) list = list.mid(0, kRecent);
}

void HmdLibrary::open()
{
    if (tab_ == HmdFiles::Here && current_.isEmpty())   // まだ何も開いていない: 中身のある方を先に
        tab_ = g_AppSettings.recent_files.isEmpty() && !g_AppSettings.hmd_folders.isEmpty() ? HmdFiles::Folders : HmdFiles::Recent;
    reload(true);
}

void HmdLibrary::setTab(int tab)
{
    if (tab < 0 || tab >= HmdFiles::kTabs) return;
    tab_ = tab;
    folder_.clear();   // 登録フォルダは、もう一度押すと一番上に戻る
    reload(true);
}

void HmdLibrary::turnPage(int step)
{
    const int to = std::clamp(page_ + step, 0, pages() - 1);
    if (loading_ || to == page_) return;
    page_ = to;
    ++serial_;
    publish();
}

void HmdLibrary::pick(quint64 serial, int index)
{
    const size_t i = size_t(page_) * HmdFiles::kPerPage + size_t(index);
    if (serial != serial_ || loading_ || index < 0 || i >= now_.rows.size()) return;
    const Row row = now_.rows[i];
    if (row.kind == HmdFiles::File) {
        if (!samePath(row.path, current_)) emit fileChosen(row.path);
        return;
    }
    folder_ = row.path;   // 上へ: 登録フォルダの一覧に戻るなら空
    reload(false);
}

int HmdLibrary::pages() const { return std::max(1, (int(now_.rows.size()) + HmdFiles::kPerPage - 1) / HmdFiles::kPerPage); }

std::pair<size_t, size_t> HmdLibrary::pageRange() const
{
    const size_t from = size_t(page_) * HmdFiles::kPerPage;
    return { from, std::min(now_.rows.size(), from + HmdFiles::kPerPage) };
}

// 裏のスレッドで読む（ネットワークのフォルダや、数の多いフォルダは時間がかかる）
HmdLibrary::Listing HmdLibrary::list(int tab, const QString& folder, const QString& current, const QStringList& recent, const QStringList& folders)
{
    Listing l;
    auto files = [&](const QString& dir) {
        QStringList names = QDir(dir).entryList(PlayerController::videoPatterns(), QDir::Files, QDir::Unsorted);
        ImageSequence::sortByName(names);
        for (const QString& n : names) l.rows.push_back({ HmdFiles::File, dir + '/' + n, n });
    };
    if (tab == HmdFiles::Recent) {
        for (const QString& p : recent) if (const QFileInfo fi(p); fi.isFile()) l.rows.push_back({ HmdFiles::File, p, fi.fileName() });
        if (l.rows.empty()) l.note = tr("まだありません");
    } else if (tab == HmdFiles::Here) {
        if (current.isEmpty()) { l.note = tr("ファイルを開いていません"); return l; }
        const QString dir = QFileInfo(current).absolutePath();
        l.title = QDir::toNativeSeparators(dir);
        files(dir);
        if (l.rows.empty()) l.note = tr("動画がありません");
    } else if (folder.isEmpty()) {
        for (const QString& d : folders) {
            const QString name = QDir(d).dirName();
            l.rows.push_back({ HmdFiles::Folder, d, name.isEmpty() ? QDir::toNativeSeparators(d) : name });   // ドライブの一番上は名前が空
        }
        if (l.rows.empty()) l.note = tr("PC の「映像設定」→「モニター」で登録してください");
    } else {
        l.title = QDir::toNativeSeparators(folder);
        const bool top = std::any_of(folders.begin(), folders.end(), [&](const QString& d) { return samePath(d, folder); });
        l.rows.push_back({ HmdFiles::Up, top ? QString() : QFileInfo(folder).absolutePath(), tr("上へ") });
        QStringList dirs = QDir(folder).entryList(QDir::Dirs | QDir::NoDotAndDotDot, QDir::Unsorted);
        ImageSequence::sortByName(dirs);
        for (const QString& d : dirs) l.rows.push_back({ HmdFiles::Folder, folder + '/' + d, d });
        files(folder);
        if (l.rows.size() == 1) l.note = QDir(folder).exists() ? tr("動画がありません") : tr("フォルダが見つかりません");
    }
    return l;
}

void HmdLibrary::reload(bool toCurrent)
{
    loading_ = true;
    now_ = Listing();
    page_ = 0;
    ++serial_;
    publish();
    const quint64 id = ++asked_;
    folderPool_.start([this, id, toCurrent, tab = tab_, folder = folder_, current = current_, recent = g_AppSettings.recent_files, folders = g_AppSettings.hmd_folders] {
        if (stop_) return;
        Listing l = list(tab, folder, current, recent, folders);
        QMetaObject::invokeMethod(this, [this, id, toCurrent, l = std::move(l)] {
            if (id != asked_) return;   // その後に別の所を開いた
            loading_ = false;
            now_ = l;
            if (toCurrent && tab_ == HmdFiles::Here)
                for (size_t i = 0; i < now_.rows.size(); ++i) if (samePath(now_.rows[i].path, current_)) { page_ = int(i) / HmdFiles::kPerPage; break; }
            ++serial_;
            publish();
        }, Qt::QueuedConnection);
    });
}

void HmdLibrary::publish()
{
    HmdFiles f;
    f.serial = serial_;
    f.tab = tab_;
    f.page = page_;
    f.pages = pages();
    f.title = now_.title;
    f.note = loading_ ? tr("読み込み中…") : now_.note;
    const auto [from, to] = pageRange();
    for (size_t i = from; i < to; ++i) {
        const Row& row = now_.rows[i];
        HmdFiles::Entry e;
        e.kind = row.kind;
        e.name = row.name;
        if (row.kind == HmdFiles::File) {
            e.current = samePath(row.path, current_);
            const auto it = thumbs_.constFind(row.path);
            e.waiting = it == thumbs_.constEnd();
            if (!e.waiting) e.thumb = *it;
        }
        f.entries.push_back(std::move(e));
    }
    emit filesChanged(f);
    nextThumb();
}

void HmdLibrary::nextThumb()
{
    if (making_ || loading_) return;
    const auto [from, to] = pageRange();
    for (size_t i = from; i < to; ++i) {
        const Row& row = now_.rows[i];
        if (row.kind != HmdFiles::File || thumbs_.contains(row.path)) continue;
        making_ = true;
        thumbPool_.start([this, path = row.path] {
            static bool trimmed = false;   // このスレッドだけが触る（1 本）
            if (!trimmed) { trimmed = true; trimThumbs(); }
            const QImage image = loadOrMake(path, stop_);
            QMetaObject::invokeMethod(this, [this, path, image] {
                making_ = false;
                if (thumbs_.size() >= kThumbsInMemory) thumbs_.clear();   // 消えた分は、出すときに PC に残したものから読む
                thumbs_.insert(path, image);
                publish();
            }, Qt::QueuedConnection);
        });
        return;
    }
}
