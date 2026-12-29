// ==============================================================
// HMD のファイル一覧の中身（QML の窓口: context property「hmdLibrary」。docs/RENDER_CORE.md 10.2）
//   今のフォルダ・最近開いたファイル・登録フォルダ。HMD のパネルには 1 ページ分だけ渡す（HmdFiles）
//   GUI スレッドのもの。フォルダを読むのと、サムネイルを作るのは裏のスレッド
// ==============================================================
#ifndef HMDLIBRARY_H
#define HMDLIBRARY_H

#include "src/qmlui/hmd/hmdpanel.h"

#include <QHash>
#include <QObject>
#include <QStringList>
#include <QThreadPool>
#include <atomic>
#include <utility>
#include <vector>

class HmdLibrary : public QObject
{
    Q_OBJECT
    Q_PROPERTY(QStringList folders READ folders NOTIFY foldersChanged)   // 登録フォルダ
public:
    explicit HmdLibrary(QObject* parent = nullptr);
    ~HmdLibrary() override;

    QStringList folders() const;
    Q_INVOKABLE void addFolder();             // フォルダを選ぶ画面を出す
    Q_INVOKABLE void removeFolder(int index);

    void noteOpened(const QString& path);     // 開けた動画。最近のファイルの先頭に入れる
    const QString& current() const { return current_; }

    // ---- HMD のパネルから ----
    void open();                              // 一覧を開いた
    void setTab(int tab);                     // HmdFiles::Tab
    void turnPage(int step);
    void pick(quint64 serial, int index);     // serial = 押したときに出ていた一覧。古ければ何もしない

signals:
    void foldersChanged();
    void filesChanged(const HmdFiles& files);
    void fileChosen(const QString& path);

private:
    struct Row { HmdFiles::Kind kind; QString path, name; };
    struct Listing { std::vector<Row> rows; QString title, note; };
    static Listing list(int tab, const QString& folder, const QString& current, const QStringList& recent, const QStringList& folders);
    void reload(bool toCurrent);              // 今のタブを読み直す
    void publish();                           // 今のページをパネルへ
    void nextThumb();                         // 今のページの、まだ無いサムネイルを 1 つ作り始める
    int  pages() const;
    std::pair<size_t, size_t> pageRange() const;   // 今のページの行（始め、終わりの次）

    int     tab_ = HmdFiles::Here;
    QString folder_;                          // 登録フォルダの中で開いている所（空 = 登録フォルダの一覧）
    QString current_;
    Listing now_;
    int     page_ = 0;
    quint64 serial_ = 0;                      // 並びが変わるたびに増える
    quint64 asked_ = 0;                       // 最後に頼んだ読み直し
    bool    loading_ = false;
    QHash<QString, QImage> thumbs_;           // パス → 絵（空の絵 = 作れなかった）
    bool    making_ = false;
    std::atomic<bool> stop_{false};
    QThreadPool folderPool_, thumbPool_;      // どちらも 1 本
};

#endif // HMDLIBRARY_H
