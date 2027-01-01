// ==============================================================
// HMD の操作パネルの絵と当たり判定（OpenXR も D3D も知らない。docs/RENDER_CORE.md 10.1）
//   HmdOutput のスレッドから使う。QPainter で QImage に描き、変わったときだけ描き直す
//   座標は絵の画素（左上が 0）
// ==============================================================
#ifndef HMDPANEL_H
#define HMDPANEL_H

#include <QImage>
#include <QPointF>
#include <QRectF>
#include <QString>
#include <vector>

// 再生の状態（GUI スレッドが作って渡す）
struct HmdPlayer
{
    QString name;                          // ファイル名。空 = 開いていない
    QString audio;                         // 音の出力先
    bool    seekable = false;              // 動画・連番（1 枚の画像と書き出し中は false）
    bool    playing = false;
    bool    prev = false, next = false;    // 前・次の動画がある
    int     frame = 0, first = 0, last = 0;   // 今のコマと再生範囲
    double  fps = 0;                       // 素材の fps
    double  speed = 1;
    int     volume = 0;                    // 0..100
    int     vrProj = 0, vrStereo = 0;      // 選んだもの（PlayerController と同じ値）
    bool    vrView = false;                // 展開して見ている（スクリーンに映していない）

    bool operator==(const HmdPlayer& o) const
    {
        return name == o.name && audio == o.audio && seekable == o.seekable && playing == o.playing && prev == o.prev && next == o.next
            && frame == o.frame && first == o.first && last == o.last && fps == o.fps && speed == o.speed
            && volume == o.volume && vrProj == o.vrProj && vrStereo == o.vrStereo && vrView == o.vrView;
    }
};

// 警告・エラーの知らせ（PC の画面のダイアログと同じもの）。title が空 = 無い
struct HmdAlert
{
    bool    error = false;                 // 赤（そうでなければ橙）
    QString title, text;
};

// ファイル一覧の 1 ページ分（HmdLibrary が作って渡す）
struct HmdFiles
{
    enum Tab  { Here = 0, Recent, Folders, kTabs };   // 今のフォルダ、最近開いたファイル、登録フォルダ
    enum Kind { File, Folder, Up };
    static constexpr int kPerPage = 8;
    struct Entry
    {
        Kind    kind = File;
        QString name;
        QImage  thumb;             // 空 = 作っている途中（waiting）か、作れなかった
        bool    waiting = false;
        bool    current = false;   // 今開いている
    };
    quint64 serial = 0;            // 並びが変わるたびに増える
    int     tab = Here, page = 0, pages = 1;
    QString title, note;           // 開いている所、空のときに出す文
    std::vector<Entry> entries;    // kPerPage まで
};

class HmdPanel
{
public:
    static constexpr int kW = 1200, kH = 370, kTall = 640, kTallest = 726;   // ファイル一覧と、設定を開いたときの高さ（下に伸びる）
    static constexpr float kScreenMin = 1.0f, kScreenMax = 10.0f;   // スクリーンの幅（m）
    static constexpr float kDistMin = 1.5f, kDistMax = 8.0f;        //   距離（m）。パネル（1.3 m）より遠く
    static constexpr int kThumbW = 260, kThumbH = 146;              // 一覧の絵
    enum Item {
        None, AlertOk, Prev, Back, Play, Forward, Next, Audio, Setting, Files, Slower, Normal, Faster, Seek,   // Normal = 1 倍に戻す
        Volume, Vr0, VrLast = Vr0 + 9, Stereo0, Stereo1, Stereo2, Stereo3, Smaller, Larger, Nearer, Farther, Recenter, Quit,   // 設定の中
        Return, Tab0, Tab1, Tab2, PageBack, PageNext, File0, FileLast = File0 + HmdFiles::kPerPage - 1   // ファイル一覧の中
    };
    struct Action { Item item = None; int value = 0; double speed = 1; };   // value: Seek の行き先のコマ、Volume の音量、File0 の何番目か。speed: Slower / Normal / Faster の行き先

    void setPlayer(const HmdPlayer& p) { player_ = p; }
    // 1 秒ごとの速さ。video は HMD に出た動画の新しいコマ（負 = 出さない）。slow = 間に合っていない
    void setRate(int hmd, bool hmdSlow, int video, bool videoSlow);

    void setScreen(float width, float dist) { screenW_ = int(width * 10 + 0.5f); screenD_ = int(dist * 10 + 0.5f); }   // スクリーンの幅と距離（m）
    int  height() const { return alerting() ? alertH_ : files_ ? kTall : setting_ ? kTallest : kH; }
    bool setting() const { return setting_; }
    bool files() const { return files_; }         // ファイル一覧を出している
    bool hasVideo() const { return !player_.name.isEmpty(); }
    void setFiles(const HmdFiles& f) { list_ = f; ++listRev_; }
    void setAlert(const HmdAlert& a);             // 出している間は、ほかのものの代わりに知らせだけを出す
    bool alerting() const { return !alert_.title.isEmpty(); }
    int  alertRev() const { return alertRev_; }   // setAlert のたびに増える
    const HmdFiles& list() const { return list_; }
    Action openFiles() { files_ = true; return { Files }; }   // ファイル一覧に替える
    Action turnPage(int step) const { const Item i = step < 0 ? PageBack : PageNext; return { enabled(i) ? i : None }; }   // スティックで

    // レーザーの当たっている所。on = 板の上、down = トリガーを引いている、pressed = 今引いた
    //   つまみは、つかんでいる間は板の外でも動く。シークは離したとき、音量は動くたびに返す
    Action pointer(bool on, QPointF at, bool down, bool pressed, qint64 nowNs);
    bool   dragging() const { return drag_ != None; }
    void   release() { drag_ = hover_ = None; setting_ = files_ = false; quitUntil_ = 0; }   // 板を閉じた（知らせは残す）

    // 前に描いたときから見た目が変わっていれば描いて true（絵は kW × kTallest。height() より下は透明）。動きだけの描き直しは 0.1 秒に 1 回まで
    bool   paint(QImage& image, qint64 nowNs);

private:
    struct Look   // 絵に出るもの。これが同じなら描き直さない
    {
        HmdPlayer player;
        Item hover = None;
        int  knob = 0;             // つまみの位置（画素）
        int  second = 0;
        bool dragging = false;
        bool setting = false, quit = false, files = false;
        int  listRev = 0, alertRev = 0;
        bool alert = false;
        int  volume = 0, screenW = 0, screenD = 0;
        int  hmd = 0, video = -1;
        bool hmdSlow = false, videoSlow = false;
        bool operator==(const Look& o) const
        {
            return player == o.player && hover == o.hover && knob == o.knob && second == o.second && dragging == o.dragging
                && setting == o.setting && files == o.files && listRev == o.listRev && alertRev == o.alertRev && alert == o.alert && quit == o.quit && volume == o.volume && screenW == o.screenW && screenD == o.screenD
                && hmd == o.hmd && video == o.video && hmdSlow == o.hmdSlow && videoSlow == o.videoSlow;
        }
    };
    QRectF rect(Item item) const;
    bool   enabled(Item item) const;
    Item   hit(QPointF at) const;
    double nextSpeed(int step) const;   // 1 段速い・遅い速さ。もう無ければ今の速さ
    int    valueAt(Item slider, double x) const;
    int    shownFrame(qint64 nowNs) const;
    void   draw(QImage& image, const Look& k, int frame) const;
    void   drawSetting(class QPainter& p, const Look& k) const;
    void   drawFiles(class QPainter& p, const Look& k) const;
    void   drawAlert(class QPainter& p, const Look& k) const;

    HmdPlayer player_;
    Look   drawn_;
    qint64 drawnNs_ = 0;           // 0 = まだ描いていない
    Item   hover_ = None;
    Item   drag_ = None;           // つかんでいるつまみ（Seek / Volume）
    Item   held_ = None;           // 最後につかんだつまみと、その値
    int    heldValue_ = 0;
    qint64 holdUntil_ = 0;         // 離した直後は、player の値が追いつくまで離した所を出す
    bool   setting_ = false;       // 設定を開いている
    bool   files_ = false;         // ファイル一覧を出している
    HmdFiles list_;
    int    listRev_ = 0;
    HmdAlert alert_;
    int    alertRev_ = 0, alertH_ = kH, alertPx_ = 26;   // 板の高さと文字の大きさは、文の長さで決める
    qint64 quitUntil_ = 0;         // この時刻までにもう一度押すと終わる
    int    screenW_ = 26, screenD_ = 20;   // 0.1 m 単位
    int    hmd_ = 0, video_ = -1;
    bool   hmdSlow_ = false, videoSlow_ = false;
};

#endif // HMDPANEL_H
