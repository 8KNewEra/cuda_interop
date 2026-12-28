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

    bool operator==(const HmdPlayer& o) const
    {
        return name == o.name && audio == o.audio && seekable == o.seekable && playing == o.playing && prev == o.prev && next == o.next
            && frame == o.frame && first == o.first && last == o.last && fps == o.fps && speed == o.speed;
    }
};

class HmdPanel
{
public:
    static constexpr int kW = 1200, kH = 370;
    enum Item { None, Prev, Back, Play, Forward, Next, Audio, Seek };
    struct Action { Item item = None; int frame = 0; };   // frame は Seek の行き先

    void setPlayer(const HmdPlayer& p) { player_ = p; }
    // 1 秒ごとの速さ。video は HMD に出た動画の新しいコマ（負 = 出さない）。slow = 間に合っていない
    void setRate(int hmd, bool hmdSlow, int video, bool videoSlow);

    // レーザーの当たっている所。on = 板の上、down = トリガーを引いている、pressed = 今引いた
    //   シークのつまみは、つかんでいる間は板の外でも動き、離したときに Seek を返す
    Action pointer(bool on, QPointF at, bool down, bool pressed, qint64 nowNs);
    bool   dragging() const { return dragging_; }
    void   release() { dragging_ = false; hover_ = None; }   // 板を閉じた

    // 前に描いたときから見た目が変わっていれば描いて true。動きだけの描き直しは 0.1 秒に 1 回まで
    bool   paint(QImage& image, qint64 nowNs);

private:
    struct Look   // 絵に出るもの。これが同じなら描き直さない
    {
        HmdPlayer player;
        Item hover = None;
        int  knob = 0;             // つまみの位置（画素）
        int  second = 0;
        bool dragging = false;
        int  hmd = 0, video = -1;
        bool hmdSlow = false, videoSlow = false;
        bool operator==(const Look& o) const
        {
            return player == o.player && hover == o.hover && knob == o.knob && second == o.second && dragging == o.dragging
                && hmd == o.hmd && video == o.video && hmdSlow == o.hmdSlow && videoSlow == o.videoSlow;
        }
    };
    static QRectF rect(Item item);
    bool   enabled(Item item) const;
    Item   hit(QPointF at) const;
    int    frameAt(double x) const;
    int    shownFrame(qint64 nowNs) const;
    void   draw(QImage& image, const Look& k, int frame) const;

    HmdPlayer player_;
    Look   drawn_;
    qint64 drawnNs_ = 0;           // 0 = まだ描いていない
    Item   hover_ = None;
    bool   dragging_ = false;
    int    dragFrame_ = 0;
    qint64 holdUntil_ = 0;         // 離した直後は、再生の位置が追いつくまで離した所を出す
    int    hmd_ = 0, video_ = -1;
    bool   hmdSlow_ = false, videoSlow_ = false;
};

#endif // HMDPANEL_H
