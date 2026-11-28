#ifndef DRAWDONEWAITER_H
#define DRAWDONEWAITER_H

// ==============================================================
// DrawDoneWaiter（描画の終わりを待つ専用のスレッド）
//
//   責任: 渡された GL のフェンス（描画の終わり）を、自分のスレッドで GPU が通るまで待ち、通ったらすぐ done を出す。
//   GUI スレッドは待たない。VideoEngine が、拍で描いた vblank の描画を Present した後にフェンスを渡し、
//   done を受けて次のコマの処理（upload）を許す（vblankDrawIssued）。
//   以前は GUI スレッドのタイマーで 1ms ごとにフェンスを見ていて、知らせが描画の終わりから最大 1ms 遅れ、
//   その分 upload が遅れて出す sync に間に合わないコマがあった（240Hz・2 vblank ごとで 3 vblank かかったコマ 271 / 5330）。
//
//   フェンスは渡した時点でこのクラスのものになる（待ち終えたら・捨てるときに消す）。描画側は自分のフェンスを別に持つ。
//   GL の同期オブジェクトは共有コンテキストの間で共有されるので、自前のコンテキスト（engine と共有）で待って消せる。
//   張った側が glFlush 済みであること（しないとドライバに留まり、ここが永久に待つ）。
// ==============================================================

#include <QObject>
#include <QMutex>
#include <QWaitCondition>
#include <deque>

class QOpenGLContext;
class QOffscreenSurface;
class QThread;
typedef struct __GLsync* GLsync;

class DrawDoneWaiter : public QObject
{
    Q_OBJECT
public:
    explicit DrawDoneWaiter(QObject* parent = nullptr);
    ~DrawDoneWaiter() override;

    // GUI スレッドから。share と共有するコンテキストを作り、待つスレッドを始める。失敗したら false（呼ぶ側はタイマーで見る）
    bool start(QOpenGLContext* share);
    void stop();
    bool running() const { return thread_ != nullptr; }

    // フェンスを渡す（所有も渡す）。通ったら done(token)。渡した順に待つ
    void watch(GLsync fence, quint64 token);

signals:
    // フェンスが通った（待つスレッドから。受け手のスレッドへは Qt が届ける）。doneNs = 通ったのを見た時刻（mono_now_ns）
    void done(quint64 token, qint64 doneNs);

private:
    void run();   // 待つスレッド

    struct Item { GLsync fence; quint64 token; };
    QOpenGLContext*    ctx_ = nullptr;
    QOffscreenSurface* surface_ = nullptr;
    QThread*           thread_ = nullptr;
    QMutex             mutex_;
    QWaitCondition     cond_;
    std::deque<Item>   queue_;
    bool               stop_ = false;
};

#endif // DRAWDONEWAITER_H
