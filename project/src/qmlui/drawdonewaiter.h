#ifndef DRAWDONEWAITER_H
#define DRAWDONEWAITER_H

// ==============================================================
// DrawDoneWaiter（描画の終わりを待つ専用のスレッド。DrawOrderFence が使えないときの予備）
//   渡された GL のフェンスが通ったらすぐ done を出す（GUI スレッドは待たない）。フェンスは渡した時点でこちらのもの。
//   張った側が glFlush 済みであること（しないと永久に待つ）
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
