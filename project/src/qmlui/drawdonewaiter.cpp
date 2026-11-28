#include "src/qmlui/drawdonewaiter.h"
#include "src/main/__global__.h"

#include <QOpenGLContext>
#include <QOpenGLExtraFunctions>
#include <QOffscreenSurface>
#include <QThread>
#include <QDebug>

DrawDoneWaiter::DrawDoneWaiter(QObject* parent) : QObject(parent) {}

DrawDoneWaiter::~DrawDoneWaiter() { stop(); }

bool DrawDoneWaiter::start(QOpenGLContext* share)
{
    if (thread_) return true;
    if (!share) return false;
    // サーフェスは GUI スレッドで作る（Qt の決まり）。使うのは待つスレッド
    surface_ = new QOffscreenSurface;
    surface_->setFormat(share->format());
    surface_->create();
    ctx_ = new QOpenGLContext;
    ctx_->setFormat(share->format());
    ctx_->setShareContext(share);
    if (!surface_->isValid() || !ctx_->create() || !QOpenGLContext::areSharing(ctx_, share)) {
        qWarning() << "[DrawDoneWaiter] 共有コンテキストを作れません（描画の終わりはタイマーで見る）";
        delete ctx_; ctx_ = nullptr;
        delete surface_; surface_ = nullptr;
        return false;
    }
    stop_ = false;
    thread_ = QThread::create([this] { run(); });
    thread_->setObjectName(QStringLiteral("DrawDoneWaiter"));
    ctx_->moveToThread(thread_);   // コンテキストは使うスレッドのものにする
    thread_->start(QThread::TimeCriticalPriority);   // 知らせの遅れがそのまま upload の遅れになる
    return true;
}

void DrawDoneWaiter::stop()
{
    if (!thread_) return;
    {
        QMutexLocker lock(&mutex_);
        stop_ = true;
        cond_.wakeAll();
    }
    thread_->wait();
    delete thread_; thread_ = nullptr;
    delete ctx_; ctx_ = nullptr;   // run が終わる前に doneCurrent 済み
    delete surface_; surface_ = nullptr;
    // 待たずに残ったフェンス: run が消している（stop_ で抜ける前に）
}

void DrawDoneWaiter::watch(GLsync fence, quint64 token)
{
    if (!fence) return;
    QMutexLocker lock(&mutex_);
    queue_.push_back({fence, token});
    cond_.wakeOne();
}

void DrawDoneWaiter::run()
{
    if (!ctx_->makeCurrent(surface_)) {
        qWarning() << "[DrawDoneWaiter] makeCurrent に失敗";
        return;   // watch されたフェンスは stop で残る（消せないが、描画側は自分のフェンスを別に持つので害はない）
    }
    QOpenGLExtraFunctions* f = ctx_->extraFunctions();
    // 待つ単位（ns）。stop を見るためだけの区切りで、知らせの遅れにはならない（フェンスが通れば即座に戻る）
    constexpr GLuint64 kSliceNs = 50000000;
    for (;;) {
        Item it{nullptr, 0};
        {
            QMutexLocker lock(&mutex_);
            while (queue_.empty() && !stop_) cond_.wait(&mutex_);
            if (stop_) break;
            it = queue_.front();
            queue_.pop_front();
        }
        bool passed = false;
        for (;;) {
            const GLenum st = f->glClientWaitSync(it.fence, 0, kSliceNs);
            if (st == GL_ALREADY_SIGNALED || st == GL_CONDITION_SATISFIED || st == GL_WAIT_FAILED) { passed = true; break; }
            QMutexLocker lock(&mutex_);
            if (stop_) break;
        }
        const qint64 doneNs = mono_now_ns();
        f->glDeleteSync(it.fence);
        if (!passed) break;
        emit done(it.token, doneNs);
    }
    {
        QMutexLocker lock(&mutex_);
        for (const Item& it : queue_) f->glDeleteSync(it.fence);
        queue_.clear();
    }
    ctx_->doneCurrent();
}
