#include "src/qmlui/slotmaker.h"
#include "src/main/__global__.h"
#include "src/main/apicheck.h"

#include <QOpenGLContext>
#include <QOpenGLExtraFunctions>
#include <QOffscreenSurface>
#include <QThread>
#include <QDebug>
#include <algorithm>

#include <cuda_runtime.h>
#include <cuda_gl_interop.h>

SlotMaker::SlotMaker(QObject* parent) : QObject(parent)
{
    qRegisterMetaType<SlotMaker::Made>();
}

SlotMaker::~SlotMaker() { stop(); }

bool SlotMaker::start(QOpenGLContext* share, int cudaDevice)
{
    if (thread_) return true;
    if (!share) return false;
    surface_ = new QOffscreenSurface;   // GUI スレッドで作る（Qt の決まり）
    surface_->setFormat(share->format());
    surface_->create();
    ctx_ = new QOpenGLContext;
    ctx_->setFormat(share->format());
    ctx_->setShareContext(share);
    if (!surface_->isValid() || !ctx_->create() || !QOpenGLContext::areSharing(ctx_, share)) {
        qWarning() << "[SlotMaker] 共有コンテキストを作れません（組は GUI スレッドで作る）";
        delete ctx_; ctx_ = nullptr;
        delete surface_; surface_ = nullptr;
        return false;
    }
    cudaDevice_ = cudaDevice;
    stop_ = false;
    thread_ = QThread::create([this] { run(); });
    thread_->setObjectName(QStringLiteral("SlotMaker"));
    ctx_->moveToThread(thread_);
    thread_->start();
    return true;
}

void SlotMaker::stop()
{
    if (!thread_) return;
    {
        QMutexLocker lock(&mutex_);
        stop_ = true;
        // 作る仕事は捨てる。消す仕事は済ませてから抜ける（run）
        queue_.erase(std::remove_if(queue_.begin(), queue_.end(), [](const Job& j) { return j.del.empty(); }), queue_.end());
        cond_.wakeAll();
    }
    thread_->wait();   // 作っている途中の 1 組は作り終えてから抜ける（その分は made で渡る）
    delete thread_; thread_ = nullptr;
    delete ctx_; ctx_ = nullptr;
    delete surface_; surface_ = nullptr;
}

void SlotMaker::request(int n, int w, int h, bool rgba16)
{
    if (n <= 0) return;
    QMutexLocker lock(&mutex_);
    for (int i = 0; i < n; ++i) queue_.push_back({w, h, rgba16});
    cond_.wakeOne();
}

void SlotMaker::destroyTextures(const std::vector<unsigned>& tex, qint64 bytes)
{
    if (tex.empty()) return;
    QMutexLocker lock(&mutex_);
    Job j;
    j.del = tex;
    j.delBytes = bytes;
    queue_.push_back(std::move(j));
    cond_.wakeOne();
}

void SlotMaker::run()
{
    if (!ctx_->makeCurrent(surface_)) {
        qWarning() << "[SlotMaker] makeCurrent に失敗";
        return;
    }
    CUDA_OK(cudaSetDevice(cudaDevice_));   // 選べなければ下の登録が失敗する（その組は CUDA を使う機能だけ使えない）
    QOpenGLExtraFunctions* f = ctx_->extraFunctions();
    for (;;) {
        Job job{};
        {
            QMutexLocker lock(&mutex_);
            while (queue_.empty() && !stop_) cond_.wait(&mutex_);
            if (stop_ && queue_.empty()) break;   // 止めるときも、残った消す仕事は済ませる（stop が作る仕事は捨てている）
            job = queue_.front();
            queue_.pop_front();
        }
        if (!job.del.empty()) {
            const qint64 t0 = mono_now_ns();
            f->glDeleteTextures(GLsizei(job.del.size()), job.del.data());
            f->glFinish();   // GPU が手放すまで（受け手はこの後に空きメモリを数える）
            emit texturesDeleted(job.delBytes, int(job.del.size()), (mono_now_ns() - t0) / 1e6);
            continue;
        }
        Made m;
        m.w = job.w; m.h = job.h; m.rgba16 = job.rgba16;
        while (f->glGetError() != GL_NO_ERROR) {}
        auto makeTex = [&](unsigned& t) {
            f->glGenTextures(1, &t);
            f->glBindTexture(GL_TEXTURE_2D, t);
            // 入力テクスチャと同じ形式（8bit 経路 RGBA8 / 10bit 経路 RGBA16）
            f->glTexImage2D(GL_TEXTURE_2D, 0, job.rgba16 ? GL_RGBA16 : GL_RGBA8, job.w, job.h, 0, GL_RGBA,
                            job.rgba16 ? GL_UNSIGNED_SHORT : GL_UNSIGNED_BYTE, nullptr);
            f->glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            f->glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            // 端の外は端の画素を伸ばす（畳み込みのパスが反対側の端を混ぜない。CUDA 版と同じ扱い）
            f->glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            f->glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            f->glBindTexture(GL_TEXTURE_2D, 0);
        };
        makeTex(m.fboTex);
        makeTex(m.tempTex);
        if (f->glGetError() == GL_OUT_OF_MEMORY) {
            f->glDeleteTextures(1, &m.fboTex);
            f->glDeleteTextures(1, &m.tempTex);
            m.fboTex = m.tempTex = 0;
            emit made(m);   // ok = false
            continue;
        }
        f->glFinish();   // テクスチャの確保を終えてから登録する（CUDA の登録は GL の名前を見る）
        // 登録できなければその組は CUDA を使う機能（エンコード・スポイト・画像保存）だけ使えない（使う側が nullptr を見る）
        //   res は CUDA 版の処理パスが surface で書くので SurfaceLoadStore（NVENC・スポイトの読み出しもこの登録）
        if (!CUDA_OK(cudaGraphicsGLRegisterImage(&m.res, m.fboTex, GL_TEXTURE_2D, cudaGraphicsRegisterFlagsSurfaceLoadStore)))
            m.res = nullptr;
        if (!CUDA_OK(cudaGraphicsGLRegisterImage(&m.resShot, m.fboTex, GL_TEXTURE_2D, cudaGraphicsRegisterFlagsReadOnly)))
            m.resShot = nullptr;
        m.fence = f->glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
        f->glFlush();
        m.ok = true;
        emit made(m);
    }
    ctx_->doneCurrent();
}
