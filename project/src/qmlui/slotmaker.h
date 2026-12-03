#ifndef SLOTMAKER_H
#define SLOTMAKER_H

// ==============================================================
// SlotMaker（組のテクスチャを作る・消す専用のスレッド。engine と共有する自前の GL の文脈）
//   作る: fboTex / tempTex を作って CUDA に登録し made を出す（FBO は文脈ごとなので受け手が作る。受け手は fence を待ってから使う）。
//   消す: 要らなくなったテクスチャを消す（destroyTextures。16K は 1 組 40〜70ms かかるので GUI スレッドでしない）。
//   経緯は docs/RENDER_CORE.md 6.1・6.3
// ==============================================================

#include <QObject>
#include <QMutex>
#include <QWaitCondition>
#include <deque>
#include <vector>

class QOpenGLContext;
class QOffscreenSurface;
class QThread;
struct cudaGraphicsResource;
typedef struct __GLsync* GLsync;

class SlotMaker : public QObject
{
    Q_OBJECT
public:
    struct Made {
        unsigned fboTex = 0, tempTex = 0;
        cudaGraphicsResource* res = nullptr;       // fboTex の登録（NVENC / ヒストグラム / スポイト）
        cudaGraphicsResource* resShot = nullptr;   // fboTex の登録（画像保存）
        int    w = 0, h = 0;
        bool   rgba16 = false;
        GLsync fence = nullptr;                    // 作り終えた（受け手が待つ）
        bool   ok = false;                         // false = 作れなかった（メモリ不足など。テクスチャは無い）
        double texMs = 0, regMs = 0;               // 診断: テクスチャを作る・CUDA に登録する時間
    };

    explicit SlotMaker(QObject* parent = nullptr);
    ~SlotMaker() override;

    // GUI スレッドから。share と共有するコンテキストを作り、スレッドを始める。cudaDevice = 登録に使う CUDA の GPU
    bool start(QOpenGLContext* share, int cudaDevice);
    void stop();
    bool running() const { return thread_ != nullptr; }

    // 組を n 個作って、1 つできるたびに made を出す（頼んだ順）
    void request(int n, int w, int h, bool rgba16);
    // テクスチャを消して GPU が手放すまで待ち（glFinish）、texturesDeleted を出す（頼んだ順。作る仕事と同じ列に並ぶ）。
    //   bytes は受け手の勘定用（そのまま返す）
    void destroyTextures(const std::vector<unsigned>& tex, qint64 bytes);

signals:
    void made(SlotMaker::Made m);   // 作るスレッドから（受け手のスレッドへは Qt が届ける）
    void texturesDeleted(qint64 bytes, int count, double ms);

private:
    void run();
    struct Job { int w = 0, h = 0; bool rgba16 = false; std::vector<unsigned> del; qint64 delBytes = 0; };
    QOpenGLContext*    ctx_ = nullptr;
    QOffscreenSurface* surface_ = nullptr;
    QThread*           thread_ = nullptr;
    int                cudaDevice_ = 0;
    QMutex             mutex_;
    QWaitCondition     cond_;
    std::deque<Job>    queue_;
    bool               stop_ = false;
};

Q_DECLARE_METATYPE(SlotMaker::Made)

#endif // SLOTMAKER_H
