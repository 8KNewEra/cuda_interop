#ifndef SLOTMAKER_H
#define SLOTMAKER_H

// ==============================================================
// SlotMaker（処理済みのコマの組のテクスチャを作る専用のスレッド）
//
//   責任: 組 1 つ分のテクスチャ（fboTex / tempTex。16K で 1〜2 GB）を、engine と共有する自前の GL の文脈で作り、
//   fboTex を CUDA に登録して（2 つ。NVENC・ヒストグラム・スポイト用と画像保存用）、できたら made を出す。
//   FBO は文脈ごとのもの（共有されない）なので作らない。受け手（VideoEngine::onSlotMade）が自分の文脈で作る。
//   以前は GUI スレッドで作っていて、ファイルを開いた最初のコマの upload が 1 組 260〜510 ms × 組の数止まり、
//   8bit → 10bit のファイルを開いたとき 1.6 秒、GUI と表示が止まっていた（2026-11-30。最初のコマの upload の内訳のログ）。
//
//   できたテクスチャは made で渡した時点で受け手のもの。受け手は fence を自分の文脈で待ってから使う（glWaitSync）。
//   受け手が要らなくなったテクスチャ（描画がもう貼らないもの）を消すのもこのスレッド（destroyTextures）。
//   16K の組のテクスチャ（1〜2 GB）を消す GL の呼び出しはドライバのメモリの解放で 40〜70 ms 止まり、GUI スレッドで
//   消していた頃はファイルの切り替えで GUI スレッドが止まっていた（2026-12-03。GuiStallSampler のスタック）。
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
