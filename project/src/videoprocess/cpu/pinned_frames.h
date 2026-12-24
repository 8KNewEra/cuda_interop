#ifndef PINNED_FRAMES_H
#define PINNED_FRAMES_H
// ==============================================================
// デコーダの出力先をページ固定メモリにする（CPU デコード → GPU の転送を速くする。docs/DECODE_CORE.md 4.1）
//   FFmpeg の get_buffer2 を差し替え、コマの置き場を cudaHostAlloc したメモリの池から渡す。
//   普通のメモリからの cudaMemcpy2D は 3GB/s 前後（8K の float で 1 コマ 130ms）しか出ないが、ページ固定なら PCIe の速さまで出る。
//   ・パレット・hwaccel・ビットストリームの形式は FFmpeg の既定の確保に任せる
//   ・ページ固定の合計には上限（budget）。超えた分と確保に失敗した分は普通のメモリ（遅いだけで正しい）
//   ・池は形式・大きさが変わったら作り直す（古い池は渡したコマが全部返ってから消える）
// ==============================================================
#include <cstddef>
#include <cstdint>
#include <mutex>

struct AVCodecContext;
struct AVFrame;
struct AVBufferPool;
struct AVBufferRef;

class PinnedFramePool
{
public:
    PinnedFramePool() = default;
    ~PinnedFramePool();
    PinnedFramePool(const PinnedFramePool&) = delete;
    PinnedFramePool& operator=(const PinnedFramePool&) = delete;

    // ctx の get_buffer2 を差し替える（avcodec_open2 の前に呼ぶ）。device = cudaHostAlloc を呼ぶときの GPU
    void attach(AVCodecContext* ctx, int device);
    // 差し替えを戻す（デコーダを閉じる前。池はこの後も渡したコマが返るまで生きる）
    void detach(AVCodecContext* ctx);

    // ページ固定の合計の上限（物理メモリの 1/4 と 6GB の小さい方）
    static int64_t budgetBytes();
    // 展開だけ先に進める連番（SeqPrefetch の 2 段）が使ってよい量: 物理メモリの 1/8 と 16GB の小さい方（budgetBytes より小さくはしない）。
    //   16K の 8bit RGBA は 1 枚 805MB を作業スレッドの数だけ持つので、6GB では 7 本しか並ばない
    static int64_t prefetchBudgetBytes();

private:
    static int get_buffer2(AVCodecContext* s, AVFrame* f, int flags);
    static AVBufferRef* alloc(void* opaque, size_t size);
    static void free_pinned(void* opaque, uint8_t* data);
    bool ensure(AVCodecContext* s, const AVFrame* f);   // mu_ を持って呼ぶ
    void release_pools();

    std::mutex    mu_;
    int           device_ = 0;
    int           format_ = -1, width_ = 0, height_ = 0;
    AVBufferPool* pool_[4] = {};
    int           linesize_[4] = {};
};

#endif // PINNED_FRAMES_H
