#ifndef SEQ_PREFETCH_H
#define SEQ_PREFETCH_H
// ==============================================================
// 連番画像を先回りして読み込み・デコードする作業スレッド（docs/DECODE_CORE.md 4.6）
//   画像は 1 枚ずつ独立しているので、作業スレッドがそれぞれ自分のデコーダ（1 スレッド）を持ち、別々のコマを並行して
//   「ファイルを読む → デコードする」。デコードのスレッドは take(i) でコマ i を受け取って GPU へ上げるだけになる。
//   FFmpeg のフレーム並列に対応していないデコーダ（DPX など）も並行し、読み込みもデコードと重なる。
//   ・take(i) のたびに先読みの範囲を i から window コマへ（i が 1 つ前から続けば後ろ向き = 逆再生）。範囲外の予約と結果は捨てる
//   ・持つコマは window まで（ページ固定メモリの上限から seqdecode が決める）
//   ・各デコーダはスライス並列（1 コマの中を分ける。持つコマが増えない）で threadsPerWorker スレッド。
//     8K の EXR は 1 コマ 398MB で作業スレッドが 3 本しか立たず、1 スレッドのデコーダでは前（フレーム並列 7〜16）より遅かった（2026-12-18）。
//     スライス並列に対応していないデコーダ（DPX・PNG）は 1 スレッド（作業スレッドの数で並ぶ）
//   ・GPU でデコードする連番（openGpu。gpuimg。形式は docs/DECODE_CORE.md 4.6.2）: 作業スレッドはファイルをページ固定メモリへ読み、
//     自分の gpuimg のデコーダと CUDA ストリームで GPU のコマ置き場（slot）へデコードする。take はコマの代わりに slot の番号を返し、
//     受け取った側はそのまま GUI へ送り、何コマか後に releaseSlot で返す。次に書く作業スレッドは GUI が読み終えた印（slotReadEvent）を GPU の上で待つ。何枚かが同時に GPU で流れるので速い
//     （8K の ZIP float: 1 枚 42ms、8 枚同時で 1 枚あたり 9.6ms。2026-12-20、RTX 4080）
//   ・2 段（Split。PNG）: 展開（CPU）は GPU のメモリを持たずに進め、終わってから コマ置き場と作業領域を借りて GPU の分だけする。
//     GPU に置くのは近い gate コマまで。前は展開の間も両方を押さえていて、16K（1 コマ 805MB）では VRAM を 11GB 使いながら
//     作業スレッドが 2 本しか立たず 6.8fps だった（2026-12-23）
// ==============================================================
#include <QString>
#include <atomic>
#include <climits>
#include <condition_variable>
#include <deque>
#include <map>
#include <mutex>
#include <set>
#include <thread>
#include <vector>
#include "src/videoprocess/seq/image_files.h"

struct AVCodec;
struct AVCodecContext;
struct AVCodecParameters;
struct AVFrame;
class PinnedFramePool;
typedef struct gpuimg_decoder_t* gpuimg_decoder;
typedef struct CUstream_st* cudaStream_t;
typedef struct CUevent_st* cudaEvent_t;

class SeqPrefetch
{
public:
    SeqPrefetch() = default;
    ~SeqPrefetch() { close(); }
    SeqPrefetch(const SeqPrefetch&) = delete;
    SeqPrefetch& operator=(const SeqPrefetch&) = delete;

    // 作業スレッドを workers 本立てる（デコーダは par・dec から作り、コマの置き場は pool）。失敗したら false と理由
    bool open(const ImageSequence& seq, const AVCodecParameters* par, const AVCodec* dec, PinnedFramePool* pool,
              int device, int workers, int window, int threadsPerWorker, QString* why);
    // GPU でデコードする（gpuimg）。作業スレッド workers 本・先読み window コマ・GPU のコマ置き場 nSlots 個（1 個 slotBytes。
    //   行は rowBytes）を device に確保する。どの画像も width × height・同じ形式（layout・sample）であること（違う画像は飛ばす）
    //   split.gate > 0 なら 2 段: GPU の作業領域 split.count 個（1 個 split.bytes）を作業スレッドの間で貸し借りする
    struct Split { int gate = 0; int count = 0; size_t bytes = 0; };
    bool openGpu(const ImageSequence& seq, int device, int workers, int window, int nSlots, size_t rowBytes,
                 int width, int height, int layout, int sample, const Split& split, QString* why);
    // 作業スレッドを止めて片付ける（何度呼んでもよい）
    void close();
    // 作業スレッドのコアの割り当て（open / openGpu の前に）。pThreads 本目までを P コア、残りを E コア（cpu_cores.h）。
    //   -1 = 割り当てない（Windows に任せる）
    void setCoreSplit(int pThreads) { coreSplit_ = pThreads; }

    enum class Got { Frame, Skip, Fatal, Stopped };
    // コマ i を out へ移す（できるまで待つ）。Skip = その画像はデコードできない（why）、Fatal = 読めない（続けられない）、
    // Stopped = stop が立った・閉じた。GPU の連番（openGpu）は out の代わりに *slot へコマ置き場の番号（使い終えたら releaseSlot）
    Got take(int i, AVFrame* out, int* slot, QString* why, const std::atomic<bool>& stop);
    // 再生範囲（コマ番号 first..last）。先読みは範囲の終わりで先頭へ回り込む（繰り返し再生。逆再生は終わりへ）
    void setRange(int first, int last);

    // GPU のコマ置き場（openGpu）
    bool gpu() const { return gpu_; }
    const uint8_t* slotPtr(int s) const { return slots_[size_t(s)]; }
    size_t slotPitch() const { return slotPitch_; }
    void releaseSlot(int s);
    // コマ置き場 s を GUI が読み終えた印（VideoFrame::consumed に付ける。GUI が変換の後に記録する）。
    //   この置き場に次に書く作業スレッドは、これを GPU の上で待つ
    cudaEvent_t slotReadEvent(int s) const { return slotRead_[size_t(s)]; }

    int workers() const { return int(threads_.size()); }
    int sliceThreads() const { return ctxs_.empty() ? 0 : sliceThreads_; }
    int window()  const { return window_; }

private:
    struct Result { AVFrame* frame = nullptr; int slot = -1; bool fatal = false; QString why; };
    void worker(AVCodecContext* ctx, int k);
    void bindWorker(int k) const;   // k 本目の作業スレッドを P / E コアへ（setCoreSplit）
    Result decode_one(AVCodecContext* ctx, int i);
    // 先読みの範囲を i から決め直す（mu_ を持って呼ぶ）。taken = i は受け取り済み（i 自身は予約し直さない）
    void schedule(int i, bool taken = false);
    void drop(Result& r);   // 結果を捨てる（コマ・コマ置き場を返す）。mu_ を持って呼ぶ

    // GPU の作業スレッド 1 本分（gpuimg のデコーダ・ストリーム・ファイルを読むページ固定メモリ）
    struct GpuWorker {
        gpuimg_decoder dec = nullptr;
        cudaStream_t   stream = nullptr;
        uint8_t*       host = nullptr;   // 2 段のときは普通のメモリ（GPU へ直接は送らない）
        size_t         hostCap = 0;
        size_t         offset = 0;       // 置き場の中で書き始める位置（EXR: データのある範囲が画像の一部だけのとき）
        bool           partial = false;  // 同じく。先に置き場を 0 で埋める
    };
    void workerGpu(int k);
    void workerSplit(int k);        // 2 段の作業スレッド
    void freeHost(GpuWorker& w);
    bool retire(GpuWorker& w, int i);   // 作業スレッドを 1 本減らす（ホストのメモリが足りないとき）
    // ファイルを w.host へ読み、大きさ・形式が最初の画像と同じか確かめる（EXR は seq.layer のレイヤー）。だめなら false と r.why
    bool load_file(GpuWorker& w, int i, size_t* size, Result& r);
    void waitSlotRead(GpuWorker& w, int slot);   // 置き場の前のコマを GUI が読み終えるのを、w のストリームに待たせる
    QString gpuError(int i) const;  // gpuimg の最後のエラーから知らせの文
    Result decode_one_gpu(GpuWorker& w, int i, int slot);

    ImageSequence seq_;
    int window_ = 1;
    int sliceThreads_ = 1;   // 実際に動いているスライス並列のスレッド数（対応していなければ 1）
    int lastTaken_ = -2;
    int lastStep_ = 1;
    int rangeFirst_ = 0, rangeLast_ = INT_MAX;   // mu_ で守る
    std::vector<std::thread>     threads_;
    int                          coreSplit_ = -1;
    std::vector<AVCodecContext*> ctxs_;
    PinnedFramePool* pool_ = nullptr;

    std::mutex mu_;
    std::condition_variable workCv_, doneCv_;
    bool stop_ = false;
    std::deque<int>       queue_;     // 予約（先頭から取る）
    std::set<int>         running_;   // 作業中
    std::map<int, Result> results_;   // できたもの

    // GPU の連番
    bool gpu_ = false;
    int  device_ = 0;
    int  width_ = 0, height_ = 0, layout_ = 0, sample_ = 0;
    std::vector<GpuWorker> gw_;
    std::vector<uint8_t*>  slots_;       // GPU のコマ置き場（device_ のメモリ）
    std::vector<cudaEvent_t> slotRead_;  // 置き場ごと。GUI が読み終えた印
    std::vector<int>       freeSlots_;   // 空いている slot（mu_ で守る）
    size_t slotPitch_ = 0, slotBytes_ = 0;
    // 2 段（どれも mu_ で守る。split_ は開いたら変わらない）
    Split                 split_;
    std::vector<uint8_t*> scratch_;       // GPU の作業領域
    std::vector<int>      freeScratch_;
    std::set<int>         want_, near_;   // 先読みの範囲と、そのうち GPU に置いてよい近い gate コマ
    bool                  warmed_ = false;   // 1 枚目ができた（それまで作業スレッドは 2 本だけ）
    int                   alive_ = 0;        // 動いている作業スレッド（ホストのメモリを取れなかったものは抜ける）
};

#endif // SEQ_PREFETCH_H
