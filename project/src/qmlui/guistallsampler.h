#ifndef GUISTALLSAMPLER_H
#define GUISTALLSAMPLER_H

// ==============================================================
// GuiStallSampler（診断。Windows x64 だけ。ほかでは何もしない）
//
//   責任: GUI スレッドが塞がっている間、その呼び出し履歴（スタック）を別スレッドから一定間隔で取り、
//   多かったものをログに出す。GuiActivity の印の外（Qt の内部・ドライバの呼び出しなど）で塞がったときに、
//   どこで止まっていたかを知るため。
//
//   使い方: GUI スレッドで作る（作ったスレッドを測る）→ start() → GUI スレッドの定期の処理から beat()
//   → stop(label) で集計をログへ。beat() が kStallMs より来ないときだけ取る。
//
//   取り方: GUI スレッドを一瞬止めて（SuspendThread）レジスタを写し、止めたまま巻き戻してアドレスだけ集める
//   （RtlLookupFunctionEntry / RtlVirtualUnwind。メモリの確保をしない。止めたスレッドが持つロックを待たないため）。
//   再開してから、ログを出すときにモジュール名と関数名を引く（dbghelp。PDB があれば関数名、なければ公開名か位置）。
// ==============================================================

#include <QString>
#include <QtGlobal>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

class GuiStallSampler
{
public:
    GuiStallSampler();    // GUI スレッドで作る
    ~GuiStallSampler();
    GuiStallSampler(const GuiStallSampler&) = delete;
    GuiStallSampler& operator=(const GuiStallSampler&) = delete;

    void start();                         // 測り始める（GUI スレッド）
    void beat();                          // GUI スレッドが動いている印（GUI スレッド）
    void stop(const QString& label);      // 測り終える。集計は別スレッドでログへ（GUI スレッド）

private:
    static constexpr int    kMaxFrames  = 40;
    static constexpr qint64 kStallNs    = 30'000'000;   // beat がこれより来なければ塞がっているとみなす
    static constexpr int    kIntervalMs = 10;           // 取る間隔

    struct Sample {
        quint32  session = 0;
        int      n = 0;
        uint64_t pc[kMaxFrames];
    };
    struct Report {
        QString label;
        quint32 session = 0;
    };

    void run();
    bool sampleOnce(Sample& s);
    void report(const Report& r);
    QString describe(uint64_t pc);

    void*     thread_ = nullptr;            // GUI スレッドのハンドル（HANDLE）
    uintptr_t stackLow_ = 0, stackHigh_ = 0; // GUI スレッドのスタックの範囲（巻き戻しで外を読まない）
    std::atomic<bool>    active_{false};
    std::atomic<qint64>  beatNs_{0};
    std::atomic<quint32> session_{0};
    bool symInit_ = false;                  // 名前を引く準備（取るスレッドだけが触る）

    std::mutex              mu_;
    std::condition_variable cv_;
    bool                    quit_ = false;
    std::vector<Report>     reports_;       // mu_ の中
    std::vector<Sample>     samples_;       // 取るスレッドだけが触る
    std::thread             worker_;
};

#endif // GUISTALLSAMPLER_H
