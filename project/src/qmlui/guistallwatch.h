#ifndef GUISTALLWATCH_H
#define GUISTALLWATCH_H

// ==============================================================
// GuiStallWatch（診断。RENDER_DEBUG=1 のときだけ動く。Windows・x64）
//   GUI スレッドがイベントループに戻らないまま kStallMs を越えたら、見張りのスレッドが GUI スレッドを一瞬止めて
//   呼び出し履歴（スタック）を取る。止まりが続く間は kSampleMs ごとに取り直し、止まりが終わったら同じ履歴をまとめて
//   render_stalls.txt に書く（関数名は PDB / エクスポートから。無ければ モジュール+オフセット）。
//   止まり = QAbstractEventDispatcher の awake（処理を始めた）から aboutToBlock（待ちに入る）まで。
//   時刻は mono_now_ns の時計（CSV の t_ms と同じ）。docs/RENDER_CORE.md 9
//
//   注意: 止めたスレッドの履歴をたどる間（RtlLookupFunctionEntry / RtlVirtualUnwind）に GUI スレッドが持つロックを
//   見張りが待つと固まりうる（JIT の動的な関数表など。このアプリでは使っていない）。診断のときだけ動かす
// ==============================================================

#include <QObject>
#include <QString>
#include <atomic>
#include <thread>

class QFile;

class GuiStallWatch : public QObject
{
public:
    GuiStallWatch();     // GUI スレッドで作る（そのスレッドを見張る）
    ~GuiStallWatch() override;

private:
    static constexpr int kStallMs   = 20;    // これを越えたら止まりとして履歴を取る
    static constexpr int kSampleMs  = 5;     // 止まりが続く間に取り直す間隔
    static constexpr int kMaxSamples = 40;   // 1 回の止まりで取る最大数
    static constexpr int kMaxFrames = 48;    // 1 つの履歴の深さ

    void watchLoop();

    void*                guiThread_ = nullptr;   // HANDLE
    std::atomic<qint64>  busySinceNs_{0};        // GUI スレッドが処理を始めた時刻（0 = 待っている）
    std::atomic<quint64> busySeq_{0};            // 処理を始めるたびに進める（止まりの区切り）
    std::atomic<bool>    stop_{false};
    std::thread          thread_;
    QFile*               file_ = nullptr;        // 見張りのスレッドだけが書く
};

#endif // GUISTALLWATCH_H
