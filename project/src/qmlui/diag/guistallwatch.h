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
//   止めている間はロックを待たない: 関数の表は止める前に DLL の .pdata から自前で作り、OS の表（RtlLookupFunctionEntry）は
//   引かない。OS の表はローダのロックを取るので、DLL の読み込み中に止めると見張りがロックを待ち、GUI スレッドも
//   再開されずにアプリが固まりうる（起動直後・終了時にときどき固まる原因と見ている）。表に無いコード（JIT など）に来たら履歴はそこで打ち切る
//   イベントループが終わったら（aboutToQuit）見張りをやめる。後片付けは止まりではなく、ローダのロックを取る処理が続くので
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

    // これがある間は見張らない（書き出し: GUI スレッドがエンコーダや GPU を待ちながら進めるので、毎コマ「止まり」になる）
    struct Pause {
        Pause()  { paused_.fetch_add(1); }
        ~Pause() { paused_.fetch_sub(1); }
        Pause(const Pause&) = delete;
        Pause& operator=(const Pause&) = delete;
    };

private:
    static constexpr int kStallMs   = 20;    // これを越えたら止まりとして履歴を取る
    static constexpr int kSampleMs  = 5;     // 止まりが続く間に取り直す間隔
    static constexpr int kMaxSamples = 40;   // 1 回の止まりで取る最大数
    static constexpr int kMaxFrames = 48;    // 1 つの履歴の深さ

    static inline std::atomic<int> paused_{0};

    void watchLoop();
    void stopWatching();   // aboutToQuit と破棄で呼ぶ

    void*                guiThread_ = nullptr;   // HANDLE
    std::atomic<qint64>  busySinceNs_{0};        // GUI スレッドが処理を始めた時刻（0 = 待っている）
    std::atomic<quint64> busySeq_{0};            // 処理を始めるたびに進める（止まりの区切り）
    std::atomic<bool>    stop_{false};
    std::thread          thread_;
    QFile*               file_ = nullptr;        // 見張りのスレッドだけが書く
};

#endif // GUISTALLWATCH_H
