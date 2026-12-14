#ifndef PROCSNAPSHOT_H
#define PROCSNAPSHOT_H

// ==============================================================
// 処理パスの値の版（3-3。docs/IMG_PROCESS_CORE.md 5.6）
//   設定が変わるたびに ProcParams を丸ごと写した「版」を作り、どのスレッドからでも今の版を取れるようにする。
//   版は作った後は変えない（shared_ptr<const>）ので、1 コマの処理を GPU ごとに分けても、
//   そのコマに付けた版を全員が使えば、スライダーを動かしている最中でも 1 コマの中で設定が混ざらない。
//   - 作るのは GUI スレッド（VideoEngine が設定・係数の変更を見て publish）
//   - デコーダは送り出すコマに今の版を付ける（VideoFrame::proc。別の GPU で処理するときはこの版を使う）
// ==============================================================

#include "src/imageprocess/procparams.h"

#include <QtGlobal>
#include <atomic>
#include <memory>
#include <mutex>

struct ProcSnapshot
{
    quint64    version = 0;   // 1 から。publish のたびに増える
    ProcParams params;
};
using ProcSnapshotPtr = std::shared_ptr<const ProcSnapshot>;

class ProcParamsHub
{
public:
    static ProcParamsHub& instance();

    // 新しい版を作って今の版にする（GUI スレッド）。作った版を返す
    ProcSnapshotPtr publish(const ProcParams& p);
    // 今の版（どのスレッドからでも。まだ 1 度も作っていなければ空）
    ProcSnapshotPtr current() const;

    // 補正前の画像（engine の全解像度の入力）が要るか（3-4b の 2 回目）。比較表示・スポイト・1 画素ずつ比べる（PROC_SPLIT=2）。
    //   GUI スレッドが書き（VideoEngine::syncNeedInput）、デコーダが読む。要らなければデコーダは
    //   各 GPU で処理したコマの NV12 / P010 を表示用 GPU へ送らない（VideoFrame::no_input）
    void setNeedInput(bool on) { needInput_.store(on); }
    bool needInput() const     { return needInput_.load(); }

private:
    std::atomic<bool> needInput_{true};
    mutable std::mutex m_;
    ProcSnapshotPtr cur_;
    quint64 next_ = 1;
};

#endif // PROCSNAPSHOT_H
