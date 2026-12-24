#ifndef PRESENTTRACE_H
#define PRESENTTRACE_H

// ==============================================================
// PresentTrace（診断。RENDER_DEBUG=1 のときだけ render_present.csv に書く。GUI スレッド）
//   Present 1 回ごとに狙った vblank に出たかと、遅れたならどの段で越えたか（A 描き始め / B GPU の描画 / C 画面に入るまで）を書き、
//   5 秒ごとに内訳を返す。時刻は描画を起こした vblank から測り、締め切りはその次の vblank。基準（base_vb）は直近の最頻値。
//   列と分け方は docs/RENDER_CORE.md 9.1
// ==============================================================

#include "src/qmlui/present/dxgiswapchain.h"
#include "src/qmlui/diag/guiactivity.h"

#include <QtGlobal>
#include <QString>
#include <deque>
#include <memory>

class D3D11FrameSync;
class QFile;
class QTextStream;

class PresentTrace
{
public:
    PresentTrace();
    ~PresentTrace();

    bool enabled() const { return enabled_; }
    // 描画の GPU の時刻を読む先（PresentHost の D3D11FrameSync）
    void setFrameSync(D3D11FrameSync* s) { sync_ = s; }
    // canvas → バックバッファのコピーの GPU の時間を読む先（測るよう頼む。copy_gpu_ms の列）
    void setSwapChain(DxgiSwapChain* sc);

    // 描く前。tickVbNs = 拍の時刻、tickRecvNs = GUI が受けた時刻、tickPostNs = 送った時刻、
    //   gui = その間 GUI スレッドを塞いでいた処理、waitedSlot = 前の Present が画面に入るのを待ってから描いた
    void beginDraw(qint64 drawBeginNs, qint64 tickVbNs, qint64 tickRecvNs, qint64 tickPostNs,
                   const GuiActivity::Blame& gui, bool waitedSlot);
    // Qt Quick の sync（QML の変更をシーングラフへ写す）が終わった（描く CPU の時間のうち、どこが長いかを分ける）
    void noteSynced();
    // 描画のコマンドを出し終えた。drawValue = その描画の D3D11FrameSync の値（GPU の時刻を後で読む）
    void endDraw(quint64 drawValue);
    // Present が返った。presentId = DXGI の present の番号、newFrame = 新しい映像のコマを運んだ
    void presented(unsigned presentId, qint64 retNs, bool newFrame);
    // 描かずに終わった（Present できなかった）
    void abandon();
    // 表示の統計（合図のたびと Present の前）。画面に出た present を突き合わせ、時刻が揃った行を書く
    void noteStats(const DxgiSwapChain::Stats& s);

    // 5 秒ごとのログの 1 文（読んだら 0 に戻す）。無効なら空
    QString takeSummary();

private:
    static constexpr int kBaseWindow = 256;   // 遅れの基準を測る直近の映像のコマの数
    struct Rec {
        unsigned presentId = 0;
        bool     newFrame = false, waitedSlot = false, presentedOk = false;
        qint64   tickVbNs = 0, tickRecvNs = 0, beginNs = 0, submitNs = 0, retNs = 0;
        qint64   tickPostNs = 0, syncedNs = 0;
        int      uiFlushed = 0;            // この描画が写した UI の定期更新（GuiActivity::takeUi）
        GuiActivity::Blame gui;
        quint64  drawValue = 0;            // D3D11FrameSync の描画の値（GPU の時刻を読む）
        qint64   gpuStartNs = -1, gpuEndNs = -1;
        double   copyMs = -1;              // canvas → バックバッファのコピーの GPU の時間
        qint64   shownQpcNs = 0;           // 画面に出た vblank の時刻（0 = まだ分からない）
        unsigned shownVblank = 0;
    };
    void notePeriod(const DxgiSwapChain::Stats& s);
    void flushResolved();
    void write(const Rec& r);
    int  baseLate() const;          // 遅れの基準（直近の映像のコマの late_vb の最頻値。-1 = まだ無い）

    bool enabled_ = false;
    std::unique_ptr<QFile>       file_;
    std::unique_ptr<QTextStream> out_;
    int    lines_ = 0;

    D3D11FrameSync* sync_ = nullptr;
    DxgiSwapChain*  swapChain_ = nullptr;

    // 実際の vblank の格子（DXGI の表示の統計。番号と時刻の組から周期を測る）
    qint64   vbRefNs_ = 0;  unsigned vbRefIdx_ = 0;   // 基準にする vblank
    double   periodNs_ = 0;

    Rec              cur_;          // 描いている最中
    bool             drawing_ = false;
    std::deque<Rec>  waiting_;      // Present した。画面に出た時刻・GPU の時刻を待つ

    std::deque<int> recentLate_;    // 直近の映像のコマの late_vb（遅れの基準）
    // 5 秒ごとの集計（映像のコマだけ）
    int framesOk_ = 0, lateA_ = 0, lateAslot_ = 0, lateB_ = 0, lateC_ = 0;
    double copySumMs_ = 0, copyMaxMs_ = 0;   // canvas のコピーの GPU の時間（全部の present）
    int    copyN_ = 0;
};

#endif // PRESENTTRACE_H
