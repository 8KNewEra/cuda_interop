#ifndef PRESENTTRACE_H
#define PRESENTTRACE_H

// ==============================================================
// PresentTrace（診断。RENDER_DEBUG=1 のときだけ render_present.csv に書く。PresentHost が GUI スレッドで使う）
//
//   責任: Present 1 回ごとに「狙った vblank に出たか」と、遅れたなら「どこで vblank を越えたか」を、
//   時刻の実測で 1 行ずつ CSV に書き、5 秒ごとに遅れた映像のコマの内訳を返す（PresentHost::logStats が出す）。
//
//   時刻はすべて「その描画を起こした vblank」から測る。締め切り = その次の vblank（ここまでに GPU の描画が終わっていれば、
//   その vblank で画面合成に拾われる）。画面に出るのは画面合成の分だけ後（ウィンドウ表示では締め切りの 1 vblank 後）なので、
//   遅れの基準（base_vb）は直近の映像のコマで一番多かった遅れとし、それより後に出たコマを「遅れた」とする
//   （一番早いものにすると、1 vblank ごとを試した短い間に画面合成を通らずに出たコマに引きずられた）:
//     実際の vblank の時刻と番号は DXGI の表示の統計（SyncQPCTime・SyncRefreshCount）から取る（VblankClock の時刻は
//     WaitForVBlank から戻った時刻なので、起きるまでの遅れ（tick_wake）として別に出す）
//   遅れた映像のコマを、締め切り（狙った vblank）を最初に越えた段で分ける:
//     A 描き始めが遅い: CPU が Present を返したのが締め切りの後（拍が GUI に届くまで・描く CPU の時間・前の Present の空き待ち）
//     B GPU の描画が遅い: Present は間に合ったが、描画が GPU で終わったのが締め切りの後（処理の後ろに並んだ等）
//     C 画面に入るまでが遅い: 描画も締め切り前に終わったのに、その vblank に出なかった（Present から画面に入るまで）
//   決め打ちの余裕は置かない（締め切りより前か後かだけで分ける）
// ==============================================================

#include "src/qmlui/dxgiswapchain.h"
#include "src/qmlui/guiactivity.h"

#include <QtGlobal>
#include <QString>
#include <deque>
#include <memory>

class QOpenGLContext;
class QFile;
class QTextStream;

class PresentTrace
{
public:
    PresentTrace();
    ~PresentTrace();

    bool enabled() const { return enabled_; }

    // 描く前（GL の文脈がカレント）。tickVbNs = この描画を起こした拍の時刻（VblankClock）、tickRecvNs = GUI がその拍を受けた時刻、
    //   tickPostNs = VblankClock がその拍を送った時刻、gui = 送ってから受けるまで GUI スレッドを塞いでいた処理（GuiActivity）、
    //   waitedSlot = 拍のときに前の Present がまだ画面に入っておらず、空くまで待ってから描いた
    void beginDraw(QOpenGLContext* ctx, qint64 drawBeginNs, qint64 tickVbNs, qint64 tickRecvNs, qint64 tickPostNs,
                   const GuiActivity::Blame& gui, bool waitedSlot);
    // Qt Quick の sync（QML の変更をシーングラフへ写す）が終わった（描く CPU の時間のうち、どこが長いかを分ける）
    void noteSynced();
    // 描画のコマンドを出し終えた（GL の文脈がカレント。glFlush の前）
    void endDraw(QOpenGLContext* ctx);
    // Present が返った。presentId = DXGI の present の番号、newFrame = 新しい映像のコマを運んだ
    void presented(unsigned presentId, qint64 retNs, bool newFrame);
    // 描かずに終わった（Present できなかった）
    void abandon(QOpenGLContext* ctx);
    // 表示の統計（合図のたびと Present の前）。画面に出た present を突き合わせ、時刻が揃った行を書く（GL の文脈がカレント）
    void noteStats(QOpenGLContext* ctx, const DxgiSwapChain::Stats& s);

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
        unsigned qs = 0, qe = 0;           // GL のタイムスタンプのクエリ（描画の始まり・終わり）
        qint64   gpuStartNs = -1, gpuEndNs = -1;
        qint64   shownQpcNs = 0;           // 画面に出た vblank の時刻（0 = まだ分からない）
        unsigned shownVblank = 0;
    };
    bool glInit(QOpenGLContext* ctx);
    unsigned stamp(QOpenGLContext* ctx);
    qint64 readStamp(QOpenGLContext* ctx, unsigned& q, bool& pending);
    void calibrate(QOpenGLContext* ctx);
    void notePeriod(const DxgiSwapChain::Stats& s);
    void flushResolved(QOpenGLContext* ctx);
    void write(const Rec& r);
    int  baseLate() const;          // 遅れの基準（直近の映像のコマの late_vb の最頻値。-1 = まだ無い）

    bool enabled_ = false;
    std::unique_ptr<QFile>       file_;
    std::unique_ptr<QTextStream> out_;
    qint64 t0Ns_ = 0;
    int    lines_ = 0;

    void*  pfnQueryCounter_ = nullptr;
    void*  pfnGetQueryUi64_ = nullptr;
    bool   glTried_ = false;
    qint64 gpuOffsetNs_ = 0, calibNs_ = 0;

    // 実際の vblank の格子（DXGI の表示の統計。番号と時刻の組から周期を測る）
    qint64   vbRefNs_ = 0;  unsigned vbRefIdx_ = 0;   // 基準にする vblank
    double   periodNs_ = 0;

    Rec              cur_;          // 描いている最中
    bool             drawing_ = false;
    std::deque<Rec>  waiting_;      // Present した。画面に出た時刻・GPU の時刻を待つ

    std::deque<int> recentLate_;    // 直近の映像のコマの late_vb（遅れの基準）
    // 5 秒ごとの集計（映像のコマだけ）
    int framesOk_ = 0, lateA_ = 0, lateAslot_ = 0, lateB_ = 0, lateC_ = 0;
};

#endif // PRESENTTRACE_H
