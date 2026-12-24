#ifndef PRESENTTIMELINE_H
#define PRESENTTIMELINE_H

// ==============================================================
// PresentTimeline（表示の実績。GUI スレッド）
//   映像のコマが予定の vblank に出たかを、DXGI の表示の統計（present の番号 → 画面に出た vblank の番号）で判定する。
//   noteStats: 統計を控える、addFrame: コマを初めて運んだ present と表に入った sync を登録、
//   resolve: 前のコマとの「vblank の差」と「sync の差」を比べ、大きければ表示側の遅れ。resetChain で比べる鎖を切る
// ==============================================================

#include "src/qmlui/present/dxgiswapchain.h"

#include <QtGlobal>
#include <deque>

class PresentTimeline
{
public:
    // 表示の統計を控える。同じ present が何度来ても最初に見た vblank を使う
    void noteStats(const DxgiSwapChain::Stats& s);
    // 新しい映像のコマを初めて運んだ present（presentId）と、そのコマが表に入った sync の回数（entryGen。0 = 比べない）
    void addFrame(unsigned presentId, quint64 entryGen);
    // 画面に出たと分かったコマを順に比べる。返り値 = 表示側で vblank に遅れたコマの数（今回新たに分かった分）
    int  resolve();
    // 診断（読んだら 0 に戻す）: 比べられたコマの数と、そのうち表示側で vblank に遅れた数
    void takeLateCount(int& compared, int& late) { compared = compared_; late = lateCount_; compared_ = lateCount_ = 0; }
    // 前のコマとの比べを切る（一時停止・シーク・拍の入り切りなど、予定の数え方が続かない所）
    void resetChain();

    bool hasStats() const { return statsValid_; }       // 最後の統計が取れたか（取れないなら遅れは数えられない）

private:
    bool lookupShown(unsigned presentId, unsigned& vblank) const;

    struct Shown { unsigned present = 0, vblank = 0; };
    static constexpr int kShown = 32;
    Shown    shown_[kShown];
    int      shownCount_ = 0, shownPos_ = 0;
    unsigned latestShown_ = 0;      // 画面に出たと分かっている一番新しい present
    int      compared_ = 0, lateCount_ = 0;   // 診断（takeLateCount）
    bool     statsValid_ = false;

    struct Frame { unsigned present = 0; quint64 gen = 0; };
    std::deque<Frame> waiting_;     // まだ画面に出たと分かっていないコマ

    struct Prev { bool valid = false; unsigned vblank = 0; quint64 gen = 0; };
    Prev prev_;                     // 最後に比べたコマ
};

#endif // PRESENTTIMELINE_H
