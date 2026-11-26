#ifndef PRESENTTIMELINE_H
#define PRESENTTIMELINE_H

// ==============================================================
// PresentTimeline（自前の表示 PresentHost の、表示の実績。GUI スレッドだけで使う）
//
//   責任: 映像のコマが「予定どおりの vblank に出たか」を、DXGI の表示の統計（実際に画面に出た present と vblank の番号）で
//   判定すること。時計からの推測（swap の間隔・vblank の時計）は使わない。
//     ・noteStats: 表示の統計を受け取り、「present の番号 → 画面に出た vblank の番号」を控える（PresentHost が合図ごと・Present の前に呼ぶ）
//     ・addFrame: 新しい映像のコマを初めて運んだ present と、そのコマが実際に表に入った sync の回数を登録する（VideoEngine）
//     ・resolve: 画面に出たと分かったコマについて、前のコマとの「実際の vblank の差」と「表に入った sync の差」を比べる。
//       実際の方が大きい = 表に入ってから画面に出るまでの間に vblank を取りこぼした（表示側の遅れ: その vblank に Present が
//       間に合わなかった、または描かなかった）。
//       処理が sync に間に合わず表に入るのが遅れた分（処理側の遅れ）はここでは数えない（VideoEngine が sync の回数で直接分かる）
//
//   sync の差は「拍の間は vblank ごとに 1 回描く = sync 1 回」を前提にしている。拍を止めた・一時停止したなどで崩れる所は resetChain で切る
//
//   診断: 前後の present が両方控えられたとき、2 vblank 以上画面に残った present を数える（takeHeldPresents）
//
//   統計が取れない（画面合成の都合など）present はどの vblank に出たか分からないので、その前後は比べない（遅れとも数えない）
// ==============================================================

#include "src/qmlui/dxgiswapchain.h"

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
    // 診断（読んだら 0 に戻す）: 続けて控えられた present の組の数と、そのうち前の present が 2 vblank 以上画面に残った数
    void takeHeldPresents(int& pairs, int& held) { pairs = pairs_; held = held_; pairs_ = held_ = 0; }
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
    unsigned latestVblank_ = 0;     // その vblank
    int      pairs_ = 0, held_ = 0; // 診断（takeHeldPresents）
    bool     statsValid_ = false;

    struct Frame { unsigned present = 0; quint64 gen = 0; };
    std::deque<Frame> waiting_;     // まだ画面に出たと分かっていないコマ

    struct Prev { bool valid = false; unsigned vblank = 0; quint64 gen = 0; };
    Prev prev_;                     // 最後に比べたコマ
};

#endif // PRESENTTIMELINE_H
