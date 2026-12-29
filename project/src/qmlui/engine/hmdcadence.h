#ifndef HMDCADENCE_H
#define HMDCADENCE_H

// ==============================================================
// HMD の 1 コマに、動画のどのコマを出すか（docs/RENDER_CORE.md 10.4）
//   できあがっている一番新しいコマを出すと、できあがる時刻の数 ms の揺れで、同じコマを出す回数が 1・2 回から 0・3 回へ崩れ、動きが脈打って見える。
//   コマごとの「出すべき時刻」（表示のペースの理想の時刻。等間隔）と、HMD の拍の時刻（これも等間隔にならす）で選ぶ
//   計算だけ（GPU にも時計にも触らない）。HMD のスレッドだけが使う
// ==============================================================

#include <algorithm>
#include <cmath>
#include <cstdint>

// HMD の拍。ランタイムの知らせる表示の時刻の進みで数え、こちらの時計にゆっくり合わせる（起こされる時刻の揺れを通さない）
class HmdTick
{
public:
    void reset() { tick_ = 0; }
    // timeNs = 表示の時刻（ランタイムの時計）、periodNs = 1 周期、nowNs = 起こされた時刻（こちらの時計）
    int64_t add(int64_t timeNs, int64_t periodNs, int64_t nowNs)
    {
        const int64_t steps = periodNs > 0 && tick_ ? std::llround(double(timeNs - last_) / double(periodNs)) : 0;
        last_ = timeNs;
        const int64_t next = tick_ + steps * periodNs;
        tick_ = steps < 1 || steps > 20 || std::abs(nowNs - next) > 30'000'000 ? nowNs : next + (nowNs - next) / 64;
        return tick_;
    }
private:
    int64_t tick_ = 0, last_ = 0;
};

class HmdCadence
{
public:
    // コマを新しい順に n 個。at(i) = { 通し番号, 出すべき時刻（0 = すぐ）}、ready(i) = できあがっている
    //   shown = 前に出したコマの番号（これより前へは戻らない）。返り値は i（n > 0）
    template <class At, class Ready>
    int choose(int64_t tick, uint64_t shown, int n, At at, Ready ready)
    {
        if (tick <= 0 || at(0).due == 0) {   // 止まっている・リフレッシュより速い再生: できあがっている一番新しいもの（どれもまだなら、先にできる一番古いもの）
            int i = 0;
            while (i + 1 < n && at(i).serial > shown && !ready(i)) ++i;
            return i;
        }
        // 境目のすぐそばでは、わずかな揺れで行き来する。少しずらした所で粘る
        const auto edge = [&] {
            for (int i = 0; i < n; ++i) if (at(i).due && std::abs(tick + lead_ + shift_ - at(i).due) < kEdge) return true;
            return false;
        };
        if (edge()) shift_ = kShift - shift_;
        const int64_t t = tick + lead_ + shift_;
        int i = 0;
        while (i + 1 < n && at(i).serial > shown && at(i).due > t && at(i).due - t < kFar) ++i;
        bool missed = false;
        while (i + 1 < n && at(i).serial > shown && !ready(i)) { ++i; missed = true; }   // まだできていない: 1 つ前
        if (missed) {   // 早く出そうとしすぎている
            lead_ = std::max(lead_ - kStep, kLeadMin);
            calm_ = tick;
        } else if (tick - calm_ > kCalm) {
            lead_ = std::min(lead_ + kStep, kLeadMax);
            calm_ = tick;
        }
        return i;
    }
private:
    static constexpr int64_t kEdge = 300'000, kShift = 1'000'000, kStep = 1'000'000, kFar = 100'000'000, kCalm = 30'000'000'000;
    static constexpr int64_t kLeadMax = 8'000'000, kLeadMin = -20'000'000;
    int64_t lead_ = kLeadMax, shift_ = 0, calm_ = 0;   // HMD に見えるのは拍より後なので、その分だけ先のコマを出す
};

#endif // HMDCADENCE_H
