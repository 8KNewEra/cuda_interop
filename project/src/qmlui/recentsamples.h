#ifndef RECENTSAMPLES_H
#define RECENTSAMPLES_H

// ==============================================================
// RecentSamples（直近 N 個の測り値と、その百分位）
//   責任: 表示の計測（VideoEngine）が「直近の何枚の、上から何 % の値」を出すための入れ物。外れ値 1 回に引きずられず、
//   重さが変われば数十枚で追従する。決め方（何枚・何 %）は使う側が持つ
// ==============================================================

#include <algorithm>

template <int N>
class RecentSamples
{
public:
    void add(double v)
    {
        v_[pos_] = v;
        pos_ = (pos_ + 1) % N;
        if (count_ < N) ++count_;
    }
    void clear() { count_ = pos_ = 0; }
    int  count() const { return count_; }
    // 直近の値の百分位（p = 0..1。1 = 最大）。minCount 個そろうまでは -1
    double percentile(double p, int minCount) const
    {
        if (count_ < minCount || count_ == 0) return -1.0;
        double tmp[N];
        std::copy(v_, v_ + count_, tmp);
        const int k = std::clamp(int((count_ - 1) * p + 0.5), 0, count_ - 1);
        std::nth_element(tmp, tmp + k, tmp + count_);
        return tmp[k];
    }
    // 新しい方から k 個の最大。minCount 個そろうまでは -1
    double recentMax(int k, int minCount) const
    {
        if (count_ < minCount || count_ == 0) return -1.0;
        const int n = std::min(k, count_);
        double m = v_[(pos_ - 1 + N) % N];
        for (int i = 1; i < n; ++i) m = std::max(m, v_[(pos_ - 1 - i + 2 * N) % N]);
        return m;
    }

private:
    double v_[N] = {};
    int    count_ = 0, pos_ = 0;
};

#endif // RECENTSAMPLES_H
