#ifndef AUDIO_SPEED_H
#define AUDIO_SPEED_H

#include <algorithm>
#include <cmath>

// 音を鳴らす速度を決める（audio_decode が計測のたびに呼ぶ。Qt も FFmpeg も使わない）
//   普段は設定の速度。映像が設定に届かない間は、測った速度（ならした値）。
//   どちらも、映像とのズレがたまったときだけ少し速く / 遅くして、なくなったら戻す。
//   速度を変えるたびにフィルタを作り直すので、変える回数は少ないほどよい。0.05 刻みに丸めると、境目の素材
//   （実際は 1.37 倍）で 1.35 と 1.40 を行き来する
class AudioSpeed
{
public:
    // ズレの許す幅に掛ける値。ズレは素材の秒で測るので、倍速では同じ秒数が短く聞こえる
    static double scale(double speed) { return std::clamp(speed, 1.0, 4.0); }

    // 設定を変えた・測り直す。first: 次の計測は 1 回で反映する
    void reset(bool first)
    {
        behind_ = fixing_ = wasFixing_ = false;
        first_  = first;
        votes_  = 0;
        slow_   = sum_ = 0.0;
    }

    // rate: 今の区間の実効速度、err: 音 − 映像（素材の秒。正 = 音が先）、errOk: err を測れたか、now: 今鳴らしている速度
    double next(double rate, double err, bool errOk, double setting, double now)
    {
        // 設定に届いているか。短い止まりでは変えない（ズレは下で直す）。変えるときは、続いた区間の平均から始める
        const double k = scale(now);
        const bool behind = rate < setting * (behind_ ? 0.98 : 0.95) || (errOk && err > 0.15 * k && rate < setting * 0.98);
        const bool jump   = behind_ && behind && std::fabs(rate - slow_) > slow_ * 0.12;
        if (behind != behind_ || jump) {
            sum_ += rate;
            if (++votes_ >= (first_ ? 1 : behind_ ? 2 : 3)) {
                behind_ = behind;
                slow_   = sum_ / votes_;
                votes_  = 0;
            }
        } else {
            votes_ = 0;
            if (behind_) slow_ += (rate - slow_) * 0.2;
        }
        if (votes_ == 0) sum_ = 0.0;
        first_ = false;

        const double base = behind_ ? std::min(slow_, setting) : setting;
        if (errOk) {
            if (std::fabs(err) > kFixStart * k) fixing_ = true;
            else if (std::fabs(err) < kFixEnd * k || (err > 0) == fixUp_) fixing_ = false;   // 直ったか、行きすぎた
            if (fixing_) fixUp_ = err < 0;
        }
        const double most = behind_ ? kFixMaxBehind : kFixMax;
        const double fix  = fixing_ && errOk ? std::clamp(-err / (behind_ ? 2.0 : 5.0), -base * most, base * most) : 0.0;
        const double want = std::max(0.05, base + fix);

        // 今のままでよいか: 直し始め・直し終わりと、もとの速度が離れたときだけ変える
        const bool edge = fixing_ != wasFixing_;
        if (fixing_ && !errOk) return now;
        wasFixing_ = fixing_;
        if (edge || std::fabs(want - now) > base * (behind_ ? kApart : 0.001 + (fixing_ ? most : 0.0))) return want;
        return now;
    }

private:
    static constexpr double kFixStart = 0.08;   // ズレがこれを超えたら直し始める（等速での秒。倍速では scale() 倍）
    static constexpr double kFixEnd   = 0.02;   // これより小さくなったら終わる
    static constexpr double kFixMax   = 0.03;   // 直すときの速度の変化の上限（割合）
    static constexpr double kFixMaxBehind = 0.12;   // 同（映像が設定に届かない間。素材によって速さが大きく揺れる）
    static constexpr double kApart    = 0.04;   // ならした実効速度と今の速度が、これ以上離れたら変える（割合）

    bool   behind_ = false, fixing_ = false, wasFixing_ = false, fixUp_ = false, first_ = false;
    int    votes_ = 0;
    double slow_ = 0.0, sum_ = 0.0;   // ならした実効速度、votes_ の間の合計
};

#endif // AUDIO_SPEED_H
