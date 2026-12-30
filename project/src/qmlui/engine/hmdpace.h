#ifndef HMDPACE_H
#define HMDPACE_H

// ==============================================================
// HMD で見ている間、動画のコマをモニターと HMD のどちらの拍で作るか（docs/RENDER_CORE.md 10.3）
//   GPU や HMD の種類で決め打ちしない。始めるかは測った値（1 コマの仕事 ＋ HMD の描画）の見込みで、続けるかは結果（HMD の間に合わなかったコマと、
//   HMD に出た動画の新しいコマ）で決める。見込みでやめないのは、測った値が GPU の取り合いで膨らみ、間に合っているのに境目を行き来するため
//   計算だけ（時刻も外から渡す）。VideoEngine::chooseHmdClock が使う
// ==============================================================

#include <algorithm>
#include <cstdint>

class HmdPace
{
public:
    struct In
    {
        int64_t nowNs = 0;
        double  fps = 0;              // 再生の速さ（毎秒のコマ数。0 = 一時停止・シークなど）
        double  workNs = 0;           // 動画 1 コマの GPU の仕事（中央値。0 以下 = まだ測れていない）
        double  drawNs = 0;           // HMD の両目の描画（平均。同上）
        double  hmdNs = 0;            // HMD の 1 周期（0 = 見ていない）
        double  monitorNs = 0;        // モニターの 1 周期（0 = 分からない）
        int64_t frames = 0, late = 0, fresh = 0;   // HMD の描いたコマ、間に合わなかったコマ、動画の新しいコマ（通し）
    };

    bool on() const { return on_; }
    const char* why() const { return why_; }
    // ファイルを閉じた: 次の動画では、見送っている間でも決め直す
    void forget() { notBefore_ = 0; hold_ = kHoldMin; }

    bool decide(const In& in)
    {
        if (in.fps > 0 && in.fps != fps_) { fps_ = in.fps; forget(); }   // 速さか動画が変わった
        if (in.hmdNs <= 0 || in.monitorNs <= 0) return set(false, "HMD で見ていない", in);
        if (in.fps <= 0) { paused_ = true; return on_; }   // 一時停止・シークの間は変えない
        // モニターでは足りない（60 Hz で毎秒 90 コマなど）か、HMD に出る分より多く作ることになる（240 Hz で毎秒 120 コマなど）
        const bool useful = in.fps * in.monitorNs > 1.02e9 || in.fps * in.hmdNs > 0.98e9;
        if (!useful) return set(false, "モニターの拍で足りる", in);
        if (in.workNs <= 0 || in.drawNs <= 0) return on_;   // 測れるまで待つ
        const double load = (in.workNs + in.drawNs) / in.hmdNs;
        if (!on_) watchIdle(in);
        if (!on_) return in.nowNs >= notBefore_ && load < kEnter ? set(true, "収まる", in) : false;
        if (paused_) { paused_ = false; startCheck(in, true); }   // 止まっていた間の分は数えない
        if (load > kLeave) return giveUp("1 周期に収まらない", in);
        if (in.nowNs >= checkAt_) {
            const int64_t f = in.frames - frames0_, l = in.late - late0_;
            const double  sec = double(in.nowNs - since_) / 1e9, got = double(in.fresh - fresh0_) / sec;
            const bool settled = !settling_;
            startCheck(in, false);
            // どちらも、2 回続いたときだけやめる。
            // 間に合わないコマ: HMD を外すと、「見ていない」に変わるまでの約 1 秒にまとまって出る（次の確認より先に変わる）
            const bool behind = settled && f > 0 && double(l) > (kLate + idleLate_) * double(f + l);
            behind_ = behind ? behind_ + 1 : 0;
            if (behind_ >= 2) return giveUp("HMD の描画が間に合わない", in);
            // 新しいコマ: モニターの拍で作るより少なければ意味がない。ループや場面の切れ目でも一度は減る
            const bool fewer = settled && in.monitorNs > in.hmdNs && got < 0.95 * std::min(in.fps, 1e9 / in.monitorNs);
            fewer_ = fewer ? fewer_ + 1 : 0;
            if (fewer_ >= 2) return giveUp("新しいコマが増えない", in);
        }
        return on_;
    }

private:
    // 残りは、ランタイムの合成と揺れの分
    static constexpr double  kEnter = 0.95, kLeave = 1.30;   // （仕事 ＋ HMD の描画）÷ HMD の 1 周期
    static constexpr double  kLate = 0.10;                   // 間に合わないコマが、もともとの割合よりこれだけ多い状態が続いたらやめる
    static constexpr int64_t kCheck = 3'000'000'000, kHoldMin = 30'000'000'000, kHoldMax = 480'000'000'000;

    // モニターの拍の間の、間に合わないコマの割合。ほかのソフトの負荷などでもともと遅れていれば、こちらのせいにしない
    void watchIdle(const In& in)
    {
        if (in.nowNs < idleAt_) return;
        const int64_t f = in.frames - idleFrames_, l = in.late - idleLateN_;
        if (idleAt_ && f > 0 && l >= 0 && in.nowNs - idleAt_ < kCheck) idleLate_ = std::min(0.15, double(l) / double(f + l));
        idleAt_ = in.nowNs + kCheck;
        idleFrames_ = in.frames;
        idleLateN_ = in.late;
    }
    void startCheck(const In& in, bool settling)
    {
        settling_ = settling;   // 切り替えた直後の 3 秒は数えない
        checkAt_ = in.nowNs + kCheck;
        since_ = in.nowNs;
        frames0_ = in.frames;
        fresh0_ = in.fresh;
        late0_ = in.late;
    }
    bool set(bool on, const char* why, const In& in)
    {
        if (on != on_) { on_ = on; why_ = why; fewer_ = behind_ = 0; paused_ = false; if (on) startCheck(in, true); }
        return on_;
    }
    // やめて、しばらく見送る（繰り返すほど長く）
    bool giveUp(const char* why, const In& in)
    {
        notBefore_ = in.nowNs + hold_;
        hold_ = std::min(hold_ * 2, kHoldMax);
        return set(false, why, in);
    }

    bool    on_ = false, settling_ = false, paused_ = false;
    int     fewer_ = 0, behind_ = 0;   // 続けて当てはまった回数
    double  idleLate_ = 0;
    int64_t idleAt_ = 0, idleFrames_ = 0, idleLateN_ = 0;
    const char* why_ = "";
    double  fps_ = 0;
    int64_t notBefore_ = 0, hold_ = kHoldMin, checkAt_ = 0, since_ = 0, frames0_ = 0, late0_ = 0, fresh0_ = 0;
};

#endif // HMDPACE_H
