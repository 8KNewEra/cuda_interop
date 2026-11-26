#include "src/qmlui/presenttimeline.h"

namespace {
constexpr size_t kMaxWaiting = 16;   // 統計が来ないまま溜まったら古い方から捨てる（比べは切る）
}

void PresentTimeline::noteStats(const DxgiSwapChain::Stats& s)
{
    statsValid_ = s.valid && s.shownPresent != 0;
    if (!statsValid_) return;
    if (s.shownPresent == latestShown_) return;   // 同じ present: 最初に見た vblank のまま
    if (latestShown_ != 0 && s.shownPresent == latestShown_ + 1) {
        ++pairs_;
        if (int(s.shownVblank - latestVblank_) >= 2) ++held_;
    }
    latestVblank_ = s.shownVblank;
    shown_[shownPos_] = {s.shownPresent, s.shownVblank};
    shownPos_ = (shownPos_ + 1) % kShown;
    if (shownCount_ < kShown) ++shownCount_;
    latestShown_ = s.shownPresent;
}

void PresentTimeline::addFrame(unsigned presentId, quint64 entryGen)
{
    if (presentId == 0 || entryGen == 0) { resetChain(); return; }   // 表示のペースの外のコマとは比べない
    waiting_.push_back({presentId, entryGen});
    while (waiting_.size() > kMaxWaiting) {
        waiting_.pop_front();
        prev_.valid = false;
    }
}

int PresentTimeline::resolve()
{
    int late = 0;
    while (!waiting_.empty()) {
        const Frame f = waiting_.front();
        if (int(f.present - latestShown_) > 0) break;   // まだ画面に出たと分かっていない
        waiting_.pop_front();
        unsigned vb = 0;
        if (!lookupShown(f.present, vb)) { prev_.valid = false; continue; }   // その present の vblank は控えられなかった
        if (prev_.valid) {
            const long long actual  = int(vb - prev_.vblank);
            const long long planned = qint64(f.gen) - qint64(prev_.gen);   // sync の差 = Present の差（拍の間）
            if (actual > planned) ++late;
        }
        prev_ = {true, vb, f.gen};
    }
    return late;
}

void PresentTimeline::resetChain()
{
    waiting_.clear();
    prev_.valid = false;
}

bool PresentTimeline::lookupShown(unsigned presentId, unsigned& vblank) const
{
    for (int i = 0; i < shownCount_; ++i) {
        if (shown_[i].present == presentId) { vblank = shown_[i].vblank; return true; }
    }
    return false;
}
