#include "src/qmlui/diag/guiactivity.h"
#include "src/main/__global__.h"
#include "src/main/renderdebug.h"

#include <algorithm>
#include <cstring>
#include <QStringList>

namespace {
struct Done { const char* name; qint64 startNs, endNs; int depth; };
constexpr int kRing = 256;
Done  g_ring[kRing];
int   g_pos = 0, g_count = 0;
int   g_depth = 0;                       // 今開いている印の数
constexpr int kMaxOpen = 16;
const char* g_openName[kMaxOpen];
qint64      g_openStart[kMaxOpen];
// 印ごとの回数・合計・最大（takeStats）
struct Stat { const char* name; int n; qint64 sumNs, maxNs; };
constexpr int kMaxStats = 32;
Stat g_stats[kMaxStats];
int  g_statCount = 0;
int  g_ui = 0;   // noteUi / takeUi

void addStat(const char* name, qint64 ns)
{
    for (int i = 0; i < g_statCount; ++i)
        if (g_stats[i].name == name || std::strcmp(g_stats[i].name, name) == 0) {
            Stat& s = g_stats[i];
            ++s.n; s.sumNs += ns; s.maxNs = std::max(s.maxNs, ns);
            return;
        }
    if (g_statCount < kMaxStats) g_stats[g_statCount++] = {name, 1, ns, ns};
}

double overlapMs(qint64 s, qint64 e, qint64 a, qint64 b)
{
    const qint64 lo = std::max(s, a), hi = std::min(e, b);
    return hi > lo ? (hi - lo) / 1e6 : 0.0;
}
}

GuiActivity::Scope::Scope(const char* name)
    : name_(RenderDebug::enabled() ? name : nullptr), startNs_(0), depth_(g_depth)
{
    if (!name_) return;   // 診断が切れているときは何も覚えない
    startNs_ = mono_now_ns();
    if (g_depth < kMaxOpen) { g_openName[g_depth] = name; g_openStart[g_depth] = startNs_; }
    ++g_depth;
}

GuiActivity::Scope::~Scope()
{
    if (!name_) return;
    --g_depth;
    const qint64 end = mono_now_ns();
    addStat(name_, end - startNs_);
    g_ring[g_pos] = {name_, startNs_, end, depth_};
    g_pos = (g_pos + 1) % kRing;
    if (g_count < kRing) ++g_count;
}

GuiActivity::Blame GuiActivity::blame(qint64 fromNs, qint64 toNs)
{
    Blame b;
    if (toNs <= fromNs) return b;
    // 外側の印（終わったもの ＋ 今開いているもの）
    struct Cand { const char* name; qint64 s, e; };
    Cand best{nullptr, 0, 0};
    double bestMs = 0, topSum = 0;
    auto consider = [&](const char* name, qint64 s, qint64 e) {
        const double ms = overlapMs(s, e, fromNs, toNs);
        if (ms <= 0) return;
        topSum += ms;
        if (ms > bestMs) { bestMs = ms; best = {name, s, e}; }
    };
    for (int i = 0; i < g_count; ++i) {
        const Done& d = g_ring[i];
        if (d.depth == 0) consider(d.name, d.startNs, d.endNs);
    }
    if (g_depth > 0 && kMaxOpen > 0) consider(g_openName[0], g_openStart[0], toNs);
    b.top = best.name;
    b.topMs = bestMs;
    b.otherMs = std::max(0.0, (toNs - fromNs) / 1e6 - topSum);
    if (!best.name) return b;
    // その中の 1 つ下の印
    const qint64 lo = std::max(best.s, fromNs), hi = std::min(best.e, toNs);
    for (int i = 0; i < g_count; ++i) {
        const Done& d = g_ring[i];
        if (d.depth != 1 || d.startNs < best.s || d.endNs > best.e) continue;
        const double ms = overlapMs(d.startNs, d.endNs, lo, hi);
        if (ms > b.childMs) { b.childMs = ms; b.child = d.name; }
    }
    return b;
}

QString GuiActivity::takeStats()
{
    QStringList parts;
    for (int i = 0; i < g_statCount; ++i) {
        const Stat& s = g_stats[i];
        if (s.n <= 0) continue;
        parts << QString("%1 %2 回 平均 %3 最大 %4ms").arg(s.name).arg(s.n)
                     .arg(s.sumNs / 1e6 / s.n, 0, 'f', 2).arg(s.maxNs / 1e6, 0, 'f', 2);
    }
    g_statCount = 0;
    return parts.join("・");
}

void GuiActivity::noteUi(int bits) { g_ui |= bits; }

int GuiActivity::takeUi()
{
    const int v = g_ui;
    g_ui = 0;
    return v;
}
