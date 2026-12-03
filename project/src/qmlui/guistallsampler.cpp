#include "src/qmlui/guistallsampler.h"
#include "src/main/__global__.h"   // mono_now_ns

#include <QDebug>
#include <QFileInfo>
#include <QStringList>
#include <algorithm>
#include <map>

#if defined(Q_OS_WIN) && (defined(_M_X64) || defined(__x86_64__))
#define GUI_STALL_SAMPLER_ENABLED 1
#include <windows.h>
#include <dbghelp.h>
#endif

GuiStallSampler::GuiStallSampler()
{
#ifdef GUI_STALL_SAMPLER_ENABLED
    thread_ = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, FALSE, GetCurrentThreadId());
    ULONG_PTR low = 0, high = 0;
    GetCurrentThreadStackLimits(&low, &high);
    stackLow_ = low;
    stackHigh_ = high;
    if (thread_) worker_ = std::thread([this] { run(); });
#endif
}

GuiStallSampler::~GuiStallSampler()
{
    {
        std::lock_guard<std::mutex> lk(mu_);
        quit_ = true;
    }
    cv_.notify_all();
    if (worker_.joinable()) worker_.join();
#ifdef GUI_STALL_SAMPLER_ENABLED
    if (thread_) CloseHandle(static_cast<HANDLE>(thread_));
#endif
}

void GuiStallSampler::start()
{
    if (!thread_) return;
    session_.fetch_add(1);
    beatNs_.store(mono_now_ns());
    active_.store(true);
    cv_.notify_all();
}

void GuiStallSampler::beat()
{
    beatNs_.store(mono_now_ns(), std::memory_order_relaxed);
}

void GuiStallSampler::stop(const QString& label)
{
    if (!thread_) return;
    active_.store(false);
    {
        std::lock_guard<std::mutex> lk(mu_);
        reports_.push_back(Report{label, session_.load()});
    }
    cv_.notify_all();
}

void GuiStallSampler::run()
{
    for (;;) {
        std::vector<Report> todo;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait_for(lk, std::chrono::milliseconds(kIntervalMs),
                         [this] { return quit_ || !reports_.empty(); });
            if (quit_) return;
            todo.swap(reports_);
        }
        for (const Report& r : todo) report(r);
        if (!active_.load()) continue;
        if (mono_now_ns() - beatNs_.load(std::memory_order_relaxed) < kStallNs) continue;
        Sample s;
        s.session = session_.load();
        if (sampleOnce(s)) samples_.push_back(s);
    }
}

bool GuiStallSampler::sampleOnce(Sample& s)
{
#ifdef GUI_STALL_SAMPLER_ENABLED
    HANDLE h = static_cast<HANDLE>(thread_);
    if (SuspendThread(h) == DWORD(-1)) return false;
    // ---- ここから ResumeThread まで: メモリの確保・ロック・ログは使わない ----
    alignas(16) CONTEXT c{};
    c.ContextFlags = CONTEXT_FULL;
    if (GetThreadContext(h, &c)) {
        for (s.n = 0; s.n < kMaxFrames && c.Rip; ) {
            s.pc[s.n++] = c.Rip;
            DWORD64 imageBase = 0;
            PRUNTIME_FUNCTION f = RtlLookupFunctionEntry(c.Rip, &imageBase, nullptr);
            if (!f) {
                // 葉の関数（フレームを作らない）: 戻り先はスタックの先頭
                if (c.Rsp < stackLow_ || c.Rsp + 8 > stackHigh_) break;
                c.Rip = *reinterpret_cast<const DWORD64*>(c.Rsp);
                c.Rsp += 8;
            } else {
                PVOID handlerData = nullptr;
                DWORD64 establisher = 0;
                RtlVirtualUnwind(UNW_FLAG_NHANDLER, imageBase, c.Rip, f, &c, &handlerData, &establisher, nullptr);
            }
            if (c.Rsp < stackLow_ || c.Rsp >= stackHigh_) break;
        }
    }
    ResumeThread(h);
    return s.n > 0;
#else
    Q_UNUSED(s);
    return false;
#endif
}

// "Qt6Gui.dll!QWindow::requestUpdate+0x1a" など。名前が分からなければ "nvoglv64.dll+0x123456"
QString GuiStallSampler::describe(uint64_t pc)
{
#ifdef GUI_STALL_SAMPLER_ENABLED
    QString mod = "?";
    uint64_t base = 0;
    HMODULE hm = nullptr;
    if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           reinterpret_cast<LPCWSTR>(pc), &hm)) {
        wchar_t path[MAX_PATH] = {};
        GetModuleFileNameW(hm, path, MAX_PATH);
        mod = QFileInfo(QString::fromWCharArray(path)).fileName();
        base = reinterpret_cast<uint64_t>(hm);
    }
    // 名前は幅広の文字で受ける（SYMBOL_INFO は設定によって幅広にも狭くもなり、取り違えると 1 文字目しか出ない）
    alignas(SYMBOL_INFOW) char buf[sizeof(SYMBOL_INFOW) + 256 * sizeof(wchar_t)] = {};
    SYMBOL_INFOW* si = reinterpret_cast<SYMBOL_INFOW*>(buf);
    si->SizeOfStruct = sizeof(SYMBOL_INFOW);
    si->MaxNameLen = 255;
    DWORD64 disp = 0;
    if (symInit_ && SymFromAddrW(GetCurrentProcess(), pc, &disp, si))
        return QString("%1!%2+0x%3").arg(mod, QString::fromWCharArray(si->Name, int(si->NameLen))).arg(disp, 0, 16);
    return QString("%1+0x%2").arg(mod).arg(pc - base, 0, 16);
#else
    return QString::number(pc, 16);
#endif
}

void GuiStallSampler::report(const Report& r)
{
    std::vector<Sample> mine;
    for (const Sample& s : samples_)
        if (s.session == r.session) mine.push_back(s);
    samples_.erase(std::remove_if(samples_.begin(), samples_.end(),
                                  [&](const Sample& s) { return s.session <= r.session; }),
                   samples_.end());
    if (mine.empty()) {
        qDebug().noquote() << QString("[gui-stall] %1: GUI スレッドが %2 ms 以上塞がったことはなかった")
                                  .arg(r.label).arg(kStallNs / 1000000);
        return;
    }
#ifdef GUI_STALL_SAMPLER_ENABLED
    if (!symInit_) {
        SymSetOptions(SYMOPT_UNDNAME | SYMOPT_DEFERRED_LOADS | SYMOPT_FAIL_CRITICAL_ERRORS | SYMOPT_NO_PROMPTS);
        symInit_ = SymInitializeW(GetCurrentProcess(), nullptr, TRUE);
    } else {
        SymRefreshModuleList(GetCurrentProcess());
    }
#endif
    // 同じスタックをまとめて、多い順に 3 つ
    std::map<std::vector<uint64_t>, int> count;
    for (const Sample& s : mine) count[std::vector<uint64_t>(s.pc, s.pc + s.n)]++;
    std::vector<std::pair<int, std::vector<uint64_t>>> order;
    for (auto& [k, v] : count) order.push_back({v, k});
    std::sort(order.begin(), order.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

    QStringList lines;
    lines << QString("[gui-stall] %1: GUI スレッドが塞がっていた間のスタックを %2 回取った（%3 ms おき、%4 ms 以上 beat が来ないとき）。違うスタック %5 種類。多い順:")
                 .arg(r.label).arg(mine.size()).arg(kIntervalMs).arg(kStallNs / 1000000).arg(order.size());
    for (size_t i = 0; i < order.size() && i < 3; i++) {
        lines << QString("  (%1) %2 回").arg(i + 1).arg(order[i].first);
        const auto& st = order[i].second;
        for (size_t j = 0; j < st.size(); j++) lines << QString("    #%1 %2").arg(j).arg(describe(st[j]));
    }
    qDebug().noquote() << lines.join("\n");
}
