#include "src/qmlui/guistallwatch.h"
#include "src/main/__global__.h"
#include "src/main/renderdebug.h"

#include <QAbstractEventDispatcher>
#include <QFile>
#include <QTextStream>
#include <QDebug>
#include <algorithm>
#include <map>
#include <vector>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dbghelp.h>
#pragma comment(lib, "dbghelp.lib")
#pragma comment(lib, "winmm.lib")

namespace {

using Stack = std::vector<DWORD64>;

// 止めたスレッドの履歴を frames へ（x64 の unwind 情報でたどる。止めている間に呼ぶのでヒープを使わない）。戻り値は段数
int walkSuspended(HANDLE th, DWORD64* frames, int maxFrames)
{
    CONTEXT ctx{};
    ctx.ContextFlags = CONTEXT_FULL;
    if (!GetThreadContext(th, &ctx)) return 0;
    int n = 0;
    while (n < maxFrames && ctx.Rip) {
        frames[n++] = ctx.Rip;
        DWORD64 imageBase = 0;
        PRUNTIME_FUNCTION fe = RtlLookupFunctionEntry(ctx.Rip, &imageBase, nullptr);
        if (!fe) {   // 葉の関数: 戻り先はスタックの先頭
            if (!ctx.Rsp) break;
            ctx.Rip = *reinterpret_cast<DWORD64*>(ctx.Rsp);
            ctx.Rsp += 8;
            continue;
        }
        PVOID handlerData = nullptr;
        DWORD64 establisher = 0;
        RtlVirtualUnwind(UNW_FLAG_NHANDLER, imageBase, ctx.Rip, fe, &ctx, &handlerData, &establisher, nullptr);
    }
    return n;
}

// アドレス → 「モジュール+0xオフセット」（dbghelp を使わない。PE のローダの表だけで分かる）
QString moduleOffset(DWORD64 addr)
{
    HMODULE m = nullptr;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            reinterpret_cast<LPCWSTR>(addr), &m) || !m)
        return QString::number(addr, 16);
    wchar_t path[MAX_PATH] = {};
    GetModuleFileNameW(m, path, MAX_PATH);
    QString name = QString::fromWCharArray(path);
    name = name.mid(name.lastIndexOf('\\') + 1);
    return QString("%1+0x%2").arg(name).arg(addr - DWORD64(reinterpret_cast<quintptr>(m)), 0, 16);
}

// アドレス → 「モジュール!関数+0xオフセット（ファイル:行）」。関数名が分からなければ モジュール+オフセット
QString symbolize(HANDLE proc, DWORD64 addr)
{
    QString mod;
    IMAGEHLP_MODULEW64 mi{};
    mi.SizeOfStruct = sizeof(mi);
    if (SymGetModuleInfoW64(proc, addr, &mi)) mod = QString::fromWCharArray(mi.ModuleName);
    else mod = QStringLiteral("?");

    alignas(SYMBOL_INFOW) char buf[sizeof(SYMBOL_INFOW) + 512 * sizeof(wchar_t)];
    auto* si = reinterpret_cast<SYMBOL_INFOW*>(buf);
    si->SizeOfStruct = sizeof(SYMBOL_INFOW);
    si->MaxNameLen = 512;
    DWORD64 disp = 0;
    QString s;
    if (SymFromAddrW(proc, addr, &disp, si))
        s = QString("%1!%2+0x%3").arg(mod, QString::fromWCharArray(si->Name, int(si->NameLen))).arg(disp, 0, 16);
    else
        s = moduleOffset(addr);

    IMAGEHLP_LINEW64 li{};
    li.SizeOfStruct = sizeof(li);
    DWORD ld = 0;
    if (SymGetLineFromAddrW64(proc, addr, &ld, &li))
        s += QString("（%1:%2）").arg(QString::fromWCharArray(li.FileName)).arg(li.LineNumber);
    return s;
}

} // namespace

GuiStallWatch::GuiStallWatch()
{
    if (!RenderDebug::enabled()) return;
    QAbstractEventDispatcher* d = QAbstractEventDispatcher::instance();
    HANDLE th = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, FALSE, GetCurrentThreadId());
    if (!d || !th) {
        qWarning() << "[stall] GUI スレッドを見張れない（イベントディスパッチャかスレッドのハンドルが無い）";
        if (th) CloseHandle(th);
        return;
    }
    guiThread_ = th;

    const QString path = RenderDebug::csvPath("render_stalls.txt");
    file_ = new QFile(path);
    if (!file_->open(QIODevice::WriteOnly | QIODevice::Truncate | QIODevice::Text)) {
        qWarning() << "[stall] 記録を開けない:" << path;
        delete file_;
        file_ = nullptr;
    }

    // 処理を始めた・待ちに入った（GUI スレッドでそのまま呼ばれる）
    connect(d, &QAbstractEventDispatcher::awake, this, [this] {
        busySinceNs_.store(mono_now_ns());
        busySeq_.fetch_add(1);
    }, Qt::DirectConnection);
    connect(d, &QAbstractEventDispatcher::aboutToBlock, this, [this] { busySinceNs_.store(0); }, Qt::DirectConnection);

    thread_ = std::thread([this] { watchLoop(); });
    qInfo().noquote() << QString("[stall] GUI スレッドの止まり（%1 ms 以上）の呼び出し履歴を記録: %2").arg(kStallMs).arg(path);
}

GuiStallWatch::~GuiStallWatch()
{
    stop_.store(true);
    if (thread_.joinable()) thread_.join();
    if (guiThread_) CloseHandle(static_cast<HANDLE>(guiThread_));
    delete file_;
}

void GuiStallWatch::watchLoop()
{
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);   // 止まりの間に遅れず取る
    timeBeginPeriod(1);
    const HANDLE proc = GetCurrentProcess();
    SymSetOptions(SYMOPT_UNDNAME | SYMOPT_DEFERRED_LOADS | SYMOPT_LOAD_LINES);
    // 関数名の準備。他（ドライバ・ランタイム）が同じプロセスで先に初期化していると ERROR_INVALID_PARAMETER が返るが、
    //   そのまま使える。それ以外で失敗したら モジュール+オフセット だけを書く
    bool symOk = SymInitializeW(proc, nullptr, TRUE);
    bool symOwned = symOk;
    if (!symOk) {
        const DWORD err = GetLastError();
        symOk = err == ERROR_INVALID_PARAMETER;
        qWarning().noquote() << QString("[stall] SymInitialize 失敗（%1）: %2").arg(err)
                                    .arg(symOk ? "初期化済みとみなして使う" : "関数名は出さず モジュール+オフセット を書く");
    }
    const HANDLE th = static_cast<HANDLE>(guiThread_);

    struct Sample { qint64 atNs; Stack stack; };
    std::vector<Sample> samples;
    bool    active = false;
    quint64 activeSeq = 0;
    qint64  startNs = 0, nextNs = 0, lastBusyNs = 0;

    auto finish = [&](qint64 endNs) {
        // 同じ履歴をまとめ、多い順に書く
        std::map<Stack, std::pair<int, qint64>> groups;   // 履歴 → (回数, 最初に取った時刻)
        for (const Sample& s : samples) {
            auto it = groups.find(s.stack);
            if (it == groups.end()) groups.emplace(s.stack, std::make_pair(1, s.atNs));
            else ++it->second.first;
        }
        std::vector<std::pair<const Stack*, std::pair<int, qint64>>> order;
        for (const auto& g : groups) order.push_back({ &g.first, g.second });
        std::sort(order.begin(), order.end(), [](const auto& a, const auto& b) { return a.second.first > b.second.first; });

        const double durMs = (endNs - startNs) / 1e6;
        QString top = QStringLiteral("?");
        if (symOk) SymRefreshModuleList(proc);   // 後から読み込まれた DLL
        if (!order.empty() && !order.front().first->empty())
            top = symOk ? symbolize(proc, order.front().first->front()) : moduleOffset(order.front().first->front());
        qInfo().noquote() << QString("[stall] GUI スレッドが %1 ms 止まった（始まり t=%2 ms・履歴 %3 回 %4 種）。一番多い先頭: %5")
                                 .arg(durMs, 0, 'f', 1).arg(startNs / 1e6, 0, 'f', 3).arg(samples.size()).arg(order.size()).arg(top);
        if (file_) {
            QTextStream out(file_);
            out << QString("==== 止まり: 始まり t=%1 ms・%2 ms・履歴 %3 回\n")
                       .arg(startNs / 1e6, 0, 'f', 3).arg(durMs, 0, 'f', 1).arg(samples.size());
            for (const auto& g : order) {
                out << QString("-- %1 回（最初は始まりから %2 ms）\n").arg(g.second.first).arg((g.second.second - startNs) / 1e6, 0, 'f', 1);
                int i = 0;
                for (DWORD64 a : *g.first)
                    out << QString("  #%1 %2\n").arg(i++, 2).arg(symOk ? symbolize(proc, a) : moduleOffset(a));
            }
            out << '\n';
            out.flush();
        }
        samples.clear();
        active = false;
    };

    while (!stop_.load()) {
        Sleep(1);
        const qint64 now = mono_now_ns();
        const qint64 since = busySinceNs_.load();
        const quint64 seq = busySeq_.load();
        if (active && (since == 0 || seq != activeSeq)) {   // 止まりが終わった（待ちに入った・次の処理を始めた）
            finish(lastBusyNs);
            continue;
        }
        if (since == 0) continue;
        lastBusyNs = now;
        if (!active) {
            if (now - since < qint64(kStallMs) * 1000000) continue;
            active = true;
            activeSeq = seq;
            startNs = since;
            nextNs = now;
        }
        if (now < nextNs || int(samples.size()) >= kMaxSamples) continue;
        DWORD64 frames[kMaxFrames];
        if (SuspendThread(th) == DWORD(-1)) continue;
        const int n = walkSuspended(th, frames, kMaxFrames);   // 止めている間はヒープを使わない（GUI スレッドが持つロックを待たない）
        ResumeThread(th);
        samples.push_back({ now, Stack(frames, frames + n) });
        nextNs = now + qint64(kSampleMs) * 1000000;
    }
    if (active) finish(lastBusyNs);
    if (symOwned) SymCleanup(proc);
    timeEndPeriod(1);
}
