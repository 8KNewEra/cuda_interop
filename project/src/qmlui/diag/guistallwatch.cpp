#include "src/qmlui/diag/guistallwatch.h"
#include "src/main/__global__.h"
#include "src/main/renderdebug.h"

#include <QAbstractEventDispatcher>
#include <QCoreApplication>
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
#include <psapi.h>   // EnumProcessModules（kernel32 の K32EnumProcessModules）
#pragma comment(lib, "dbghelp.lib")
#pragma comment(lib, "winmm.lib")

namespace {

using Stack = std::vector<DWORD64>;

// 読み込まれている DLL の範囲と、その関数の表（.pdata）。GUI スレッドを止める前に作る
//   止めている間は OS の表（RtlLookupFunctionEntry）を引かない。それはローダのロックを取るので、
//   GUI スレッドが DLL の読み込み中（起動直後に多い）にロックを持ったまま止まると、見張りがそのロックを待ち続け、
//   GUI スレッドも再開されずにアプリが固まる。自前の表なら止めている間にロックを一切待たない
struct ModuleRange {
    DWORD64 base = 0, end = 0;
    const RUNTIME_FUNCTION* pdata = nullptr;
    DWORD count = 0;
};

// 1 つの DLL の PE ヘッダを読む（読む途中で他のスレッドが DLL を外したら false）
bool readModuleRange(HMODULE h, ModuleRange& m)
{
    __try {
        const BYTE* base = reinterpret_cast<const BYTE*>(h);
        const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
        if (dos->e_magic != IMAGE_DOS_SIGNATURE) return false;
        const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos->e_lfanew);
        if (nt->Signature != IMAGE_NT_SIGNATURE || nt->OptionalHeader.Magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC) return false;
        const IMAGE_DATA_DIRECTORY& ex = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_EXCEPTION];
        m.base = DWORD64(reinterpret_cast<quintptr>(base));
        m.end = m.base + nt->OptionalHeader.SizeOfImage;
        m.pdata = ex.VirtualAddress ? reinterpret_cast<const RUNTIME_FUNCTION*>(base + ex.VirtualAddress) : nullptr;
        m.count = m.pdata ? DWORD(ex.Size / sizeof(RUNTIME_FUNCTION)) : 0;
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

// いま読み込まれている DLL の表を作り直す（base の順）。GUI スレッドを止める直前に呼ぶ
void loadModuleRanges(std::vector<ModuleRange>& out)
{
    out.clear();
    HMODULE mods[1024];
    DWORD bytes = 0;
    if (!EnumProcessModules(GetCurrentProcess(), mods, sizeof(mods), &bytes)) return;
    const DWORD n = std::min<DWORD>(bytes / sizeof(HMODULE), DWORD(sizeof(mods) / sizeof(mods[0])));
    for (DWORD i = 0; i < n; ++i) {
        ModuleRange m;
        if (readModuleRange(mods[i], m)) out.push_back(m);
    }
    std::sort(out.begin(), out.end(), [](const ModuleRange& a, const ModuleRange& b) { return a.base < b.base; });
}

// pc を含む関数の表の行（RtlLookupFunctionEntry の代わり。ロックを取らない）。
//   inModule = pc がどれかの DLL の中か。中なのに行が無ければ葉の関数
const RUNTIME_FUNCTION* findFunction(const ModuleRange* mods, size_t nMods, DWORD64 pc, DWORD64& imageBase, bool& inModule)
{
    inModule = false;
    size_t lo = 0, hi = nMods;   // base <= pc となる最後の DLL
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        if (mods[mid].base <= pc) lo = mid + 1; else hi = mid;
    }
    if (lo == 0) return nullptr;
    const ModuleRange& m = mods[lo - 1];
    if (pc >= m.end) return nullptr;
    inModule = true;
    imageBase = m.base;
    const DWORD rva = DWORD(pc - m.base);
    size_t a = 0, b = m.count;
    while (a < b) {
        const size_t mid = (a + b) / 2;
        const RUNTIME_FUNCTION& f = m.pdata[mid];
        if (rva < f.BeginAddress) b = mid;
        else if (rva >= f.EndAddress) a = mid + 1;
        else {
            const RUNTIME_FUNCTION* fe = &f;
            if (fe->UnwindData & 1)   // 別の行を指している（RUNTIME_FUNCTION_INDIRECT）
                fe = reinterpret_cast<const RUNTIME_FUNCTION*>(m.base + (fe->UnwindData & ~DWORD(1)));
            return fe;
        }
    }
    return nullptr;
}

// 止めたスレッドの履歴を frames へ（x64 の unwind 情報でたどる）。戻り値は段数
//   止めている間に呼ぶので、ヒープもロックも使わない（関数の表は mods。RtlVirtualUnwind は表を読むだけ）。
//   表に無いコード（表を作った後に読み込まれた DLL・JIT）に来たらそこで打ち切る
int walkSuspended(HANDLE th, const ModuleRange* mods, size_t nMods, DWORD64* frames, int maxFrames)
{
    CONTEXT ctx{};
    ctx.ContextFlags = CONTEXT_FULL;
    if (!GetThreadContext(th, &ctx)) return 0;
    int n = 0;
    __try {
        while (n < maxFrames && ctx.Rip) {
            frames[n++] = ctx.Rip;
            DWORD64 imageBase = 0;
            bool inModule = false;
            const RUNTIME_FUNCTION* fe = findFunction(mods, nMods, ctx.Rip, imageBase, inModule);
            if (!inModule) break;
            if (!fe) {   // 葉の関数: 戻り先はスタックの先頭
                if (!ctx.Rsp) break;
                ctx.Rip = *reinterpret_cast<const DWORD64*>(ctx.Rsp);
                ctx.Rsp += 8;
                continue;
            }
            PVOID handlerData = nullptr;
            DWORD64 establisher = 0;
            RtlVirtualUnwind(UNW_FLAG_NHANDLER, imageBase, ctx.Rip, const_cast<PRUNTIME_FUNCTION>(fe), &ctx,
                             &handlerData, &establisher, nullptr);
        }
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        // 途中で壊れた履歴（外された DLL など）: そこまでを返す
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
    // イベントループが終わったら見張りもやめる。後片付け（D3D・CUDA の破棄、スレッドの終了、DLL を外す）は
    //   ローダのロックを取りながら長く続くので「止まり」ではないし、そこで GUI スレッドを止めるのがいちばん危ない
    if (QCoreApplication* app = QCoreApplication::instance())
        connect(app, &QCoreApplication::aboutToQuit, this, [this] { stopWatching(); }, Qt::DirectConnection);

    thread_ = std::thread([this] { watchLoop(); });
    qInfo().noquote() << QString("[stall] GUI スレッドの止まり（%1 ms 以上）の呼び出し履歴を記録: %2").arg(kStallMs).arg(path);
}

GuiStallWatch::~GuiStallWatch()
{
    stopWatching();
    if (guiThread_) CloseHandle(static_cast<HANDLE>(guiThread_));
    delete file_;
}

// 見張りのスレッドを終える（GUI スレッドで呼ぶ。2 回目以降は何もしない）
void GuiStallWatch::stopWatching()
{
    stop_.store(true);
    if (thread_.joinable()) thread_.join();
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
    std::vector<ModuleRange> mods;
    bool    active = false;
    quint64 activeSeq = 0;
    qint64  startNs = 0, nextNs = 0, lastBusyNs = 0;
    qint64  ignoreNs = 0;   // この時刻より前から続いている処理は、この時刻に始まったとみなす（見張りを休んでいた分を数えない）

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
        const bool   paused = paused_.load() > 0;
        if (paused) ignoreNs = now;
        const qint64 busy  = busySinceNs_.load();
        const qint64 since = paused || busy == 0 ? 0 : std::max(busy, ignoreNs);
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
        loadModuleRanges(mods);   // 止める前に作る（ローダのロックを取りうるのはここだけ）
        DWORD64 frames[kMaxFrames];
        if (SuspendThread(th) == DWORD(-1)) continue;
        const int n = walkSuspended(th, mods.data(), mods.size(), frames, kMaxFrames);   // 止めている間はロックもヒープも使わない
        ResumeThread(th);
        samples.push_back({ now, Stack(frames, frames + n) });
        nextNs = now + qint64(kSampleMs) * 1000000;
    }
    if (active) finish(lastBusyNs);
    if (symOwned) SymCleanup(proc);
    timeEndPeriod(1);
}
