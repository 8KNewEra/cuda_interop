#include "src/videoprocess/seq/cpu_cores.h"

#include <algorithm>
#include <cstdint>
#include <thread>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#include <windows.h>
#endif

namespace {
struct Topo {
    CpuCores info;
    std::vector<unsigned long> pIds, eIds;   // CPU セットの番号
};

const Topo& topo()
{
    static const Topo t = [] {
        Topo t;
        t.info.total = std::max(1, int(std::thread::hardware_concurrency()));
#ifdef _WIN32
        // Windows 10 から。古い Windows で起動できなくならないように、関数は名前で探す
        using GetInfoFn = BOOL(WINAPI*)(PSYSTEM_CPU_SET_INFORMATION, ULONG, PULONG, HANDLE, ULONG);
        HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
        auto getInfo = k32 ? reinterpret_cast<GetInfoFn>(reinterpret_cast<void*>(GetProcAddress(k32, "GetSystemCpuSetInformation"))) : nullptr;
        ULONG len = 0;
        if (getInfo) getInfo(nullptr, 0, &len, GetCurrentProcess(), 0);
        if (getInfo && len > 0) {
            std::vector<uint8_t> buf(len);
            if (getInfo(reinterpret_cast<PSYSTEM_CPU_SET_INFORMATION>(buf.data()), len, &len, GetCurrentProcess(), 0)) {
                struct Ent { unsigned long id; int cls; };
                std::vector<Ent> es;
                for (ULONG off = 0; off + sizeof(DWORD) * 2 <= len;) {
                    const auto* s = reinterpret_cast<const SYSTEM_CPU_SET_INFORMATION*>(buf.data() + off);
                    if (s->Size == 0) break;
                    if (s->Type == CpuSetInformation) es.push_back({s->CpuSet.Id, int(s->CpuSet.EfficiencyClass)});
                    off += s->Size;
                }
                if (!es.empty()) {
                    int hi = 0, lo = 255;
                    for (const Ent& e : es) { hi = std::max(hi, e.cls); lo = std::min(lo, e.cls); }
                    for (const Ent& e : es) (e.cls == hi ? t.pIds : t.eIds).push_back(e.id);
                    t.info.total  = int(es.size());
                    t.info.hybrid = hi != lo;
                }
            }
        }
#endif
        if (t.info.hybrid) {
            t.info.pCount = int(t.pIds.size());
            t.info.eCount = int(t.eIds.size());
        } else {
            t.info.pCount = t.info.total;
            t.info.eCount = 0;
        }
        return t;
    }();
    return t;
}
} // namespace

const CpuCores& cpuCores() { return topo().info; }

bool bindCurrentThread(CoreKind kind)
{
#ifdef _WIN32
    const Topo& t = topo();
    if (kind == CoreKind::Any || !t.info.hybrid) return false;
    const std::vector<unsigned long>& ids = kind == CoreKind::P ? t.pIds : t.eIds;
    if (ids.empty()) return false;
    using SetFn = BOOL(WINAPI*)(HANDLE, const ULONG*, ULONG);
    static const SetFn set = [] {
        HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
        return k32 ? reinterpret_cast<SetFn>(reinterpret_cast<void*>(GetProcAddress(k32, "SetThreadSelectedCpuSets"))) : nullptr;
    }();
    return set && set(GetCurrentThread(), reinterpret_cast<const ULONG*>(ids.data()), ULONG(ids.size()));
#else
    (void)kind;
    return false;
#endif
}
