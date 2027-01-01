#include "src/main/openrequest.h"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <vector>

namespace {
constexpr wchar_t   kWindowProp[] = L"CudaMasterVideoViewer.OpenRequest";
constexpr wchar_t   kStartMutex[] = L"Local\\CudaMasterVideoViewer.Start";
constexpr ULONG_PTR kMagic        = 0x31504F43;     // "COP1"
constexpr DWORD     kStartWaitMs  = 20000;          // 先に起動したプロセスの窓ができるのを待つ上限
constexpr UINT      kSendWaitMs   = 5000;           // 窓の返事を待つ上限（固まっている窓はあきらめる）
constexpr size_t    kMaxPath      = 32768;

HANDLE g_startMutex = nullptr;

BOOL CALLBACK collect(HWND w, LPARAM p)
{
    if (GetPropW(w, kWindowProp) && IsWindowVisible(w)) reinterpret_cast<std::vector<HWND>*>(p)->push_back(w);
    return TRUE;
}
std::vector<HWND> markedWindows()   // 手前の窓から順に = 最後に使った窓が先
{
    std::vector<HWND> w;
    EnumWindows(collect, reinterpret_cast<LPARAM>(&w));
    return w;
}
}

bool sendOpenRequest(const std::wstring& path)
{
    g_startMutex = CreateMutexW(nullptr, FALSE, kStartMutex);
    if (g_startMutex) {
        const DWORD r = WaitForSingleObject(g_startMutex, kStartWaitMs);
        if (r != WAIT_OBJECT_0 && r != WAIT_ABANDONED) { CloseHandle(g_startMutex); g_startMutex = nullptr; }
    }

    COPYDATASTRUCT cd = {};
    cd.dwData = kMagic;
    cd.cbData = DWORD(path.size() * sizeof(wchar_t));
    cd.lpData = const_cast<wchar_t*>(path.data());
    for (HWND w : markedWindows()) {
        DWORD pid = 0;
        GetWindowThreadProcessId(w, &pid);
        AllowSetForegroundWindow(pid);   // 受けた窓が自分を前に出せるように（前に出す権利は今起動したこのプロセスにある）
        DWORD_PTR accepted = 0;
        if (SendMessageTimeoutW(w, WM_COPYDATA, 0, reinterpret_cast<LPARAM>(&cd), SMTO_ABORTIFHUNG, kSendWaitMs, &accepted) && accepted == 1) {
            openRequestStartupDone();
            return true;
        }
    }
    return false;
}

void openRequestStartupDone()
{
    if (!g_startMutex) return;
    ReleaseMutex(g_startMutex);
    CloseHandle(g_startMutex);
    g_startMutex = nullptr;
}

bool openRequestWindowExists() { return !markedWindows().empty(); }

void markOpenRequestWindow(void* hwnd)
{
    SetPropW(static_cast<HWND>(hwnd), kWindowProp, reinterpret_cast<HANDLE>(1));
}

bool readOpenRequest(const void* message, void* hwnd, std::wstring& path)
{
    const MSG* m = static_cast<const MSG*>(message);
    if (!m || m->message != WM_COPYDATA || m->hwnd != static_cast<HWND>(hwnd)) return false;
    const auto* cd = reinterpret_cast<const COPYDATASTRUCT*>(m->lParam);
    if (!cd || cd->dwData != kMagic || !cd->lpData || cd->cbData == 0 || cd->cbData % sizeof(wchar_t) != 0
        || cd->cbData / sizeof(wchar_t) > kMaxPath) return false;
    path.assign(static_cast<const wchar_t*>(cd->lpData), cd->cbData / sizeof(wchar_t));
    return true;
}

void bringToFront(void* hwnd)
{
    const HWND w = static_cast<HWND>(hwnd);
    if (IsIconic(w)) ShowWindow(w, SW_RESTORE);
    SetForegroundWindow(w);
}
