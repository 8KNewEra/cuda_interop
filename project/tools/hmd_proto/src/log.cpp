#include "log.h"
#include <windows.h>
#include <cstdarg>
#include <cstdio>

namespace {
FILE*  g_file = nullptr;
HANDLE g_window = INVALID_HANDLE_VALUE;   // コンソールの窓
HANDLE g_pipe = nullptr;                  // 標準出力がつながっている先（Qt Creator の出力欄など。無ければ nullptr）
}

void logOpen(const wchar_t* report)
{
    const HANDLE out = GetStdHandle(STD_OUTPUT_HANDLE);
    DWORD mode = 0;
    if (!GetConsoleMode(out, &mode)) {
        const DWORD type = out && out != INVALID_HANDLE_VALUE ? GetFileType(out) : FILE_TYPE_UNKNOWN;
        if (type == FILE_TYPE_PIPE || type == FILE_TYPE_DISK) g_pipe = out;
        FreeConsole();   // 窓の無いコンソールが付いていることがある
        AllocConsole();
    }
    g_window = CreateFileW(L"CONOUT$", GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
    g_file = _wfopen(report, L"wb");
    if (g_file) fputs("\xEF\xBB\xBF", g_file);
}

void logLine(const char* format, ...)
{
    char s[4096];
    va_list v;
    va_start(v, format);
    vsnprintf(s, sizeof(s) - 2, format, v);
    va_end(v);
    if (g_file) {
        fputs(s, g_file);
        fputs("\r\n", g_file);
        fflush(g_file);
    }
    wchar_t w[4096];
    int n = MultiByteToWideChar(CP_UTF8, 0, s, -1, w, 4094) - 1;
    if (n < 0) return;
    w[n++] = L'\r';
    w[n++] = L'\n';
    DWORD done = 0;
    if (g_window != INVALID_HANDLE_VALUE) WriteConsoleW(g_window, w, DWORD(n), &done, nullptr);
    if (g_pipe) {   // 受け手は Windows の文字コードで読む
        char a[8192];
        const int m = WideCharToMultiByte(CP_ACP, 0, w, n, a, int(sizeof(a)), nullptr, nullptr);
        if (m > 0) WriteFile(g_pipe, a, DWORD(m), &done, nullptr);
    }
}
