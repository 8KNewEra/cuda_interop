#include "src/main/startupfile.h"

#include <QDir>
#include <QFileInfo>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shellapi.h>
#include <string>
#pragma comment(lib, "shell32.lib")

StartupArgs takeStartupArgs()
{
    // main の argv は ANSI なので、日本語などの名前は Windows から取り直す
    int argc = 0;
    LPWSTR* argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    StartupArgs args;
    if (!argv) return args;
    for (int i = 1; i < argc; i++) {
        const QString a = QString::fromWCharArray(argv[i]);
        if (a == QLatin1String("--hmd")) args.hmd = true;
        if (!args.file.isEmpty() || a.startsWith(QLatin1Char('-'))) continue;
        const QFileInfo fi(a);
        if (fi.isFile()) args.file = fi.absoluteFilePath();   // 作業フォルダを移す前に絶対パスへ
    }
    LocalFree(argv);
    if (args.file.isEmpty() && !args.hmd) return args;

    std::wstring exe(32768, L'\0');
    exe.resize(GetModuleFileNameW(nullptr, exe.data(), DWORD(exe.size())));
    if (!exe.empty()) QDir::setCurrent(QFileInfo(QString::fromStdWString(exe)).absolutePath());
    return args;
}
