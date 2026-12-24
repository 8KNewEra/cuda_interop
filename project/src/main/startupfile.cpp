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

QString takeStartupFile()
{
    // main の argv は ANSI なので、日本語などの名前は Windows から取り直す
    int argc = 0;
    LPWSTR* argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    if (!argv) return QString();
    QString file;
    for (int i = 1; i < argc && file.isEmpty(); i++) {
        const QString a = QString::fromWCharArray(argv[i]);
        if (a.startsWith(QLatin1Char('-'))) continue;
        const QFileInfo fi(a);
        if (fi.isFile()) file = fi.absoluteFilePath();   // 作業フォルダを移す前に絶対パスへ
    }
    LocalFree(argv);
    if (file.isEmpty()) return QString();

    std::wstring exe(32768, L'\0');
    exe.resize(GetModuleFileNameW(nullptr, exe.data(), DWORD(exe.size())));
    if (!exe.empty()) QDir::setCurrent(QFileInfo(QString::fromStdWString(exe)).absolutePath());
    return file;
}
