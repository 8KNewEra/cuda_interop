#include "src/main/ffmpeglog.h"

#include <QDebug>
#include <QMutex>
#include <QHash>
#include <QByteArray>
#include <cstdarg>
#include <cstdio>
#include <utility>

extern "C" {
#include <libavutil/log.h>
}

namespace {
QMutex             g_mutex;
QHash<QByteArray, int> g_seen;   // 同じ内容の印 → 出た回数（このファイルを開いてから）
int                g_skipped = 0;

// 同じ内容の印: 発信元 ＋ 本文の数字を # に（サイズ・pts・番号だけ違う行を同じものとして扱う）
QByteArray keyOf(const char* name, const QByteArray& body)
{
    QByteArray k(name ? name : "");
    k += '|';
    bool inDigits = false;
    for (char c : body) {
        const bool d = (c >= '0' && c <= '9');
        if (d && !inDigits) k += '#';
        else if (!d) k += c;
        inDigits = d;
    }
    return k;
}

void callback(void* avcl, int level, const char* fmt, va_list vl)
{
    if (level > av_log_get_level()) return;

    // 1 行が何回かに分けて来ることがある（改行で終わるまでスレッドごとにためる）
    thread_local QByteArray pending;
    thread_local QByteArray pendingName;
    thread_local void*      pendingCtx = nullptr;
    thread_local int        pendingLevel = AV_LOG_INFO;

    char buf[1024];
    va_list copy;
    va_copy(copy, vl);
    std::vsnprintf(buf, sizeof buf, fmt, copy);
    va_end(copy);

    if (pending.isEmpty()) {
        const AVClass* avc = avcl ? *static_cast<AVClass**>(avcl) : nullptr;
        pendingName  = avc && avc->item_name ? QByteArray(avc->item_name(avcl)) : QByteArray();
        pendingCtx   = avcl;
        pendingLevel = level;
    }
    pending += buf;
    if (!pending.endsWith('\n')) return;

    const QByteArray body = pending.trimmed();
    const QByteArray name = pendingName;
    void* const ctx = pendingCtx;
    const int lv = pendingLevel;
    pending.clear();
    if (body.isEmpty()) return;

    {
        QMutexLocker lock(&g_mutex);
        if (g_seen[keyOf(name.constData(), body)]++ > 0) { g_skipped++; return; }
    }

    const QString line = name.isEmpty()
        ? QString("[ffmpeg] %1").arg(QString::fromUtf8(body))
        : QString("[ffmpeg] [%1 @ %2] %3").arg(QString::fromUtf8(name))
              .arg(quintptr(ctx), 0, 16).arg(QString::fromUtf8(body));
    if (lv <= AV_LOG_WARNING) qWarning().noquote() << line;
    else                      qDebug().noquote()   << line;
}
}

namespace FfmpegLog {
void install()
{
    av_log_set_callback(callback);
}

void startNewFile()
{
    int skipped = 0, kinds = 0;
    {
        QMutexLocker lock(&g_mutex);
        skipped = g_skipped;
        for (int n : std::as_const(g_seen)) if (n > 1) kinds++;
        g_seen.clear();
        g_skipped = 0;
    }
    if (skipped > 0)
        qDebug().noquote() << QString("[ffmpeg] 前のファイルで同じ内容のため省略: %1 行（%2 種類）").arg(skipped).arg(kinds);
}
}
