#include "src/main/gpuworklog.h"
#include "src/main/renderdebug.h"

#include <QFile>
#include <QTextStream>
#include <QMutex>
#include <QMutexLocker>
#include <QDebug>
#include <memory>

namespace {
struct Sink {
    QMutex mutex;
    std::unique_ptr<QFile> file;
    std::unique_ptr<QTextStream> out;
    int lines = 0;
    bool ok = false;
    Sink()
    {
        if (!RenderDebug::enabled()) return;
        const QString path = RenderDebug::csvPath("render_gpu.csv");
        file = std::make_unique<QFile>(path);
        if (!file->open(QIODevice::WriteOnly | QIODevice::Truncate | QIODevice::Text)) {
            qWarning() << "[RenderDebug] GPU の仕事の記録を開けません:" << path;
            file.reset();
            return;
        }
        out = std::make_unique<QTextStream>(file.get());
        *out << "kind,id,start_ms,end_ms,dur_ms\n";
        ok = true;
        qDebug().noquote() << "[RenderDebug] GPU の仕事の記録:" << path;
    }
    ~Sink() { if (out) out->flush(); }
};
Sink& sink() { static Sink s; return s; }
}

bool GpuWorkLog::enabled()
{
    return sink().ok;
}

void GpuWorkLog::add(const char* kind, long long id, int64_t startNs, int64_t endNs)
{
    Sink& s = sink();
    if (!s.ok || startNs <= 0 || endNs <= 0) return;
    QMutexLocker lock(&s.mutex);
    *s.out << kind << ',' << id << ',' << QString::number(startNs / 1e6, 'f', 3) << ','
           << QString::number(endNs / 1e6, 'f', 3) << ',' << QString::number((endNs - startNs) / 1e6, 'f', 3) << '\n';
    if (++s.lines % 500 == 0) s.out->flush();
}
