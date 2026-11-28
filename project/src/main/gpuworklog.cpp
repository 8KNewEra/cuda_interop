#include "src/main/gpuworklog.h"

#include <QFile>
#include <QTextStream>
#include <QMutex>
#include <QMutexLocker>
#include <QDebug>
#include <algorithm>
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
        QString path = qEnvironmentVariable("CUDA_VIEWER_PRESENT_TRACE").trimmed();
        if (path.isEmpty()) return;
        const int dot = path.lastIndexOf('.');
        const int sep = (std::max)(path.lastIndexOf('/'), path.lastIndexOf('\\'));
        path = (dot > sep) ? path.left(dot) + "_gpu" + path.mid(dot) : path + "_gpu.csv";
        file = std::make_unique<QFile>(path);
        if (!file->open(QIODevice::WriteOnly | QIODevice::Truncate | QIODevice::Text)) {
            qWarning() << "[present] GPU の仕事の記録を開けません:" << path;
            file.reset();
            return;
        }
        out = std::make_unique<QTextStream>(file.get());
        *out << "kind,id,start_ms,end_ms,dur_ms\n";
        ok = true;
        qDebug().noquote() << QString("[present] GPU の仕事の記録: %1（時刻は mono_now_ns の時計の ms。絶対値）").arg(path);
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
