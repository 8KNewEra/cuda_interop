#include "framelog.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QTextStream>
#include <algorithm>
#include <functional>

FrameRow* FrameLog::find(qint64 frame)
{
    if (frame < 0 || frame >= rows_.size()) return nullptr;
    FrameRow& r = rows_[int(frame)];
    return r.frame == frame ? &r : nullptr;
}

namespace {
struct Dist
{
    int n = 0;
    double avg = 0, p50 = 0, p99 = 0, max = 0;
};

Dist dist(QVector<double> v)
{
    Dist d;
    v.erase(std::remove_if(v.begin(), v.end(), [](double x) { return x < 0; }), v.end());
    if (v.isEmpty()) return d;
    std::sort(v.begin(), v.end());
    d.n = v.size();
    double s = 0;
    for (double x : v) s += x;
    d.avg = s / v.size();
    d.p50 = v[v.size() / 2];
    d.p99 = v[std::min<int>(v.size() - 1, int(v.size() * 0.99))];
    d.max = v.last();
    return d;
}

QString num(double v) { return v < 0 ? QString() : QString::number(v, 'f', 3); }
} // namespace

QString FrameLog::finish(const QString& csvPath, const QString& header, double warmupMs) const
{
    // ---- CSV ----
    QFile f(csvPath);
    if (f.open(QIODevice::WriteOnly | QIODevice::Truncate | QIODevice::Text)) {
        QTextStream ts(&f);
        ts << "t_ms,frame,slot,cuda_cpu_ms,gen_gpu_ms,down_gpu_ms,render_cpu_ms,render_gpu_ms,"
              "present_cpu_ms,frame_cpu_ms,interval_ms,shown_dv,shown_dp,missed\n";
        for (const FrameRow& r : rows_) {
            ts << QString::number(r.t_ms, 'f', 3) << ',' << r.frame << ',' << r.slot << ','
               << num(r.cuda_cpu_ms) << ',' << num(r.gen_gpu_ms) << ',' << num(r.down_gpu_ms) << ','
               << num(r.render_cpu_ms) << ',' << num(r.render_gpu_ms) << ',' << num(r.present_cpu_ms) << ','
               << num(r.frame_cpu_ms) << ',' << num(r.interval_ms) << ','
               << (r.shown_dv < 0 ? QString() : QString::number(r.shown_dv)) << ','
               << (r.shown_dp < 0 ? QString() : QString::number(r.shown_dp)) << ',' << r.missed << '\n';
        }
    }

    // ---- まとめ（起動直後を除く）----
    QVector<FrameRow> rows;
    if (!rows_.isEmpty()) {
        const double t0 = rows_.first().t_ms + warmupMs;
        for (const FrameRow& r : rows_)
            if (r.t_ms >= t0) rows.push_back(r);
    }
    auto col = [&rows](const std::function<double(const FrameRow&)>& get) {
        QVector<double> v;
        v.reserve(rows.size());
        for (const FrameRow& r : rows) v.push_back(get(r));
        return dist(v);
    };

    QString out;
    QTextStream s(&out);
    s << header << "\n";
    if (rows.size() < 2) {
        s << "too few frames after warmup\n";
    } else {
        const double secs = (rows.last().t_ms - rows.first().t_ms) / 1000.0;
        const Dist iv = col([](const FrameRow& r) { return r.interval_ms; });
        int longIv = 0, missed = 0, missedFrames = 0;
        for (const FrameRow& r : rows) {
            if (iv.p50 > 0 && r.interval_ms > iv.p50 * 1.5) ++longIv;
            missed += r.missed;
            if (r.missed > 0) ++missedFrames;
        }
        s << QString("frames %1 in %2 s = %3 fps   (median interval %4 ms ~ %5 Hz)\n")
                 .arg(rows.size()).arg(secs, 0, 'f', 2).arg(secs > 0 ? (rows.size() - 1) / secs : 0, 0, 'f', 2)
                 .arg(iv.p50, 0, 'f', 3).arg(iv.p50 > 0 ? 1000.0 / iv.p50 : 0, 0, 'f', 2);
        s << QString("missed vblanks (frame statistics) %1 in %2 events,  intervals > 1.5x median: %3\n")
                 .arg(missed).arg(missedFrames).arg(longIv);
        s << QString("%1 %2 %3 %4 %5 %6\n").arg(QString(), -16).arg(QStringLiteral("n"), 7).arg(QStringLiteral("avg"), 9)
                 .arg(QStringLiteral("p50"), 9).arg(QStringLiteral("p99"), 9).arg(QStringLiteral("max"), 9);
        auto line = [&s](const char* name, const Dist& d) {
            s << QString("%1 %2 %3 %4 %5 %6\n").arg(QString::fromLatin1(name), -16).arg(d.n, 7)
                     .arg(d.avg, 9, 'f', 3).arg(d.p50, 9, 'f', 3).arg(d.p99, 9, 'f', 3).arg(d.max, 9, 'f', 3);
        };
        line("interval_ms",    iv);
        line("frame_cpu_ms",   col([](const FrameRow& r) { return r.frame_cpu_ms; }));
        line("cuda_cpu_ms",    col([](const FrameRow& r) { return r.cuda_cpu_ms; }));
        line("gen_gpu_ms",     col([](const FrameRow& r) { return r.gen_gpu_ms; }));
        line("down_gpu_ms",    col([](const FrameRow& r) { return r.down_gpu_ms; }));
        line("render_cpu_ms",  col([](const FrameRow& r) { return r.render_cpu_ms; }));
        line("render_gpu_ms",  col([](const FrameRow& r) { return r.render_gpu_ms; }));
        line("present_cpu_ms", col([](const FrameRow& r) { return r.present_cpu_ms; }));
    }
    s.flush();

    const QFileInfo fi(csvPath);
    QFile sf(fi.dir().filePath(fi.completeBaseName() + "_summary.txt"));
    if (sf.open(QIODevice::WriteOnly | QIODevice::Truncate | QIODevice::Text)) {
        QTextStream ts(&sf);
        ts << out;
    }
    return out;
}
