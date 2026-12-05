#include "protooptions.h"

namespace {
bool parseSize(const QString& s, QSize& out)
{
    const QStringList p = s.toLower().split('x');
    if (p.size() != 2) return false;
    bool okW = false, okH = false;
    const int w = p[0].toInt(&okW), h = p[1].toInt(&okH);
    if (!okW || !okH || w < 16 || h < 16) return false;
    out = QSize(w, h);
    return true;
}
} // namespace

bool ProtoOptions::parse(const QStringList& args, ProtoOptions& o, QString* error)
{
    auto fail = [error](const QString& m) { if (error) *error = m; return false; };
    bool dispGiven = false;
    for (int i = 1; i < args.size(); ++i) {
        const QString a = args[i];
        const bool hasNext = i + 1 < args.size();
        const QString v = hasNext ? args[i + 1] : QString();
        if (a == "--src") {
            if (!hasNext || !parseSize(v, o.src)) return fail("--src WxH");
            ++i;
        } else if (a == "--fmt") {
            if (v == "rgba8") o.src16 = false;
            else if (v == "rgba16") o.src16 = true;
            else return fail("--fmt rgba8|rgba16");
            ++i;
        } else if (a == "--disp") {
            if (v == "rgba8") o.disp16f = false;
            else if (v == "rgba16f") o.disp16f = true;
            else return fail("--disp rgba8|rgba16f");
            dispGiven = true;
            ++i;
        } else if (a == "--mode") {
            if (v == "map") o.fence = false;
            else if (v == "fence") o.fence = true;
            else return fail("--mode map|fence");
            ++i;
        } else if (a == "--static") {
            o.animate = false;
        } else if (a == "--secs") {
            bool ok = false;
            o.secs = v.toInt(&ok);
            if (!hasNext || !ok || o.secs < 0) return fail("--secs N");
            ++i;
        } else if (a == "--warmup") {
            bool ok = false;
            o.warmupMs = v.toInt(&ok);
            if (!hasNext || !ok || o.warmupMs < 0) return fail("--warmup MS");
            ++i;
        } else if (a == "--win") {
            if (!hasNext || !parseSize(v, o.win)) return fail("--win WxH");
            ++i;
        } else if (a == "--fullscreen") {
            o.fullscreen = true;
        } else if (a == "--bits") {
            if (v == "8") o.tenBit = false;
            else if (v == "10") o.tenBit = true;
            else return fail("--bits 8|10");
            ++i;
        } else if (a == "--csv") {
            if (!hasNext) return fail("--csv PATH");
            o.csv = v;
            ++i;
        } else {
            return fail("unknown argument: " + a);
        }
    }
    if (!dispGiven) o.disp16f = o.src16;
    return true;
}

QString ProtoOptions::usage()
{
    return QStringLiteral(
        "d3d11_proto [--src 15360x8640] [--fmt rgba8|rgba16] [--disp rgba8|rgba16f]\n"
        "            [--mode map|fence] [--static] [--secs 20] [--warmup 2000]\n"
        "            [--win 1920x1080] [--fullscreen] [--bits 8|10] [--csv proto_frames.csv]");
}

QString ProtoOptions::describe() const
{
    return QStringLiteral("src %1x%2 %3, disp %4, mode %5, %6, swapchain %7bit")
        .arg(src.width()).arg(src.height())
        .arg(src16 ? "rgba16" : "rgba8")
        .arg(disp16f ? "rgba16f" : "rgba8")
        .arg(fence ? "fence" : "map")
        .arg(animate ? "animated" : "static")
        .arg(tenBit ? 10 : 8);
}
