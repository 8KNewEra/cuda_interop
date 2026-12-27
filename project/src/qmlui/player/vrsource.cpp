#include "src/qmlui/player/vrsource.h"

#include <QRegularExpression>
#include <QSet>
#include <algorithm>
#include <cmath>

extern "C" {
#include <libavcodec/codec_par.h>
#include <libavcodec/packet.h>
#include <libavutil/spherical.h>
#include <libavutil/stereo3d.h>
}

VrInfo vrFromFile(const AVCodecParameters* par)
{
    VrInfo r;
    if (const AVPacketSideData* sd = av_packet_side_data_get(par->coded_side_data, par->nb_coded_side_data, AV_PKT_DATA_SPHERICAL); sd && sd->size > 0) {
        const auto* m = reinterpret_cast<const AVSphericalMapping*>(sd->data);
        switch (m->projection) {
        case AV_SPHERICAL_EQUIRECTANGULAR: r.proj = VrInfo::Full360; break;
        case AV_SPHERICAL_EQUIRECTANGULAR_TILE: {   // 外側の割合は 0.32 の固定小数
            const double k = 1.0 / 4294967296.0;
            r.left = m->bound_left * k;  r.right  = m->bound_right * k;
            r.top  = m->bound_top * k;   r.bottom = m->bound_bottom * k;
            if (r.left + r.right < 0.99 && r.top + r.bottom < 0.99) r.proj = VrInfo::Partial;
            break;
        }
        case AV_SPHERICAL_CUBEMAP: r.unsupported = QStringLiteral("キューブマップ"); break;
#if LIBAVUTIL_VERSION_MAJOR >= 60
        case AV_SPHERICAL_HALF_EQUIRECTANGULAR: r.proj = VrInfo::Half180; break;
        case AV_SPHERICAL_RECTILINEAR:          r.proj = VrInfo::Flat; break;
        case AV_SPHERICAL_FISHEYE:              r.unsupported = QStringLiteral("魚眼"); break;
#endif
        default: r.unsupported = QStringLiteral("この形式の VR"); break;
        }
    }
    if (const AVPacketSideData* sd = av_packet_side_data_get(par->coded_side_data, par->nb_coded_side_data, AV_PKT_DATA_STEREO3D); sd && sd->size > 0) {
        const auto* s = reinterpret_cast<const AVStereo3D*>(sd->data);
        if      (s->type == AV_STEREO3D_2D)         r.stereo = VR_MONO;
        else if (s->type == AV_STEREO3D_SIDEBYSIDE) r.stereo = VR_SBS;
        else if (s->type == AV_STEREO3D_TOPBOTTOM)  r.stereo = VR_TB;
        r.swapEyes = (s->flags & AV_STEREO3D_FLAG_INVERT) != 0;
    }
    return r;
}

static bool isRatio(const QSize& s, double r) { return s.height() > 0 && std::abs(double(s.width()) / s.height() / r - 1.0) < 0.03; }

VrInfo vrFromName(const QString& base, const QSize& size)
{
    VrInfo r;
    static const QRegularExpression cut(QStringLiteral("[^a-z0-9]+"));
    const QStringList words = base.toLower().split(cut, Qt::SkipEmptyParts);
    const QSet<QString> w(words.begin(), words.end());
    auto any = [&](std::initializer_list<const char*> l) {
        return std::any_of(l.begin(), l.end(), [&](const char* s) { return w.contains(QLatin1String(s)); });
    };
    // 魚眼など別の形式の目印があれば、180 / 360 を正距円筒とみなさない
    for (const QString& s : words)
        if (s.startsWith(QLatin1String("fisheye")) || s.startsWith(QLatin1String("mkx")) || s.startsWith(QLatin1String("rf52")) || s == QLatin1String("vrca220") || s == QLatin1String("eac")) {
            r.unsupported = s.toUpper();
            return r;
        }
    const bool vr = any({"vr", "vr180", "180vr", "vr360", "360vr"});
    // 立体。lr・tb など短い目印は、VR か 3D と分かる語があるときだけ信じる
    const bool angle = any({"180", "360", "vr180", "180vr", "vr360", "360vr", "180x180", "360x180"});
    const bool sure = vr || angle || any({"3d"});
    if      (any({"sbs", "hsbs", "fsbs", "halfsbs", "fullsbs"}) || (sure && any({"lr", "3dh", "lrf", "sbsf"}))) r.stereo = VR_SBS;
    else if (sure && any({"rl"}))                                                                         { r.stereo = VR_SBS; r.swapEyes = true; }
    else if (any({"htab", "ftab", "hou", "fou"}) || (sure && any({"tb", "ou", "tab", "3dv"})))              r.stereo = VR_TB;
    else if (sure && any({"bt"}))                                                                         { r.stereo = VR_TB; r.swapEyes = true; }
    if (any({"hsbs", "halfsbs", "htab", "hou"}))                       r.packed = 1;
    else if (any({"fsbs", "fullsbs", "ftab", "fou", "lrf", "sbsf"}))   r.packed = 0;
    // 投影。ただの番号（clip_360 など）を拾わないように、縦横比も合うときだけ
    const bool ok360 = isRatio(size, 2.0) || isRatio(size, 1.0) || isRatio(size, 4.0);
    const bool ok180 = isRatio(size, 2.0) || isRatio(size, 0.5) || (vr && isRatio(size, 1.0));
    if      (any({"vr180", "180vr", "180x180"}) || (any({"180"}) && (r.stereo > 0 || vr || ok180))) r.proj = VrInfo::Half180;
    else if (any({"vr360", "360vr", "360x180"}) || (any({"360"}) && (r.stereo > 0 || vr || ok360))) r.proj = VrInfo::Full360;
    return r;
}

VrResult vrResolve(const VrInfo& file, const VrInfo& name, const VrChoice& pick, const QSize& size)
{
    const QString inFile = QStringLiteral("ファイルの記載: "), inName = QStringLiteral("ファイル名: ");
    auto projName = [](const VrInfo& i) {
        return i.proj == VrInfo::Half180 ? QStringLiteral("180°")
             : i.proj == VrInfo::Partial ? QStringLiteral("%1°").arg(qRound((1.0 - i.left - i.right) * 360.0)) : QStringLiteral("360°");
    };
    auto stereoName = [](int s) { return s == VR_SBS ? QStringLiteral("左右") : s == VR_TB ? QStringLiteral("上下") : QStringLiteral("なし"); };

    VrResult r;
    VrSource& s = r.source;
    // ---- 投影 ----
    VrInfo p;   // 使うもの
    if      (file.proj != VrInfo::ProjUnknown) { p = file; if (file.proj != VrInfo::Flat) r.projFrom = inFile + projName(file); }
    else if (!file.unsupported.isEmpty())      r.projFrom = inFile + file.unsupported + QStringLiteral("（未対応）");
    else if (name.proj != VrInfo::ProjUnknown) { p = name; r.projFrom = inName + projName(name); }
    else if (!name.unsupported.isEmpty())      r.projFrom = inName + name.unsupported + QStringLiteral("（未対応）");
    if      (pick.proj == VR_PICK_OFF) p.proj = VrInfo::Flat;
    else if (pick.proj == VR_PICK_360) p.proj = VrInfo::Full360;
    else if (pick.proj == VR_PICK_180) p.proj = VrInfo::Half180;
    const bool sphere = p.proj == VrInfo::Full360 || p.proj == VrInfo::Half180 || p.proj == VrInfo::Partial;
    if (sphere) {
        s.proj = VR_SPHERE;
        double left = 0, top = 0, right = 0, bottom = 0;
        if      (p.proj == VrInfo::Half180) left = right = 0.25;
        else if (p.proj == VrInfo::Partial) { left = p.left; top = p.top; right = p.right; bottom = p.bottom; }
        s.lonLeft = float((left * 2.0 - 1.0) * kVrPi);
        s.lonSpan = float((1.0 - left - right) * 2.0 * kVrPi);
        s.latTop  = float((0.5 - top) * kVrPi);
        s.latSpan = float((1.0 - top - bottom) * kVrPi);
    }

    // ---- 立体の並び ----
    int stereo = -1, packed = -1;
    bool swap = false;
    if      (file.stereo >= 0) { stereo = file.stereo; swap = file.swapEyes; packed = name.packed; r.stereoFrom = inFile + stereoName(stereo); }
    else if (name.stereo >= 0) { stereo = name.stereo; swap = name.swapEyes; packed = name.packed; r.stereoFrom = inName + stereoName(stereo); }
    else if (sphere && p.proj != VrInfo::Partial) {   // 片目の絵の縦横比は 360° が 2:1、180° が 1:1
        const double one = p.proj == VrInfo::Half180 ? 1.0 : 2.0;
        stereo = isRatio(size, one * 2.0) ? VR_SBS : isRatio(size, one * 0.5) ? VR_TB : VR_MONO;
        if (stereo != VR_MONO) r.stereoFrom = QStringLiteral("縦横比から: ") + stereoName(stereo);
    }
    if      (pick.stereo == VR_STEREO_NONE) stereo = VR_MONO;
    else if (pick.stereo == VR_STEREO_SBS)  stereo = VR_SBS;
    else if (pick.stereo == VR_STEREO_TB)   stereo = VR_TB;
    else if (pick.proj == VR_PICK_OFF)      stereo = VR_MONO;   // オフ = 展開も切り出しもしない元の画像
    s.stereo = std::max(stereo, int(VR_MONO));
    if (s.stereo != VR_MONO) {
        s.eye = pick.eye ? 1 : 0;
        s.swapEyes = swap ? 1 : 0;
        if (!sphere) {   // 縮めて並べてあるか: 片目がそのままだと細長すぎる・平たすぎるなら縮めてある
            const double eye = size.height() > 0 ? double(size.width()) / size.height() * (s.stereo == VR_SBS ? 0.5 : 2.0) : 1.0;
            s.packed = packed >= 0 ? packed : s.stereo == VR_SBS ? eye < 1.2 : eye > 2.6;
        }
    }

    // ---- 動画情報 ----
    if (s.on()) {
        r.text = sphere ? projName(p) : QStringLiteral("3D");
        if (s.stereo != VR_MONO) r.text += (s.stereo == VR_SBS ? QStringLiteral(" · SBS") : QStringLiteral(" · Top-Bottom"))
                                         + (s.packed ? QStringLiteral(" (half)") : QString()) + (s.eye ? QStringLiteral(" · Right eye") : QStringLiteral(" · Left eye"));
    }
    return r;
}
