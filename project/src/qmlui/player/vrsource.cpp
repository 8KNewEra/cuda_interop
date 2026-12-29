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

VrInfo vrFromFile(const AVCodecParameters* par, bool multilayer)
{
    VrInfo r;
    r.multiview = multilayer && par->codec_id == AV_CODEC_ID_HEVC;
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
        case AV_SPHERICAL_CUBEMAP:   // Google の並び（FFmpeg が渡すのは 3×2 だけ）
            r.proj = VrInfo::Cube;
            r.poleTurn = true;
            r.facePad  = int(std::min(m->padding, 1024u));
            break;
        case AV_SPHERICAL_HALF_EQUIRECTANGULAR: r.proj = VrInfo::Half180; break;
        case AV_SPHERICAL_RECTILINEAR:          r.proj = VrInfo::Flat; break;
        case AV_SPHERICAL_FISHEYE:              r.proj = VrInfo::Fisheye; break;   // 角度は下の stereo3d に書いてある
        default: r.unsupported = QStringLiteral("この形式の VR"); break;
        }
    }
    if (const AVPacketSideData* sd = av_packet_side_data_get(par->coded_side_data, par->nb_coded_side_data, AV_PKT_DATA_STEREO3D); sd && sd->size > 0) {
        const auto* s = reinterpret_cast<const AVStereo3D*>(sd->data);
        if      (s->type == AV_STEREO3D_2D)         r.stereo = VR_MONO;
        else if (s->type == AV_STEREO3D_SIDEBYSIDE) r.stereo = VR_SBS;
        else if (s->type == AV_STEREO3D_TOPBOTTOM)  r.stereo = VR_TB;
        r.swapEyes = (s->flags & AV_STEREO3D_FLAG_INVERT) != 0;
        const double fov = s->horizontal_field_of_view.den > 0 ? av_q2d(s->horizontal_field_of_view) : 0.0;
        if (fov >= 90.0 && fov <= 280.0) r.angle = fov;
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
    // 魚眼（レンズ・カメラの名前も）。_fisheye190・_mkx_200 のように角度が付く。あれば 180 / 360 を正距円筒とみなさない
    for (int i = 0; i < words.size(); ++i) {
        static const struct { QLatin1String mark; int angle; bool number; } kLens[] = {   // number = 次の語の数字も角度（_mkx_200）
            { QLatin1String("fisheye"), 180, true }, { QLatin1String("mkx"), 200, true }, { QLatin1String("vrca"), 220, false }, { QLatin1String("rf52"), 190, false } };
        for (const auto& l : kLens) {
            if (!words[i].startsWith(l.mark)) continue;
            const QString rest = words[i].mid(l.mark.size());
            auto fits = [](int a) { return a >= 140 && a <= 280; };
            const int here = rest.toInt(), next = i + 1 < words.size() ? words[i + 1].toInt() : 0;   // 数字でなければ 0
            if (!rest.isEmpty() && !fits(here)) continue;   // たまたま同じ字で始まる別の語
            r.proj  = VrInfo::Fisheye;
            r.angle = !rest.isEmpty() ? here : l.number && fits(next) ? next : l.angle;
        }
    }
    const bool fish = r.proj == VrInfo::Fisheye;
    const bool vr = any({"vr", "vr180", "180vr", "vr360", "360vr"});
    // 立体。lr・tb など短い目印は、VR か 3D と分かる語があるときだけ信じる
    const bool angle = any({"180", "360", "vr180", "180vr", "vr360", "360vr", "180x180", "360x180"});
    const bool sure = vr || angle || fish || any({"3d"});
    if      (any({"sbs", "hsbs", "fsbs", "halfsbs", "fullsbs"}) || (sure && any({"lr", "3dh", "lrf", "sbsf"}))) r.stereo = VR_SBS;
    else if (sure && any({"rl"}))                                                                         { r.stereo = VR_SBS; r.swapEyes = true; }
    else if (any({"htab", "ftab", "hou", "fou"}) || (sure && any({"tb", "ou", "tab", "3dv"})))              r.stereo = VR_TB;
    else if (sure && any({"bt"}))                                                                         { r.stereo = VR_TB; r.swapEyes = true; }
    else if (sure && any({"mono"}))                                                                         r.stereo = VR_MONO;
    if (any({"hsbs", "halfsbs", "htab", "hou"}))                       r.packed = 1;
    else if (any({"fsbs", "fullsbs", "ftab", "fou", "lrf", "sbsf"}))   r.packed = 0;
    if (fish) return r;
    if ((vr || angle) && any({"eac"}))                      { r.proj = VrInfo::Eac;  return r; }
    if (any({"cubemap"}) || ((vr || angle) && any({"cube"}))) { r.proj = VrInfo::Cube; return r; }
    // 投影。ただの番号（clip_360 など）を拾わないように、縦横比も合うときだけ
    const bool ok360 = isRatio(size, 2.0) || isRatio(size, 1.0) || isRatio(size, 4.0);
    const bool ok180 = isRatio(size, 2.0) || isRatio(size, 0.5) || (vr && isRatio(size, 1.0));
    if      (any({"vr180", "180vr", "180x180"}) || (any({"180"}) && (r.stereo > 0 || vr || ok180))) r.proj = VrInfo::Half180;
    else if (any({"vr360", "360vr", "360x180"}) || (any({"360"}) && (r.stereo > 0 || vr || ok360))) r.proj = VrInfo::Full360;
    return r;
}

// 名前。english = 動画情報（英語で出す）
static QString projName(const VrInfo& i, bool english = false)
{
    switch (i.proj) {
    case VrInfo::Full360: return QStringLiteral("360°");
    case VrInfo::Half180: return QStringLiteral("180°");
    case VrInfo::Partial: return QStringLiteral("%1°").arg(qRound((1.0 - i.left - i.right) * 360.0));
    case VrInfo::Fisheye: return (english ? QStringLiteral("Fisheye %1°") : QStringLiteral("魚眼 %1°")).arg(qRound(i.angle));
    case VrInfo::Cube:    return english ? QStringLiteral("Cubemap") : QStringLiteral("キューブマップ");
    case VrInfo::Eac:     return QStringLiteral("EAC");
    default:              return QString();
    }
}
static QString stereoName(int s)
{
    return s == VR_SBS ? QStringLiteral("左右") : s == VR_TB ? QStringLiteral("上下") : QStringLiteral("なし");
}

// 「その他」の選択肢。angle = 魚眼の角度（0 = 魚眼ではない）
static const struct OtherPick { int pick; int angle; const char* text; } kOtherPicks[] = {
    { VR_PICK_FISH180, 180, "魚眼 180°" },
    { VR_PICK_FISH190, 190, "魚眼 190°（Canon RF5.2mm など）" },
    { VR_PICK_FISH200, 200, "魚眼 200°（MKX200 など）" },
    { VR_PICK_FISH220, 220, "魚眼 220°（VRCA220 など）" },
    { VR_PICK_CUBE,      0, "キューブマップ" },
    { VR_PICK_EAC,       0, "EAC（YouTube）" },
};
QVariantList vrOtherPicks()
{
    QVariantList l;
    for (const OtherPick& p : kOtherPicks) l << QVariantMap{ { "text", QString::fromUtf8(p.text) }, { "value", p.pick } };
    return l;
}

// 手で選んだ投影で上書きする
static void applyPick(VrInfo& p, int pick)
{
    switch (pick) {
    case VR_PICK_AUTO: return;
    case VR_PICK_OFF:  p.proj = VrInfo::Flat;    return;
    case VR_PICK_360:  p.proj = VrInfo::Full360; return;
    case VR_PICK_180:  p.proj = VrInfo::Half180; return;
    case VR_PICK_CUBE:   // ファイルの記載がキューブマップなら、書いてある向きと余白は残す
        if (p.proj != VrInfo::Cube) { p.poleTurn = false; p.facePad = 0; }
        p.proj = VrInfo::Cube;
        return;
    case VR_PICK_EAC:  p.proj = VrInfo::Eac; return;
    default: break;
    }
    for (const OtherPick& o : kOtherPicks)
        if (o.pick == pick && o.angle > 0) { p.proj = VrInfo::Fisheye; p.angle = o.angle; }
}

static void setProjection(VrSource& s, const VrInfo& p)
{
    switch (p.proj) {
    case VrInfo::Fisheye:
        s.proj = VR_FISHEYE;
        s.lonSpan = s.latSpan = float(p.angle * kVrPi / 180.0);
        s.lonLeft = -0.5f * s.lonSpan;
        s.latTop  =  0.5f * s.latSpan;
        return;
    case VrInfo::Cube:
        s.proj = VR_CUBE;
        s.poleTurn = p.poleTurn ? 1 : 0;
        s.facePad  = float(p.facePad);
        return;
    case VrInfo::Eac:
        s.proj = VR_EAC;
        return;
    case VrInfo::Full360:
        s.proj = VR_EQUIRECT;
        return;                              // 範囲は既定（全周）のまま
    case VrInfo::Half180:
        s.proj = VR_EQUIRECT;
        s.lonLeft = -0.5f * kVrPi;
        s.lonSpan = kVrPi;
        return;
    case VrInfo::Partial:
        s.proj = VR_EQUIRECT;
        s.lonLeft = float((p.left * 2.0 - 1.0) * kVrPi);
        s.lonSpan = float((1.0 - p.left - p.right) * 2.0 * kVrPi);
        s.latTop  = float((0.5 - p.top) * kVrPi);
        s.latSpan = float((1.0 - p.top - p.bottom) * kVrPi);
        return;
    default:                                 // Flat・分からない: 展開しない
        return;
    }
}

// 縦横比から立体の並びを推す（見回す形式だけ。分からなければ VR_MONO）
static int stereoFromRatio(int proj, const QSize& size)
{
    double one = 0;   // 片目の絵の縦横比
    switch (proj) {
    case VrInfo::Full360: one = 2.0; break;
    case VrInfo::Half180: one = 1.0; break;
    case VrInfo::Cube:    one = 1.5; break;
    case VrInfo::Fisheye: {   // 円が 1 つ。撮ったままのものは 1:1 からずれるので、ゆるく見る
        const double a = size.height() > 0 ? double(size.width()) / size.height() : 1.0;
        return a > 1.5 ? VR_SBS : a < 0.67 ? VR_TB : VR_MONO;
    }
    default: return VR_MONO;   // 一部だけの正距円筒・EAC: 片目の縦横比が決まらない
    }
    return isRatio(size, one * 2.0) ? VR_SBS : isRatio(size, one * 0.5) ? VR_TB : VR_MONO;
}

VrResult vrResolve(const VrInfo& file, const VrInfo& name, const VrChoice& pick, const QSize& size)
{
    const QString inFile = QStringLiteral("ファイルの記載: "), inName = QStringLiteral("ファイル名: ");
    VrResult r;
    VrSource& s = r.source;

    // ---- 投影 ----
    VrInfo p;   // 使うもの
    if (file.proj != VrInfo::ProjUnknown) {
        p = file;
        if (file.proj != VrInfo::Flat) r.projFrom = inFile + projName(file);
    } else if (!file.unsupported.isEmpty()) {
        r.projFrom = inFile + file.unsupported + QStringLiteral("（未対応）");
    } else if (name.proj != VrInfo::ProjUnknown) {
        p = name;
        r.projFrom = inName + projName(name);
    }
    applyPick(p, pick.proj);
    setProjection(s, p);

    // ---- 立体の並び ----
    int stereo = VR_MONO, packed = -1;
    bool swap = false;
    if (file.stereo >= 0) {
        stereo = file.stereo; swap = file.swapEyes; packed = name.packed;
        r.stereoFrom = inFile + stereoName(stereo);
    } else if (file.multiview) {   // 並べてあるのではなく層に分かれている。名前の LR などは並びを表さない
        r.stereoFrom = inFile + QStringLiteral("MV-HEVC");
    } else if (name.stereo >= 0) {
        stereo = name.stereo; swap = name.swapEyes; packed = name.packed;
        r.stereoFrom = inName + stereoName(stereo);
    } else {
        stereo = stereoFromRatio(p.proj, size);
        if (stereo != VR_MONO) r.stereoFrom = QStringLiteral("縦横比から: ") + stereoName(stereo);
    }
    int want = stereo;
    if      (pick.stereo == VR_STEREO_NONE) want = VR_MONO;
    else if (pick.stereo == VR_STEREO_SBS)  want = VR_SBS;
    else if (pick.stereo == VR_STEREO_TB)   want = VR_TB;
    else if (pick.proj == VR_PICK_OFF)      want = VR_MONO;   // オフ = 展開も切り出しもしない元の画像
    if (want != stereo) { swap = false; packed = -1; }        // 読み取った「右目が先」「半分に縮めた」は、読み取った並びのもの
    s.stereo = want;
    if (s.stereo != VR_MONO) {
        s.eye = pick.eye ? 1 : 0;
        s.swapEyes = swap ? 1 : 0;
        if (!s.sphere()) {   // 縮めて並べてあるか: 片目がそのままだと細長すぎる・平たすぎるなら縮めてある
            const double eye = size.height() > 0 ? double(size.width()) / size.height() * (s.stereo == VR_SBS ? 0.5 : 2.0) : 1.0;
            s.packed = packed >= 0 ? packed : s.stereo == VR_SBS ? eye < 1.2 : eye > 2.6;
        }
    }

    // ---- 動画情報 ----
    QStringList info;
    if (s.on()) info << (s.sphere() ? projName(p, true) : QStringLiteral("3D"));
    if (s.stereo != VR_MONO) {
        info << (s.stereo == VR_SBS ? QStringLiteral("SBS") : QStringLiteral("Top-Bottom")) + (s.packed ? QStringLiteral(" (half)") : QString())
             << (s.eye ? QStringLiteral("Right eye") : QStringLiteral("Left eye"));
    }
    if (file.multiview) info << QStringLiteral("MV-HEVC (base view)");
    r.text = info.join(QStringLiteral(" · "));
    return r;
}

// 名前だけから読める形式が want と同じか。面の向き・余白は名前に書けないので見ない
static bool nameTells(const QString& base, const VrSource& want, const QSize& size)
{
    const VrSource s = vrResolve(VrInfo(), vrFromName(base, size), VrChoice(), size).source;
    auto near1 = [](float a, float b) { return std::fabs(a - b) < 0.01f; };   // 約 0.5°
    return s.proj == want.proj && s.stereo == want.stereo
        && (s.stereo == VR_MONO || (s.swapEyes == want.swapEyes && s.packed == want.packed))
        && near1(s.lonLeft, want.lonLeft) && near1(s.lonSpan, want.lonSpan)
        && near1(s.latTop, want.latTop) && near1(s.latSpan, want.latSpan);
}

QString vrNameMark(const QString& base, const VrSource& want, const QSize& size)
{
    if (!want.on() || nameTells(base, want, size)) return QString();
    QStringList projs;
    switch (want.proj) {
    case VR_EQUIRECT:
        if (want.fullTurn()) projs << QStringLiteral("_360") << QStringLiteral("_VR360");   // 後のほうは、縦横比が普通と違うとき
        else                 projs << QStringLiteral("_180") << QStringLiteral("_VR180");
        break;
    case VR_FISHEYE: projs << QStringLiteral("_fisheye%1").arg(qRound(want.lonSpan * 180.0 / kVrPi)); break;
    case VR_CUBE:    projs << QStringLiteral("_cubemap") << QStringLiteral("_VR_cubemap"); break;   // 後のほうは、短い目印（_RL など）を効かせるとき
    case VR_EAC:     projs << QStringLiteral("_360_EAC"); break;
    default:         projs << QString() << QStringLiteral("_3D"); break;
    }
    QStringList stereos;
    if (want.stereo == VR_MONO)     stereos << QString() << QStringLiteral("_mono");   // 縦横比から立体と読まれるとき
    else if (want.stereo == VR_SBS) stereos << (want.swapEyes ? QStringLiteral("_RL") : QStringLiteral("_LR"))
                                            << (want.packed ? QStringLiteral("_HSBS") : QStringLiteral("_FSBS"));
    else                            stereos << (want.swapEyes ? QStringLiteral("_BT") : QStringLiteral("_TB"))
                                            << (want.packed ? QStringLiteral("_HTAB") : QStringLiteral("_FTAB"));
    for (const QString& p : projs)
        for (const QString& s : stereos)
            if (nameTells(base + p + s, want, size)) return p + s;
    return QString();
}
