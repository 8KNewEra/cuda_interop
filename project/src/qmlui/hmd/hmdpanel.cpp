#include "src/qmlui/hmd/hmdpanel.h"

#include <QFont>
#include <QFontMetrics>
#include <QPainter>
#include <QPainterPath>
#include <algorithm>
#include <cmath>

namespace {
// 色は Theme.qml と同じ
const QColor kPanel(20, 22, 25, 240), kBorder(0x2A, 0x2E, 0x35), kHover(0x2E, 0x33, 0x3A), kTrack(0x3A, 0x3F, 0x47);
const QColor kText(0xE8, 0xEA, 0xED), kMuted(0x9B, 0xA3, 0xAE), kFaint(0x4A, 0x50, 0x59), kAccent(0x4F, 0xD1, 0xC5), kInk(0x06, 0x20, 0x1D), kSlow(0xF2, 0xA5, 0x41);
constexpr double kBarL = 160, kBarR = HmdPanel::kW - 160, kBarY = 140;   // シークバー
constexpr qint64 kMoveNs = 100'000'000, kHoldNs = 500'000'000;

QFont font(int px, bool bold = false)
{
    QFont f(QStringLiteral("Yu Gothic UI"));
    f.setPixelSize(px);
    if (bold) f.setWeight(QFont::DemiBold);
    return f;
}

QString timeText(int seconds, bool hours)
{
    const int s = std::max(0, seconds);
    return hours ? QString::asprintf("%d:%02d:%02d", s / 3600, s / 60 % 60, s % 60) : QString::asprintf("%02d:%02d", s / 60, s % 60);
}

QPainterPath triangle(QPointF c, double w, double h)   // w が負なら左向き
{
    QPainterPath p(QPointF(c.x() - w / 2, c.y() - h / 2));
    p.lineTo(c.x() - w / 2, c.y() + h / 2);
    p.lineTo(c.x() + w / 2, c.y());
    p.closeSubpath();
    return p;
}
} // namespace

QRectF HmdPanel::rect(Item item)
{
    auto box = [](double cx, double w, double h) { return QRectF(cx - w / 2, 272 - h / 2, w, h); };
    const double m = kW / 2.0;
    switch (item) {
    case Prev:    return box(m - 290, 110, 110);
    case Back:    return box(m - 160, 110, 110);
    case Play:    return box(m, 150, 120);
    case Forward: return box(m + 160, 110, 110);
    case Next:    return box(m + 290, 110, 110);
    case Audio:   return QRectF(kW - 226, 232, 194, 80);
    case Seek:    return QRectF(kBarL - 24, kBarY - 36, kBarR - kBarL + 48, 72);
    default:      return QRectF();
    }
}

bool HmdPanel::enabled(Item item) const
{
    switch (item) {
    case Prev:  return player_.prev;
    case Next:  return player_.next;
    case Audio: return true;
    case Seek:  return player_.seekable && player_.last > player_.first;
    case None:  return false;
    default:    return player_.seekable;
    }
}

HmdPanel::Item HmdPanel::hit(QPointF at) const
{
    for (Item i : { Prev, Back, Play, Forward, Next, Audio, Seek }) if (enabled(i) && rect(i).contains(at)) return i;
    return None;
}

int HmdPanel::frameAt(double x) const
{
    const double t = std::clamp((x - kBarL) / (kBarR - kBarL), 0.0, 1.0);
    return player_.first + int(std::lround(t * (player_.last - player_.first)));
}

int HmdPanel::shownFrame(qint64 nowNs) const
{
    return dragging_ || nowNs < holdUntil_ ? dragFrame_ : player_.frame;
}

void HmdPanel::setRate(int hmd, bool hmdSlow, int video, bool videoSlow)
{
    hmd_ = hmd;
    hmdSlow_ = hmdSlow;
    video_ = video;
    videoSlow_ = videoSlow;
}

HmdPanel::Action HmdPanel::pointer(bool on, QPointF at, bool down, bool pressed, qint64 nowNs)
{
    if (dragging_ && !enabled(Seek)) dragging_ = false;   // つかんでいる間にファイルが変わった
    if (dragging_) {
        hover_ = Seek;
        if (down) { dragFrame_ = frameAt(at.x()); return {}; }   // 離したコマの位置は使わない（離すときに手がぶれる）
        dragging_ = false;
        holdUntil_ = nowNs + kHoldNs;
        return { Seek, dragFrame_ };
    }
    hover_ = on ? hit(at) : None;
    if (!pressed || hover_ == None) return {};
    if (hover_ == Seek) { dragging_ = true; dragFrame_ = frameAt(at.x()); return {}; }
    return { hover_ };
}

bool HmdPanel::paint(QImage& image, qint64 nowNs)
{
    Look k;
    k.player = player_;
    k.player.frame = 0;   // 位置は、つまみと秒で見る
    k.hover = hover_;
    k.dragging = dragging_;
    k.hmd = hmd_;
    k.hmdSlow = hmdSlow_;
    k.video = video_;
    k.videoSlow = videoSlow_;
    const int frame = shownFrame(nowNs), range = player_.last - player_.first;
    k.knob = range > 0 ? int(std::lround((kBarR - kBarL) * std::clamp(double(frame - player_.first) / range, 0.0, 1.0))) : 0;
    k.second = player_.fps > 0 ? int(frame / player_.fps) : 0;
    if (drawnNs_ && k == drawn_) return false;
    Look still = k;   // 再生で動く分だけの違いか
    still.knob = drawn_.knob;
    still.second = drawn_.second;
    if (drawnNs_ && !dragging_ && still == drawn_ && nowNs - drawnNs_ < kMoveNs) return false;
    draw(image, k, frame);
    drawn_ = k;
    drawnNs_ = nowNs;
    return true;
}

void HmdPanel::draw(QImage& image, const Look& k, int frame) const
{
    if (image.size() != QSize(kW, kH) || image.format() != QImage::Format_RGBA8888_Premultiplied) image = QImage(kW, kH, QImage::Format_RGBA8888_Premultiplied);
    image.fill(Qt::transparent);
    QPainter p(&image);
    p.setRenderHints(QPainter::Antialiasing | QPainter::TextAntialiasing);
    p.setPen(QPen(kBorder, 2));
    p.setBrush(kPanel);
    p.drawRoundedRect(QRectF(3, 3, kW - 6, kH - 6), 32, 32);

    // 上の段: 速さ（右）、ファイル名（左）
    p.setFont(font(24));
    double right = kW - 40;
    auto rate = [&](const QString& s, bool slow) {
        const double w = p.fontMetrics().horizontalAdvance(s);
        p.setPen(slow ? kSlow : kMuted);
        p.drawText(QRectF(right - w, 28, w + 2, 44), Qt::AlignLeft | Qt::AlignVCenter, s);
        right -= w + 28;
    };
    if (k.video >= 0) rate(QStringLiteral("動画 %1 fps").arg(k.video), k.videoSlow);
    if (k.hmd > 0) rate(QStringLiteral("HMD %1 fps").arg(k.hmd), k.hmdSlow);
    p.setFont(font(30, true));
    const QRectF name(40, 28, right - 40 - 12, 44);
    const bool open = !player_.name.isEmpty();
    p.setPen(open ? kText : kMuted);
    p.drawText(name, Qt::AlignLeft | Qt::AlignVCenter, p.fontMetrics().elidedText(open ? player_.name : QStringLiteral("ファイルを開いていません"), Qt::ElideMiddle, int(name.width())));

    // シークバーと時刻
    if (enabled(Seek)) {
        const bool hot = k.hover == Seek;
        const double h = hot ? 12 : 8;
        p.setPen(Qt::NoPen);
        p.setBrush(kTrack);
        p.drawRoundedRect(QRectF(kBarL, kBarY - h / 2, kBarR - kBarL, h), h / 2, h / 2);
        p.setBrush(kAccent);
        if (k.knob > 0) p.drawRoundedRect(QRectF(kBarL, kBarY - h / 2, k.knob, h), h / 2, h / 2);
        p.setBrush(kText);
        const double r = hot ? 17 : 12;
        p.drawEllipse(QPointF(kBarL + k.knob, kBarY), r, r);
        const double fps = player_.fps > 0 ? player_.fps : 1;
        const int end = int(player_.last / fps);
        p.setFont(font(28));
        p.setPen(k.dragging ? kAccent : kText);
        p.drawText(QRectF(24, kBarY - 24, kBarL - 24 - 28, 48), Qt::AlignRight | Qt::AlignVCenter, timeText(int(frame / fps), end >= 3600));
        p.setPen(kMuted);
        p.drawText(QRectF(kBarR + 28, kBarY - 24, 120, 48), Qt::AlignLeft | Qt::AlignVCenter, timeText(end, end >= 3600));
    }

    // ボタン
    auto ink = [&](Item i) { return enabled(i) ? kText : kFaint; };
    for (Item i : { Prev, Back, Forward, Next, Audio }) {
        if (k.hover != i) continue;
        p.setPen(Qt::NoPen);
        p.setBrush(kHover);
        p.drawRoundedRect(rect(i), 22, 22);
    }
    for (Item i : { Prev, Next }) {   // 縦棒と三角
        const QPointF c = rect(i).center();
        const double s = i == Next ? 1 : -1;
        p.setPen(Qt::NoPen);
        p.setBrush(ink(i));
        p.drawPath(triangle(c - QPointF(4 * s, 0), 30 * s, 40));
        p.drawRoundedRect(QRectF(c.x() + 17 * s - 3, c.y() - 20, 6, 40), 2, 2);
    }
    for (Item i : { Back, Forward }) {   // 回る矢印の中に 10
        const QPointF c = rect(i).center();
        const double s = i == Forward ? 1 : -1, r = 32;
        p.setBrush(Qt::NoBrush);
        p.setPen(QPen(ink(i), 5, Qt::SolidLine, Qt::RoundCap));
        const QRectF o(c.x() - r, c.y() - r, 2 * r, 2 * r);
        p.drawArc(o, 90 * 16, int(s * 300 * 16));   // 上から、矢印と反対の向きへ
        p.setPen(Qt::NoPen);
        p.setBrush(ink(i));
        p.drawPath(triangle(QPointF(c.x() + 6 * s, c.y() - r), 20 * s, 26));
        p.setPen(ink(i));
        p.setFont(font(26, true));
        p.drawText(o, Qt::AlignCenter, QStringLiteral("10"));
    }
    {
        const QRectF b = rect(Play);
        const bool can = enabled(Play);
        p.setPen(Qt::NoPen);
        p.setBrush(!can ? kHover : k.hover == Play ? kAccent.lighter(118) : kAccent);
        p.drawRoundedRect(b, 26, 26);
        p.setBrush(can ? kInk : kFaint);
        const QPointF c = b.center();
        if (player_.playing) {
            p.drawRoundedRect(QRectF(c.x() - 20, c.y() - 24, 14, 48), 3, 3);
            p.drawRoundedRect(QRectF(c.x() + 6, c.y() - 24, 14, 48), 3, 3);
        } else p.drawPath(triangle(c + QPointF(4, 0), 42, 52));
    }
    {   // 音の出力先
        const QRectF b = rect(Audio);
        const double x = b.left() + 32, y = b.center().y();
        QPainterPath s(QPointF(x - 14, y - 7));
        for (const QPointF& q : { QPointF(-6, -7), QPointF(4, -16), QPointF(4, 16), QPointF(-6, 7), QPointF(-14, 7) }) s.lineTo(x + q.x(), y + q.y());
        s.closeSubpath();
        p.setPen(Qt::NoPen);
        p.setBrush(kMuted);
        p.drawPath(s);
        p.setBrush(Qt::NoBrush);
        p.setPen(QPen(kMuted, 3, Qt::SolidLine, Qt::RoundCap));
        p.drawArc(QRectF(x - 6, y - 10, 20, 20), -50 * 16, 100 * 16);
        // Windows の名前は「ヘッドホン (機器の名前)」。せまいので機器の名前だけを、2 行まで
        const int l = player_.audio.indexOf(QLatin1Char('(')), r = player_.audio.lastIndexOf(QLatin1Char(')'));
        const QString name = l > 0 && r > l + 1 ? player_.audio.mid(l + 1, r - l - 1) : player_.audio;
        p.setFont(font(20));
        p.setPen(kText);
        const QRectF t(b.left() + 58, b.top() + 8, b.width() - 64, b.height() - 16);
        p.setClipRect(t);
        p.drawText(t, Qt::AlignLeft | Qt::AlignVCenter | Qt::TextWordWrap, name);
    }
}
