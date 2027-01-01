#include "src/qmlui/hmd/hmdcontrols.h"
#include "cuda_kernels/vr_view.h"

#include <algorithm>
#include <cmath>

namespace {
constexpr float  kDist = 1.3f, kWidth = 1.0f;                       // パネルまでと幅（m）。約 42°
constexpr float  kMeter = kWidth / HmdPanel::kW;                    // 絵の 1 画素の大きさ（m）
constexpr float  kBelow = 0.40f;                                    // 正面より下げる角度（ラジアン。約 23°）
constexpr float  kLevel = 0.6f;                                     // 頭の上下がこれより小さければ、水平を正面とみなす（大きければ、寝て見ている）
constexpr float  kRay = 0.6f;                                       // 何にも当たらないレーザーの長さ（m）
constexpr qint64 kHideNs = 4'000'000'000, kSettingHideNs = 10'000'000'000, kFilesHideNs = 20'000'000'000;
constexpr double kStill = 8;                                        // これより小さい動き（画素）は、置いてあるコントローラーのぶれとみなす

XrVector3f add(const XrVector3f& a, const XrVector3f& b, float k) { return { a.x + b.x * k, a.y + b.y * k, a.z + b.z * k }; }
float dot(const XrVector3f& a, const XrVector3f& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

struct Basis { XrVector3f right, up, forward; };   // OpenXR の座標（y が上、前は -z）
Basis basisOf(const XrQuaternionf& q)
{
    const VrAxes a = vrPoseAxes(q.x, q.y, q.z, q.w, 0);   // z だけ逆
    return { { a.rx, a.ry, -a.rz }, { -a.dx, -a.dy, a.dz }, { a.fx, a.fy, -a.fz } };
}
} // namespace

// 今見ている方の、少し下に置く
//   設定やファイル一覧の開け閉めでは、板を動かさず絵だけ替える（いつも一番高い板を出し、使わない下の方は透明）。
//   板の位置と大きさも変えると、HMD では絵より先に効くことがあり、閉じるときに前の絵が一瞬上へ動いて見えた（PICO 4 Ultra）
void HmdControls::place(const HmdSession::Frame& f)
{
    const XrVector3f d = basisOf(f.eye[0].pose.orientation).forward;
    const float yaw = std::atan2(d.x, -d.z), look = std::asin(std::clamp(d.y, -1.0f, 1.0f));
    const float pitch = std::max((std::fabs(look) > kLevel ? look : 0.0f) - kBelow, -1.4f);
    const float cy = std::cos(yaw), sy = std::sin(yaw), cp = std::cos(pitch), sp = std::sin(pitch);
    placedYaw_ = yaw;
    placedHead_ = f.head();
    const XrVector3f center = add(f.head(), { sy * cp, sp, -cy * cp }, kDist);   // 閉じているとき（kH）のまん中
    // 縦軸で yaw、その後に横軸で pitch だけ回す（板の表は +z で、頭を向く）
    const float a = -0.5f * yaw, b = 0.5f * pitch;
    overlay_.pose.orientation = { std::cos(a) * std::sin(b), std::sin(a) * std::cos(b), -std::sin(a) * std::sin(b), std::cos(a) * std::cos(b) };
    overlay_.w = kWidth;
    overlay_.h = HmdPanel::kTallest * kMeter;
    overlay_.pose.position = add(center, basisOf(overlay_.pose.orientation).up, -0.5f * (HmdPanel::kTallest - HmdPanel::kH) * kMeter);   // 上の辺をそろえる
}

void HmdControls::keep(qint64 nowNs)
{
    hideAt_ = nowNs + (panel.files() ? kFilesHideNs : panel.setting() ? kSettingHideNs : kHideNs);
}

void HmdControls::close()
{
    open_ = ready_ = forAlert_ = untouched_ = false;
    panel.release();
}

HmdPanel::Action HmdControls::openFiles(const HmdSession::Frame& f, qint64 nowNs)
{
    if (open_) return {};
    place(f);
    open_ = untouched_ = true;
    const HmdPanel::Action act = panel.openFiles();
    keep(nowNs);
    return act;
}

bool HmdControls::follow(const HmdSession::Frame& f, qint64 nowNs)
{
    if (!open_ || !untouched_) return false;
    const XrVector3f d = basisOf(f.eye[0].pose.orientation).forward, head = f.head();
    const float yaw = std::atan2(d.x, -d.z);
    auto moved = [&](float fromYaw, const XrVector3f& from, float angle, float dist) {
        const XrVector3f v = add(head, from, -1);
        return std::fabs(std::remainder(yaw - fromYaw, 2 * kVrPi)) > angle || dot(v, v) > dist * dist;
    };
    if (moved(stillYaw_, stillHead_, 0.07f, 0.05f)) {   // 4°・5 cm
        stillYaw_ = yaw;
        stillHead_ = head;
        stillNs_ = nowNs;
    }
    return nowNs - stillNs_ > 400'000'000 && moved(placedYaw_, placedHead_, 0.52f, 0.25f);   // 30°（板の端を見る向きより外）・25 cm
}

HmdPanel::Action HmdControls::update(const HmdSession& session, const HmdSession::Frame& f, bool recentered, qint64 nowNs)
{
    HmdPanel::Action act;
    overlay_.ray = overlay_.dot = false;
    if (!session.visible()) close();
    else if (f.draw) {
        bool pressed = session.hand(hand_).pressed;
        if (session.hand(1 - hand_).pressed && !panel.dragging()) {   // もう片方で引いた: そちらへ持ち替える
            hand_ = 1 - hand_;
            pressed = !open_;                                         //   持ち替えただけでは押さない
            keep(nowNs);
        }
        if (session.hand(0).pressed || session.hand(1).pressed) untouched_ = false;
        const HmdSession::Hand& h = session.hand(hand_);
        const bool alert = panel.alerting(), fresh = alert && panel.alertRev() != alertRev_;
        if (forAlert_ && !alert) close();   // PC の画面で閉じた
        if (open_ && (recentered || fresh)) place(f);   // 知らせは、前に出した所が見えていないかもしれないので、今見ている方へ
        if (fresh) pressed = false;                     // 出たとたんに押されないように
        alertRev_ = panel.alertRev();
        if (!open_ && (pressed || alert)) {
            forAlert_ = alert;
            place(f);
            open_ = true;
            pressed = false;
            keep(nowNs);
        }
        if (open_) {
            bool on = false;
            QPointF at;
            if (h.tracked) {
                const Basis b = basisOf(overlay_.pose.orientation);
                const Basis aim = basisOf(h.aim.orientation);
                const float down = float(rayDown) * kVrPi / 180;
                const XrVector3f from = h.aim.position, dir = add(add({}, aim.forward, std::cos(down)), aim.up, -std::sin(down));
                const float facing = dot(dir, b.forward);   // 板の裏へ向かう向き
                const float t = facing > 0.05f ? dot(add(overlay_.pose.position, from, -1), b.forward) / facing : -1;
                overlay_.ray = true;
                overlay_.from = from;
                overlay_.to = add(from, dir, kRay);
                if (t > 0) {
                    const XrVector3f hit = add(from, dir, t), v = add(hit, overlay_.pose.position, -1);
                    at = { (dot(v, b.right) / kWidth + 0.5) * HmdPanel::kW, (0.5 - dot(v, b.up) / overlay_.h) * HmdPanel::kTallest };
                    on = QRectF(0, 0, HmdPanel::kW, panel.height()).contains(at);   // 透明な所は板の外
                    if (on) { overlay_.dot = true; overlay_.to = hit; }
                } else if (panel.dragging()) at = moved_;
            } else if (panel.dragging()) at = moved_;
            const bool grabbed = panel.dragging();
            act = panel.pointer(on, at, h.down, pressed, nowNs);
            if (act.item == HmdPanel::AlertOk && forAlert_) close();
            else if (panel.alerting()) keep(nowNs);
            else if (pressed && !on) close();
            else if (grabbed || pressed || (on && std::hypot(at.x() - moved_.x(), at.y() - moved_.y()) > kStill)) {
                moved_ = at;
                keep(nowNs);
            }
            if (nowNs > hideAt_ && !(panel.files() && !panel.hasVideo())) close();   // 動画が無いときの一覧は、選ぶまで残す
        }
    }
    overlay_.show = open_ && ready_;
    return act;
}

bool HmdControls::paint(HmdSession& session, qint64 nowNs, std::string& error)
{
    if (!open_) return true;
    if (panel.paint(image_, nowNs)) {
        straight_ = image_.convertToFormat(QImage::Format_RGBA8888);
        if (!session.submitPanel(straight_.constBits(), int(straight_.bytesPerLine()), error)) return false;
    }
    ready_ = true;
    return true;
}
