// ==============================================================
// VR 素材と立体（左右・上下に 2 枚並べたもの）の表示: 画面の位置 → 元画像の位置
//   画像全体（向きを直した後）から片目の範囲を取り、その中を
//     VR_FLAT      : そのまま映す（3D 映画の片目など。縮めて詰めたものは伸ばす）
//     それ以外     : 見回す形式。見る向きから見た平らな絵にする
//       VR_EQUIRECT 正距円筒（360° / 180° / その一部）
//       VR_FISHEYE  魚眼（等距離射影: 中心からの距離が角度に比例。片目の範囲いっぱいの円）
//       VR_CUBE     キューブマップ（3×2・6×1・1×6。並びは 右 左 上 / 下 前 後）
//       VR_EAC      YouTube の EAC（左 前 右 / 下 後 上。面の中は角度に比例、下の段は横倒し、まわり 2 画素は余白）
//   display_view.cu（画面）と、スポイト・画面の大きさ・見回しのかけ直し（CPU）で共用
//   使い方: vrArgs（素材と画像の大きさ）→ 見回す形式なら vrAim（見る向き）→ 画素ごとに vrUnproject
//     形式を足すときは vrUnproject に式を足す
//   HMD では、頭の姿勢から vrPoseAxes、画角から vrAimFov。平らな映像は、部屋に置いたスクリーンに映す（VR_SCREEN。vrScreen）
//   docs/IMG_PROCESS_CORE.md 8.2
// ==============================================================
#ifndef VR_VIEW_H
#define VR_VIEW_H

#include <math.h>
#include "orientation.h"   // turnToSource

#ifdef __CUDACC__
#define VR_HD __host__ __device__ __forceinline__
#else
#define VR_HD inline
#endif

enum VrProj   { VR_FLAT = 0, VR_EQUIRECT, VR_FISHEYE, VR_CUBE, VR_EAC, VR_SCREEN };   // VR_SCREEN は VrArgs だけ（HMD）
enum VrStereo { VR_MONO = 0, VR_SBS = 1, VR_TB = 2 };   // 1 枚 / 左右に並ぶ / 上下に並ぶ

constexpr float kVrPi = 3.14159265358979f;
constexpr float kVrFovMin = 20.0f, kVrFovMax = 120.0f, kVrFovDefault = 75.0f;   // 縦の画角（度）

// 素材の形式
struct VrSource
{
    int   proj = VR_FLAT;
    int   stereo = VR_MONO;
    int   eye = 0;            // 0 = 左目、1 = 右目
    int   swapEyes = 0;       // 右目が先（左・上）にある
    int   packed = 0;         // 並べる向きに半分に縮めてある（VR_FLAT のときだけ使う）
    // 片目の絵が覆う範囲（ラジアン。経度は右が正・正面が 0、緯度は上が正）。VR_FISHEYE は lonSpan = latSpan = 円の直径の角度
    float lonLeft = -kVrPi, lonSpan = 2.0f * kVrPi, latTop = 0.5f * kVrPi, latSpan = kVrPi;
    // VR_CUBE
    int   poleTurn = 0;       // 上下の面が 180° 回っている（ファイルに書かれた Google の並び。0 = FFmpeg の v360・Facebook の並び）
    float facePad = 0;        // 面のまわりの余白（画素）

    bool on()     const { return proj != VR_FLAT || stereo != VR_MONO; }
    bool sphere() const { return proj != VR_FLAT; }                  // 見回す形式（球の内側に貼った絵）
    bool fullTurn() const { return lonSpan > 2.0f * kVrPi - 1e-3f; }  // 左右に一周している
    bool operator==(const VrSource& o) const
    {
        return proj == o.proj && stereo == o.stereo && eye == o.eye && swapEyes == o.swapEyes && packed == o.packed
            && lonLeft == o.lonLeft && lonSpan == o.lonSpan && latTop == o.latTop && latSpan == o.latSpan
            && poleTurn == o.poleTurn && facePad == o.facePad;
    }
    // 片目の範囲（w × h の画像の画素）
    void eyeRect(float w, float h, float& x, float& y, float& ew, float& eh) const
    {
        const float second = (eye != 0) != (swapEyes != 0) ? 1.0f : 0.0f;
        ew = stereo == VR_SBS ? w * 0.5f : w;
        eh = stereo == VR_TB  ? h * 0.5f : h;
        x = stereo == VR_SBS ? second * ew : 0.0f;
        y = stereo == VR_TB  ? second * eh : 0.0f;
    }
};

// 見ている向き（度。yaw は右が正、pitch は上が正）と縦の画角
struct VrLook
{
    float yaw = 0, pitch = 0, fov = kVrFovDefault;
    bool operator==(const VrLook& o) const { return yaw == o.yaw && pitch == o.pitch && fov == o.fov; }
};

// 見る向きの座標軸（長さ 1。x 右・y 上・z 前。前 = 素材の正面）
struct VrAxes
{
    float rx = 1, ry = 0, rz = 0;    // 絵の右
    float dx = 0, dy = -1, dz = 0;   // 絵の下
    float fx = 0, fy = 0, fz = 1;    // 絵の奥
};
inline VrAxes vrAxes(const VrLook& l)
{
    const float d = kVrPi / 180.0f;
    const float sy = sinf(l.yaw * d), cy = cosf(l.yaw * d), sp = sinf(l.pitch * d), cp = cosf(l.pitch * d);
    VrAxes a;
    a.rx = cy;       a.ry = 0.0f; a.rz = -sy;
    a.dx = sp * sy;  a.dy = -cp;  a.dz = sp * cy;
    a.fx = cp * sy;  a.fy = sp;   a.fz = cp * cy;
    return a;
}

// カーネルに渡す値（vrArgs・vrAim で作る）
struct VrArgs
{
    int   on = 0, proj = VR_FLAT;
    float ex = 0, ey = 0, ew = 0, eh = 0;       // 片目の範囲（向きを直した画像の画素）
    float kx = 1, ky = 1;                       // VR_FLAT: 画面側の 1 画素が片目の何画素か
    float cx = 0, cy = 0;                       // 見回す形式: 見る向きの正面が来る位置（出力の画素）
    VrAxes ray;                                 //   視線の向き = f + r・(px − cx) + d・(py − cy)。r・d は 1 画素の分（焦点距離で割ってある）
    float lonLeft = 0, latTop = 0;
    float pxLon = 0, pxLat = 0;                 // 1 ラジアンが片目の何画素か
    int   wrap = 0;                             // 左右の端がつながる（一周している）
    int   edge = 0;                             // 映像の無い向きがある
    int   cols = 3, rows = 2;                   // VR_CUBE: 面の並び
    int   poleTurn = 0;
    float facePad = 0;
    int   lying = 0;                            // VR_EAC: 片目が左へ 90° 倒してある（YouTube の左右の立体）
    float ox = 0, oy = 0, oz = 0;               // VR_SCREEN: 目の位置（m。x 右・y 上・z 前）
    float dist = 0, halfW = 0, halfH = 0;       //   スクリーンまでの距離と、幅・高さの半分（m）
};

// 縦の画角 fov（度）で高さ h の絵の焦点距離（画素）
inline float vrFocal(float fov, float h) { return h * 0.5f / tanf(fov * 0.5f * kVrPi / 180.0f); }

// imgW × imgH: 向きを直した画像、dispW × dispH: VR_FLAT を映す大きさ（片目の絵。縮めて並べたものは伸ばした後）
inline VrArgs vrArgs(const VrSource& s, float imgW, float imgH, float dispW, float dispH)
{
    VrArgs a;
    if (!s.on()) return a;
    a.on = 1;
    a.proj = s.proj;
    s.eyeRect(imgW, imgH, a.ex, a.ey, a.ew, a.eh);
    a.kx = a.ew / dispW;
    a.ky = a.eh / dispH;
    if (!s.sphere()) return a;
    a.lonLeft = s.lonLeft;
    a.latTop  = s.latTop;
    a.pxLon = a.ew / s.lonSpan;
    a.pxLat = a.eh / s.latSpan;
    a.wrap  = s.proj == VR_EQUIRECT && s.fullTurn() ? 1 : 0;
    a.edge  = s.proj == VR_FISHEYE || (s.proj == VR_EQUIRECT && !a.wrap) ? 1 : 0;
    if (a.ew > a.eh * 4.0f)      { a.cols = 6; a.rows = 1; }
    else if (a.eh > a.ew * 3.0f) { a.cols = 1; a.rows = 6; }
    a.poleTurn = s.poleTurn;
    a.facePad  = fminf(s.facePad, 0.25f * fminf(a.ew / float(a.cols), a.eh / float(a.rows)));
    a.lying    = s.proj == VR_EAC && s.stereo == VR_SBS ? 1 : 0;
    return a;
}

// 見る向きを決める。cx, cy = 正面が来る位置、focal = 焦点距離（どちらも出力の画素）
inline void vrAim(VrArgs& a, const VrAxes& x, float cx, float cy, float focal)
{
    const float k = 1.0f / focal;
    a.cx = cx;
    a.cy = cy;
    a.ray = x;
    a.ray.rx *= k; a.ray.ry *= k; a.ray.rz *= k;
    a.ray.dx *= k; a.ray.dy *= k; a.ray.dz *= k;
}

// ---- HMD ----
// 頭の姿勢（四元数。OpenXR の向き: x 右・y 上・−z 前）→ 見る向きの座標軸。yaw = 正面にした向き（ラジアン。右が正）
inline VrAxes vrPoseAxes(float qx, float qy, float qz, float qw, float yaw)
{
    const float c = cosf(yaw), s = sinf(yaw);
    auto turn = [&](float vx, float vy, float vz, float& ox, float& oy, float& oz) {
        const float tx = 2.0f * (qy * vz - qz * vy), ty = 2.0f * (qz * vx - qx * vz), tz = 2.0f * (qx * vy - qy * vx);
        const float x = vx + qw * tx + qy * tz - qz * ty;
        const float y = vy + qw * ty + qz * tx - qx * tz;
        const float z = -(vz + qw * tz + qx * ty - qy * tx);
        ox = c * x - s * z;
        oy = y;
        oz = s * x + c * z;
    };
    VrAxes a;
    turn(1, 0, 0, a.rx, a.ry, a.rz);
    turn(0, -1, 0, a.dx, a.dy, a.dz);
    turn(0, 0, -1, a.fx, a.fy, a.fz);
    return a;
}
// 上下左右で違う画角（正接。左と下は負）で w × h の絵に描くときの vrAim
inline void vrAimFov(VrArgs& a, const VrAxes& x, float left, float right, float up, float down, float w, float h)
{
    const float kx = (right - left) / w, ky = (up - down) / h;
    a.cx = -left / kx;
    a.cy = up / ky;
    a.ray = x;
    a.ray.rx *= kx; a.ray.ry *= kx; a.ray.rz *= kx;
    a.ray.dx *= ky; a.ray.dy *= ky; a.ray.dz *= ky;
}
// 平らな映像（立体なら片目）を、正面 dist m に置いた幅 2·halfW・高さ 2·halfH のスクリーンに映す。(ox, oy, oz) は目の位置
inline VrArgs vrScreen(const VrSource& s, float imgW, float imgH, float ox, float oy, float oz, float dist, float halfW, float halfH)
{
    VrArgs a;
    a.on = 1;
    a.proj = VR_SCREEN;
    a.edge = 1;
    s.eyeRect(imgW, imgH, a.ex, a.ey, a.ew, a.eh);
    a.ox = ox; a.oy = oy; a.oz = oz;
    a.dist = dist; a.halfW = halfW; a.halfH = halfH;
    return a;
}

// 視線の向き（x 右・y 上・z 前）→ 面（0 右・1 左・2 上・3 下・4 前・5 後）と面の中の位置（-1..1。右・下が正）
//   上の面は手前（前）が下、下の面は手前が上
VR_HD int vrCubeFace(float x, float y, float z, float& s, float& t)
{
    const float ax = fabsf(x), ay = fabsf(y), az = fabsf(z);
    if (ay > ax && ay > az) {
        const float k = 1.0f / ay;
        s = x * k;
        t = y > 0.0f ? z * k : -z * k;
        return y > 0.0f ? 2 : 3;
    }
    if (ax > az) {
        const float k = 1.0f / ax;
        s = x > 0.0f ? -z * k : z * k;
        t = -y * k;
        return x > 0.0f ? 0 : 1;
    }
    const float k = 1.0f / fmaxf(az, 1e-20f);
    s = z > 0.0f ? x * k : -x * k;
    t = -y * k;
    return z > 0.0f ? 4 : 5;
}
VR_HD void vrCubeUv(const VrArgs& a, float x, float y, float z, float& u, float& v)
{
    float s, t;
    const int face = vrCubeFace(x, y, z, s, t);
    if (a.poleTurn && (face == 2 || face == 3)) { s = -s; t = -t; }
    const float fw = a.ew / float(a.cols), fh = a.eh / float(a.rows);
    u = fminf(fmaxf(a.facePad + (0.5f + 0.5f * s) * (fw - 2.0f * a.facePad), a.facePad + 0.5f), fw - a.facePad - 0.5f) + float(face % a.cols) * fw;   // 余白と隣の面は拾わない
    v = fminf(fmaxf(a.facePad + (0.5f + 0.5f * t) * (fh - 2.0f * a.facePad), a.facePad + 0.5f), fh - a.facePad - 0.5f) + float(face / a.cols) * fh;
}
VR_HD void vrEacUv(const VrArgs& a, float x, float y, float z, float& u, float& v)
{
    float s, t;
    int col = 1, row = 0;
    switch (vrCubeFace(x, y, z, s, t)) {
    case 0: col = 2; break;
    case 1: col = 0; break;
    case 2: { col = 2; row = 1; const float k = s; s = t;  t = -k; break; }
    case 3: { col = 0; row = 1; const float k = s; s = t;  t = -k; break; }
    case 5: { col = 1; row = 1; const float k = s; s = -t; t = k;  break; }
    default: break;
    }
    constexpr float pad = 2.0f;
    const float w = a.lying ? a.eh : a.ew, h = a.lying ? a.ew : a.eh;   // 起こした大きさ
    const float p = (atanf(s) * (2.0f / kVrPi) + 0.5f + float(col)) * (w - 2.0f * pad) / 3.0f + pad;
    const float q = (atanf(t) * (2.0f / kVrPi) + 0.5f) * (h * 0.5f - 2.0f * pad) + pad + float(row) * h * 0.5f;
    u = a.lying ? q : p;
    v = a.lying ? w - p : q;
}

// 出力の位置（画素の中心が i + 0.5）→ 片目の絵の位置（画素。左上原点）。映像の無い向きなら false（位置は外側のまま返す）
VR_HD bool vrUnproject(const VrArgs& a, float px, float py, float& u, float& v)
{
    const float sx = px - a.cx, sy = py - a.cy;
    const float x = a.ray.fx + a.ray.rx * sx + a.ray.dx * sy;
    const float y = a.ray.fy + a.ray.ry * sx + a.ray.dy * sy;
    const float z = a.ray.fz + a.ray.rz * sx + a.ray.dz * sy;
    if (a.proj == VR_SCREEN) {
        u = v = -1e6f;
        if (z <= 1e-4f || a.oz >= a.dist) return false;   // スクリーンの後ろ・後ろ向き
        const float t = (a.dist - a.oz) / z;
        u = (0.5f + 0.5f * (a.ox + x * t) / a.halfW) * a.ew;
        v = (0.5f - 0.5f * (a.oy + y * t) / a.halfH) * a.eh;
        return u >= 0.0f && u <= a.ew && v >= 0.0f && v <= a.eh;
    }
    if (a.proj == VR_CUBE) { vrCubeUv(a, x, y, z, u, v); return true; }
    if (a.proj == VR_EAC)  { vrEacUv(a, x, y, z, u, v);  return true; }
    if (a.proj == VR_FISHEYE) {
        const float h = sqrtf(x * x + y * y), angle = atan2f(h, z), k = h > 0.0f ? angle / h : 0.0f;
        u = 0.5f * a.ew + x * k * a.pxLon;
        v = 0.5f * a.eh - y * k * a.pxLat;
        return angle * a.pxLon <= 0.5f * a.ew;
    }
    const float lon = atan2f(x, z), lat = atan2f(y, sqrtf(x * x + z * z));
    u = (lon - a.lonLeft) * a.pxLon;
    v = (a.latTop - lat) * a.pxLat;
    constexpr float e = 0.5f;   // 真上・真下が計算の誤差で外に出ない余裕
    return (a.wrap || (u >= -e && u <= a.ew + e)) && v >= -e && v <= a.eh + e;
}

// ---- タイル分割の境目の線（タイル境界チェック）----
// 画素 (px, py) が、元画像（srcW × srcH を cols × rows に分けたもの）の境目の線に当たるか。width = 線の太さ（画素）、stepX・stepY = 1 画素の大きさ
//   隣の画素までの動きから、境目までの距離を画素で測る。キューブの面の切れ目や一周の継ぎ目では片側だけ大きく飛ぶので、左右・上下の小さい方を使う
VR_HD bool vrTileLine(const VrArgs& a, int turn, float srcW, float srcH, int cols, int rows, float width, float px, float py, float stepX, float stepY)
{
    auto at = [&](float x, float y, float& s, float& t) {
        float u = x * a.kx, v = y * a.ky;
        const bool in = a.proj == VR_FLAT || vrUnproject(a, x, y, u, v);
        turnToSource(turn, srcW, srcH, a.ex + u, a.ey + v, s, t);
        return in;
    };
    float s, t, sl, tl, sr, tr, su, tu, sd, td;
    if (!at(px, py, s, t)) return false;
    at(px - stepX, py, sl, tl); at(px + stepX, py, sr, tr);
    at(px, py - stepY, su, tu); at(px, py + stepY, sd, td);
    auto hits = [&](float p, int n, float size, float l, float r, float up, float down) {
        const float tile = size / float(n), edge = floorf(p / tile + 0.5f);
        if (n <= 1 || edge < 1.0f || edge > float(n) - 1.0f) return false;
        const float dx = fminf(fabsf(l - p), fabsf(r - p)), dy = fminf(fabsf(up - p), fabsf(down - p));
        return fabsf(p - edge * tile) <= 0.5f * width * sqrtf(dx * dx + dy * dy);
    };
    return hits(s, cols, srcW, sl, sr, su, sd) || hits(t, rows, srcH, tl, tr, tu, td);
}

// ---- 描いてある絵を、見る向きが変わった分だけかけ直す（画面側。VideoItem）----
// 向き to の絵の位置 (x, y) → 向き from の絵の位置。どちらも絵の真ん中が原点の画素（右・下が正）。from の後ろ側なら false
inline bool vrReproject(const VrAxes& to, float toFocal, const VrAxes& from, float fromFocal, float x, float y, float& u, float& v)
{
    const float dx = to.fx * toFocal + to.rx * x + to.dx * y;
    const float dy = to.fy * toFocal + to.ry * x + to.dy * y;
    const float dz = to.fz * toFocal + to.rz * x + to.dz * y;
    const float depth = dx * from.fx + dy * from.fy + dz * from.fz;
    if (depth < 1e-3f * toFocal) return false;
    u = fromFocal * (dx * from.rx + dy * from.ry + dz * from.rz) / depth;
    v = fromFocal * (dx * from.dx + dy * from.dy + dz * from.dz) / depth;
    return true;
}
// 出す絵 toW × toH が、描いてある絵 fromW × fromH（余白込み。焦点距離 fromFocal）に収まるか（四隅で見る）
inline bool vrCovers(const VrLook& to, float toW, float toH, const VrLook& from, float fromFocal, float fromW, float fromH)
{
    const VrAxes a = vrAxes(to), b = vrAxes(from);
    const float f = vrFocal(to.fov, toH);
    for (int i = 0; i < 4; ++i) {
        float u, v;
        if (!vrReproject(a, f, b, fromFocal, (i & 1 ? 0.5f : -0.5f) * toW, (i & 2 ? 0.5f : -0.5f) * toH, u, v)) return false;
        if (fabsf(u) > fromW * 0.5f || fabsf(v) > fromH * 0.5f) return false;
    }
    return true;
}
// to へ向ける途中の、描いてある絵に収まるいちばん先の向き（急に振って余白を使い切ったとき）。from のままでも収まらなければ false
inline bool vrWarpLook(VrLook& to, float toW, float toH, const VrLook& from, float fromFocal, float fromW, float fromH)
{
    if (vrCovers(to, toW, toH, from, fromFocal, fromW, fromH)) return true;
    if (!vrCovers(from, toW, toH, from, fromFocal, fromW, fromH)) return false;
    const float turn = remainderf(to.yaw - from.yaw, 360.0f);
    auto at = [&](float t) {
        VrLook l;
        l.yaw   = from.yaw + turn * t;
        l.pitch = from.pitch + (to.pitch - from.pitch) * t;
        l.fov   = from.fov + (to.fov - from.fov) * t;
        return l;
    };
    float lo = 0.0f, hi = 1.0f;
    for (int i = 0; i < 10; ++i) {
        const float t = 0.5f * (lo + hi);
        (vrCovers(at(t), toW, toH, from, fromFocal, fromW, fromH) ? lo : hi) = t;
    }
    to = at(lo);
    return true;
}

#endif // VR_VIEW_H
