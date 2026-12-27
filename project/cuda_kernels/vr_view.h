// ==============================================================
// VR 素材（360° / 180°）と立体（左右・上下に 2 枚並べたもの）の表示: 画面の位置 → 元画像の位置
//   画像全体（向きを直した後）から片目の範囲を取り、その中を
//     VR_FLAT  : そのまま映す（3D 映画の片目など。縮めて詰めたものは伸ばす）
//     VR_SPHERE: 正距円筒とみなし、頭の向き（VrLook）で見た平らな絵にする
//   display_view.cu（画面）と、スポイト・画面の大きさ（CPU）で共用。形式を足すときは vrUnproject に式を足す
//   docs/IMG_PROCESS_CORE.md 8.2
// ==============================================================
#ifndef VR_VIEW_H
#define VR_VIEW_H

#include <math.h>

#ifdef __CUDACC__
#define VR_HD __host__ __device__ __forceinline__
#else
#define VR_HD inline
#endif

enum VrProj   { VR_FLAT = 0, VR_SPHERE = 1 };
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
    // VR_SPHERE: 片目の絵が覆う範囲（ラジアン。経度は右が正・正面が 0、緯度は上が正）
    float lonLeft = -kVrPi, lonSpan = 2.0f * kVrPi, latTop = 0.5f * kVrPi, latSpan = kVrPi;

    bool on()     const { return proj != VR_FLAT || stereo != VR_MONO; }
    bool sphere() const { return proj == VR_SPHERE; }
    bool operator==(const VrSource& o) const
    {
        return proj == o.proj && stereo == o.stereo && eye == o.eye && swapEyes == o.swapEyes && packed == o.packed
            && lonLeft == o.lonLeft && lonSpan == o.lonSpan && latTop == o.latTop && latSpan == o.latSpan;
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

// カーネルに渡す値（vrArgs で作る）
struct VrArgs
{
    int   on = 0, proj = VR_FLAT;
    float ex = 0, ey = 0, ew = 0, eh = 0;       // 片目の範囲（向きを直した画像の画素）
    float kx = 1, ky = 1;                       // VR_FLAT: 画面側の 1 画素が片目の何画素か
    float cx = 0, cy = 0, focal = 1;            // VR_SPHERE: 画面の中心と焦点距離（出力の画素）
    float sinYaw = 0, cosYaw = 1, sinPitch = 0, cosPitch = 1;
    float lonLeft = 0, latTop = 0;
    float pxLon = 0, pxLat = 0;                 // 1 ラジアンが片目の何画素か
    int   wrap = 0;                             // 左右の端がつながる（一周している）
};

// 縦の画角 fov（度）で高さ h の絵の焦点距離（画素）
inline float vrFocal(float fov, float h) { return h * 0.5f / tanf(fov * 0.5f * kVrPi / 180.0f); }

// imgW × imgH: 向きを直した画像、dispW × dispH: VR_FLAT の画面側の大きさ（vrFlatSize）、outW × outH: 出力
inline VrArgs vrArgs(const VrSource& s, const VrLook& l, float imgW, float imgH, float dispW, float dispH, float outW, float outH)
{
    VrArgs a;
    if (!s.on()) return a;
    a.on = 1;
    a.proj = s.proj;
    s.eyeRect(imgW, imgH, a.ex, a.ey, a.ew, a.eh);
    a.kx = a.ew / dispW;
    a.ky = a.eh / dispH;
    if (!s.sphere()) return a;
    const float d = kVrPi / 180.0f;
    a.cx = outW * 0.5f;
    a.cy = outH * 0.5f;
    a.focal = vrFocal(l.fov, outH);
    a.sinYaw = sinf(l.yaw * d);     a.cosYaw = cosf(l.yaw * d);
    a.sinPitch = sinf(l.pitch * d); a.cosPitch = cosf(l.pitch * d);
    a.lonLeft = s.lonLeft;
    a.latTop  = s.latTop;
    a.pxLon = a.ew / s.lonSpan;
    a.pxLat = a.eh / s.latSpan;
    a.wrap  = s.lonSpan > 2.0f * kVrPi - 1e-3f ? 1 : 0;
    return a;
}

// 出力の位置（画素の中心が i + 0.5）→ 片目の絵の位置（画素。左上原点）。映像の無い向きなら false（位置は外側のまま返す）
VR_HD bool vrUnproject(const VrArgs& a, float px, float py, float& u, float& v)
{
    const float x = px - a.cx, y = a.cy - py, z = a.focal;
    const float y1 = y * a.cosPitch + z * a.sinPitch, z1 = z * a.cosPitch - y * a.sinPitch;   // 上下に向けてから左右へ
    const float x2 = x * a.cosYaw + z1 * a.sinYaw,    z2 = z1 * a.cosYaw - x * a.sinYaw;
    const float lon = atan2f(x2, z2), lat = atan2f(y1, sqrtf(x2 * x2 + z2 * z2));
    u = (lon - a.lonLeft) * a.pxLon;
    v = (a.latTop - lat) * a.pxLat;
    constexpr float e = 0.5f;   // 真上・真下が計算の誤差で外に出ない余裕
    return (a.wrap || (u >= -e && u <= a.ew + e)) && v >= -e && v <= a.eh + e;
}

// ---- 描いてある絵を、見る向きが変わった分だけかけ直す（画面側。VideoItem）----
// 向き to の絵の位置 (x, y) → 向き from の絵の位置。どちらも絵の真ん中が原点の画素（右・下が正）。from の後ろ側なら false
inline bool vrReproject(const VrLook& to, float toFocal, const VrLook& from, float fromFocal, float x, float y, float& u, float& v)
{
    const float d = kVrPi / 180.0f;
    const float sp = sinf(to.pitch * d), cp = cosf(to.pitch * d), dy = (to.yaw - from.yaw) * d, sy = sinf(dy), cy = cosf(dy);
    const float sq = sinf(from.pitch * d), cq = cosf(from.pitch * d);
    const float y1 = -y * cp + toFocal * sp, z1 = toFocal * cp + y * sp;   // to の向き → 水平に戻す
    const float x2 = x * cy + z1 * sy,       z2 = z1 * cy - x * sy;        // 左右の差
    const float yc = y1 * cq - z2 * sq,      zc = y1 * sq + z2 * cq;       // from の向きへ
    if (zc < 1e-3f * toFocal) return false;
    u =  fromFocal * x2 / zc;
    v = -fromFocal * yc / zc;
    return true;
}
// 出す絵 toW × toH が、描いてある絵 fromW × fromH（余白込み。焦点距離 fromFocal）に収まるか（四隅で見る）
inline bool vrCovers(const VrLook& to, float toW, float toH, const VrLook& from, float fromFocal, float fromW, float fromH)
{
    const float f = vrFocal(to.fov, toH);
    for (int i = 0; i < 4; ++i) {
        float u, v;
        if (!vrReproject(to, f, from, fromFocal, (i & 1 ? 0.5f : -0.5f) * toW, (i & 2 ? 0.5f : -0.5f) * toH, u, v)) return false;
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
    auto at = [&](float t) { VrLook l; l.yaw = from.yaw + turn * t; l.pitch = from.pitch + (to.pitch - from.pitch) * t; l.fov = from.fov + (to.fov - from.fov) * t; return l; };
    float lo = 0.0f, hi = 1.0f;
    for (int i = 0; i < 10; ++i) {
        const float t = 0.5f * (lo + hi);
        (vrCovers(at(t), toW, toH, from, fromFocal, fromW, fromH) ? lo : hi) = t;
    }
    to = at(lo);
    return true;
}

#endif // VR_VIEW_H
