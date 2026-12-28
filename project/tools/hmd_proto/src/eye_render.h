// ==============================================================
// 片目の絵の 1 画素: 頭の姿勢と画角 → 視線 → 元画像の位置
//   式は本体の cuda_kernels/vr_view.h。ここで足すのは、姿勢から VrAxes を作る所と、縦横・左右で違う画角
//   カーネル（eye_kernels.cu）と、CPU での確認の両方で使う
// ==============================================================
#ifndef EYE_RENDER_H
#define EYE_RENDER_H

#include "vr_view.h"
#include "pixel_noise.h"

enum EyeKind { EYE_EMPTY = 0, EYE_SPHERE, EYE_SCREEN };   // 何も無い / 見回す映像 / 平らなスクリーン

struct EyeArgs
{
    int    kind = EYE_EMPTY;
    int    outX = 0, outW = 0, outH = 0;             // 出力の中の範囲（左右の目を横に並べた 1 枚に描く）
    VrArgs vr;
    float  px = 0, py = 0, pz = 0;                   // EYE_SCREEN: 目の位置（m。x 右・y 上・z 前）
    float  dist = 2, halfW = 1, halfH = 0.5f;        //   スクリーンまでの距離と、幅・高さの半分（m）
    int    linear = 1;                               // 出力がリニア（RGBA16F）。0 = sRGB の 8bit
};

// 姿勢（四元数。OpenXR の向き: x 右・y 上・−z 前）→ 見る向きの座標軸（z 前）。yaw = 正面を合わせ直した角度（ラジアン。右が正）
inline VrAxes eyeAxes(float x, float y, float z, float w, float yaw)
{
    const float c = cosf(yaw), s = sinf(yaw);
    auto turn = [&](float vx, float vy, float vz, float& ox, float& oy, float& oz) {
        const float tx = 2.0f * (y * vz - z * vy), ty = 2.0f * (z * vx - x * vz), tz = 2.0f * (x * vy - y * vx);
        const float rx = vx + w * tx + y * tz - z * ty;
        const float ry = vy + w * ty + z * tx - x * tz;
        const float rz = -(vz + w * tz + x * ty - y * tx);
        ox = c * rx - s * rz;
        oy = ry;
        oz = s * rx + c * rz;
    };
    VrAxes a;
    turn(1, 0, 0, a.rx, a.ry, a.rz);
    turn(0, -1, 0, a.dx, a.dy, a.dz);
    turn(0, 0, -1, a.fx, a.fy, a.fz);
    return a;
}

// 画角（正接。left・down は負）と出力の大きさから、画素 → 視線の式を作る
inline void eyeAim(VrArgs& a, const VrAxes& x, float left, float right, float up, float down, float w, float h)
{
    const float kx = (right - left) / w, ky = (up - down) / h;
    a.cx = -left / kx;
    a.cy = up / ky;
    a.ray = x;
    a.ray.rx *= kx; a.ray.ry *= kx; a.ray.rz *= kx;
    a.ray.dx *= ky; a.ray.dy *= ky; a.ray.dz *= ky;
}

// 出力の位置 → 片目の絵の位置。映像の無い所なら false
VR_HD bool eyeUv(const EyeArgs& a, float px, float py, float& u, float& v)
{
    if (a.kind == EYE_SPHERE) return vrUnproject(a.vr, px, py, u, v);
    const float sx = px - a.vr.cx, sy = py - a.vr.cy;
    const float x = a.vr.ray.fx + a.vr.ray.rx * sx + a.vr.ray.dx * sy;
    const float y = a.vr.ray.fy + a.vr.ray.ry * sx + a.vr.ray.dy * sy;
    const float z = a.vr.ray.fz + a.vr.ray.rz * sx + a.vr.ray.dz * sy;
    u = v = -1e6f;
    if (z <= 1e-4f || a.pz >= a.dist) return false;
    const float t = (a.dist - a.pz) / z;
    u = ((a.px + x * t) / a.halfW * 0.5f + 0.5f) * a.vr.ew;
    v = (0.5f - (a.py + y * t) / a.halfH * 0.5f) * a.vr.eh;
    return u >= 0.0f && u <= a.vr.ew && v >= 0.0f && v <= a.vr.eh;
}

struct EyeRgb { float r, g, b; };

// 1 画素の色（sRGB の 0..1）。tex(x, y) は元画像の線形補間（画素の中心が i + 0.5）
template <typename Tex>
VR_HD EyeRgb eyeColor(const EyeArgs& a, int ox, int oy, const Tex& tex)
{
    constexpr float kBack = 0.03f;   // 映像の無い所
    if (a.kind == EYE_EMPTY) return { kBack, kBack, kBack };
    const float px = float(ox) + 0.5f, py = float(oy) + 0.5f;
    float u, v, ur, vr, ud, vd;
    eyeUv(a, px, py, u, v);
    eyeUv(a, px + 1.0f, py, ur, vr);
    eyeUv(a, px, py + 1.0f, ud, vd);
    const float hi = a.vr.ew - 0.5f;
    auto step = [&](float d) { d = fabsf(d); return a.vr.wrap && d > a.vr.ew * 0.5f ? a.vr.ew - d : d; };
    const float sx = fmaxf(step(ur - u), fabsf(vr - v)), sy = fmaxf(step(ud - u), fabsf(vd - v));
    // 1 画素が覆う範囲を、元画像 1 画素に 1 点の割合で平均する（最低 2×2。映像の端もなめらかになる）
    const int nx = int(fminf(fmaxf(ceilf(sx), 2.0f), 8.0f)), ny = int(fminf(fmaxf(ceilf(sy), 2.0f), 8.0f));
    EyeRgb s = { 0, 0, 0 };
    for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i) {
            float su, sv;
            if (!eyeUv(a, float(ox) + (float(i) + 0.5f) / float(nx), float(oy) + (float(j) + 0.5f) / float(ny), su, sv)) {
                s.r += kBack; s.g += kBack; s.b += kBack;
                continue;
            }
            sv = a.vr.ey + fminf(fmaxf(sv, 0.5f), a.vr.eh - 0.5f);
            EyeRgb c;
            if (!a.vr.wrap || (su >= 0.5f && su <= hi)) c = tex(a.vr.ex + fminf(fmaxf(su, 0.5f), hi), sv);
            else {   // 一周のつなぎ目
                const float k = fminf(fmaxf(su < 0.5f ? su + 0.5f : su - hi, 0.0f), 1.0f);
                const EyeRgb p = tex(a.vr.ex + hi, sv), q = tex(a.vr.ex + 0.5f, sv);
                c = { p.r + (q.r - p.r) * k, p.g + (q.g - p.g) * k, p.b + (q.b - p.b) * k };
            }
            s.r += c.r; s.g += c.g; s.b += c.b;
        }
    const float n = 1.0f / float(nx * ny);
    return { s.r * n, s.g * n, s.b * n };
}

VR_HD float eyeToLinear(float v) { return v <= 0.04045f ? v / 12.92f : powf((v + 0.055f) / 1.055f, 2.4f); }

// 8bit に丸める（1 段ぶん散らして縞を防ぐ）
VR_HD unsigned char eyeTo8(float v, float noise) { return (unsigned char)fminf(fmaxf(v * 255.0f + noise, 0.0f), 255.0f); }

#endif // EYE_RENDER_H
