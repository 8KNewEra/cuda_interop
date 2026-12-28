// SDR → HDR の式（自前の HDR 化）。CPU でも CUDA でも同じものを使えるように、関数だけで書く。
//   入力は BT.709 の RGB（0〜1、ガンマのかかった値）、出力は BT.709 の線形の光（nit）。最後に toPq2020 で PQ・BT.2020 にする。
#pragma once
#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define S2H_FN __host__ __device__ static inline
#else
#define S2H_FN static inline
#endif

struct Rgbf { float r, g, b; };

struct HdrStyle {
    float peak = 603;           // 白をどこまで明るくするか（nit）。モニターの最大輝度
    float base = 203;           // 伸ばさないときの白（nit）。BT.2408 の基準の白
    float strength = 1;         // 0 = 伸ばさない、1 = 白が peak になる
    float knee = 4;             // 大きいほど、明るい所だけを伸ばす
    float saturation = 1.05f;
};

S2H_FN float s2hClamp(float v, float lo, float hi) { return v < lo ? lo : v > hi ? hi : v; }
S2H_FN float s2hMax(float a, float b) { return a > b ? a : b; }

// 自前の式。暗い所と中間は普通の SDR 表示のまま、明るい所だけをなめらかに伸ばす。
//   色の比は保つ。明るさは輝度が主で、鮮やかな色（輝度が低い）も少し光るように、いちばん強い色を 1/4 混ぜる
S2H_FN Rgbf expandHighlights(Rgbf c, const HdrStyle& s)
{
    const float r = powf(s2hClamp(c.r, 0, 1), 2.2f), g = powf(s2hClamp(c.g, 0, 1), 2.2f), b = powf(s2hClamp(c.b, 0, 1), 2.2f);
    const float y = 0.2126f * r + 0.7152f * g + 0.0722f * b;
    const float m = s2hMax(r, s2hMax(g, b));
    const float v = powf(0.75f * y + 0.25f * m, 1 / 2.2f);
    const float k = s.base * powf(s.peak / s.base, s.strength * powf(v, s.knee));
    const auto  one = [&](float x) { return s2hClamp((y + (x - y) * s.saturation) * k, 0, s.peak); };
    return { one(r), one(g), one(b) };
}

// ITU-R BT.2446 の方式 A（SDR → HDR）。白を peak にして、間は規格のカーブのまま
S2H_FN Rgbf bt2446a(Rgbf c, const HdrStyle& s)
{
    const float y = 0.2126f * c.r + 0.7152f * c.g + 0.0722f * c.b;
    const float t = 255 * y;
    const float e = t <= 70 ? (1.8712e-5f * t - 2.7334e-3f) * t + 1.3141f : (2.8305e-6f * t - 7.4622e-4f) * t + 1.2528f;
    const float yh = t > 0 ? powf(t, e) / 1000 : 0;
    const float sc = y > 0 ? 1.075f * yh / y : 1;
    const auto  one = [&](float x) { return s.peak * powf(s2hClamp(yh + (x - y) * sc, 0, 1), 2.4f); };
    return { one(c.r), one(c.g), one(c.b) };
}

S2H_FN float pqEncode(float nits)
{
    const float p = powf(s2hMax(nits, 0) / 10000, 0.1593017578125f);
    return powf((0.8359375f + 18.8515625f * p) / (1 + 18.6875f * p), 78.84375f);
}

S2H_FN Rgbf toPq2020(Rgbf l)
{
    return { pqEncode(0.627404f * l.r + 0.329283f * l.g + 0.043313f * l.b),
             pqEncode(0.069097f * l.r + 0.919540f * l.g + 0.011362f * l.b),
             pqEncode(0.016391f * l.r + 0.088013f * l.g + 0.895595f * l.b) };
}

// 画素ごとに決まった乱数（0〜1）。コマが変わっても同じなので、止まった絵はちらつかない
S2H_FN float pixelNoise(int x, int y, uint32_t salt)
{
    uint32_t h = uint32_t(x) * 0x9E3779B1u ^ uint32_t(y) * 0x85EBCA77u ^ salt * 0xC2B2AE3Du;
    h ^= h >> 15; h *= 0x2C1B3C6Du;
    h ^= h >> 12; h *= 0x297A2D39u;
    h ^= h >> 15;
    return float(h >> 8) / 16777216.0f;
}

// 縞をならす: まわりの 4 点（画素ごとに違う向きと距離）と真ん中の差がどれも小さければ、平らな所とみなして平均に寄せる。
//   細かい模様や輪郭は、どれかの点の差が大きくなるので残る。at(x, y) は 0〜1 の色を返す（端の外は端の画素）
template <class At>
S2H_FN Rgbf deband(const At& at, int x, int y, Rgbf c, float radius, float limit, uint32_t salt)
{
    const float a = 6.2831853f * pixelNoise(x, y, salt), d = radius * (0.25f + 0.75f * pixelNoise(x, y, salt + 1));
    const int dx = int(lroundf(cosf(a) * d)), dy = int(lroundf(sinf(a) * d));
    const Rgbf p[4] = { at(x + dx, y + dy), at(x - dx, y - dy), at(x - dy, y + dx), at(x + dy, y - dx) };
    float worst = 0;
    Rgbf sum = { 0, 0, 0 };
    for (const Rgbf& q : p) {
        worst = s2hMax(worst, s2hMax(fabsf(q.r - c.r), s2hMax(fabsf(q.g - c.g), fabsf(q.b - c.b))));
        sum.r += q.r; sum.g += q.g; sum.b += q.b;
    }
    const float w = s2hClamp(2 - 2 * worst / limit, 0, 1);      // limit の半分までは全部、limit で 0
    return { c.r + (sum.r / 4 - c.r) * w, c.g + (sum.g / 4 - c.g) * w, c.b + (sum.b / 4 - c.b) * w };
}
