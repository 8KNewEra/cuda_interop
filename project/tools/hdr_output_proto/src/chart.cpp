#include "chart.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>

namespace {
Rgb mul(const float m[9], Rgb c)
{
    return { m[0]*c.r + m[1]*c.g + m[2]*c.b, m[3]*c.r + m[4]*c.g + m[5]*c.b, m[6]*c.r + m[7]*c.g + m[8]*c.b };
}
const float k709To2020[9] = { 0.627404f, 0.329283f, 0.043313f, 0.069097f, 0.919540f, 0.011362f, 0.016391f, 0.088013f, 0.895595f };
const float k2020To709[9] = { 1.660491f, -0.587641f, -0.072850f, -0.124550f, 1.132900f, -0.008349f, -0.018151f, -0.100579f, 1.118730f };
const float kP3To2020[9]  = { 0.753833f, 0.198597f, 0.047570f, 0.045744f, 0.941777f, 0.012479f, -0.001210f, 0.017602f, 0.983609f };
} // namespace

Rgb nit709To2020(Rgb c) { return mul(k709To2020, c); }
Rgb nit2020To709(Rgb c) { return mul(k2020To709, c); }

float extSrgb(float l)
{
    const float a = std::fabs(l);
    const float v = a <= 0.0031308f ? 12.92f * a : 1.055f * std::pow(a, 1.0f / 2.4f) - 0.055f;
    return l < 0 ? -v : v;
}
float extSrgbInv(float v)
{
    const float a = std::fabs(v);
    const float l = a <= 0.04045f ? a / 12.92f : std::pow((a + 0.055f) / 1.055f, 2.4f);
    return v < 0 ? -l : l;
}
float pqCode(float nit)
{
    const float p = std::pow(std::min(std::max(nit / 10000.0f, 1e-10f), 1.0f), 0.1593017578125f);
    return 1023.0f * std::pow((0.8359375f + 18.8515625f * p) / (1.0f + 18.6875f * p), 78.84375f);
}

float pqNit(float code)
{
    const float p = std::pow(std::max(code / 1023.0f, 0.0f), 1.0f / 78.84375f);
    return 10000.0f * std::pow(std::max(p - 0.8359375f, 0.0f) / (18.8515625f - 18.6875f * p), 1.0f / 0.1593017578125f);
}
bool codeOk(int got, float want, bool pq)
{
    if (got < 0) return false;   // 読めなかった
    return std::fabs(float(got) - want) <= 2.0f || (pq && std::fabs(pqNit(float(got)) - pqNit(want)) < 0.05f);
}

const std::vector<Patch>& chartPatches()
{
    static const std::vector<Patch> all = [] {
        std::vector<Patch> v;
        const float nits[] = { 0, 1, 10, 50, 100, 203, 400, 650, 1000, 2000 };
        for (int i = 0; i < 10; ++i)
            v.push_back({ std::to_string(int(nits[i])) + " nit", i * 0.1f, 0.0f, 0.1f, kRow1, { nits[i], nits[i], nits[i] } });
        const float n = 150;
        const std::pair<const char*, Rgb> cols[] = {
            { "709 R", nit709To2020({ n, 0, 0 }) }, { "P3 R", mul(kP3To2020, { n, 0, 0 }) }, { "2020 R", { n, 0, 0 } },
            { "709 G", nit709To2020({ 0, n, 0 }) }, { "P3 G", mul(kP3To2020, { 0, n, 0 }) }, { "2020 G", { 0, n, 0 } },
            { "709 B", nit709To2020({ 0, 0, n }) }, { "2020 B", { 0, 0, n } },
            { "skin", nit709To2020({ 150, 90, 65 }) }, { "709 Y 600", nit709To2020({ 600, 600, 0 }) } };
        for (int i = 0; i < 10; ++i) v.push_back({ cols[i].first, i * 0.1f, kRow1, 0.1f, kRow2 - kRow1, cols[i].second });
        return v;
    }();
    return all;
}

uint16_t toHalf(float f)
{
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint16_t s = uint16_t((x >> 16) & 0x8000);
    const float a = std::fabs(f);
    if (!(a > 0)) return s;
    if (a >= 65504.0f) return uint16_t(s | 0x7bff);
    int e;
    const float m = std::frexp(a, &e);          // a = m * 2^e、m は 0.5..1
    if (e < -13) return uint16_t(s | uint16_t(std::lround(std::ldexp(a, 24))));   // 非正規化数
    const int q = int(std::lround((m * 2 - 1) * 1024));   // 1024 への繰り上がりは指数へそのまま足される
    return uint16_t(s + ((e + 14) << 10) + q);
}

std::vector<uint16_t> makeChart(int w, int h, float uiWhite)
{
    std::vector<uint16_t> out(size_t(w) * h * 4);
    const uint16_t one = toHalf(1.0f);
    auto encode = [&](Rgb nit2020, uint16_t* p) {
        const Rgb c = nit2020To709(nit2020);
        p[0] = toHalf(extSrgb(c.r / uiWhite));
        p[1] = toHalf(extSrgb(c.g / uiWhite));
        p[2] = toHalf(extSrgb(c.b / uiWhite));
        p[3] = one;
    };
    // 1 行分を作り、段ごとに写す: 色見本 2 段 / PQ の階調 0〜2000 nit / 一様な灰色（kFlatNit）（UI を重ねる所）
    std::vector<uint16_t> row(size_t(w) * 4);
    const int y1 = int(h * kRow1), y2 = int(h * kRow2), y3 = int(h * kRow3);
    const float top = pqCode(kRampTopNit);
    for (int band = 0; band < 4; ++band) {
        for (int x = 0; x < w; ++x) {
            const int i = std::min(9, x * 10 / w);
            Rgb c;
            if (band < 2)       c = chartPatches()[size_t(band * 10 + i)].nit;
            else if (band == 2) { const float n = pqNit(top * float(x) / float(w - 1)); c = { n, n, n }; }
            else                c = { kFlatNit, kFlatNit, kFlatNit };
            encode(c, &row[size_t(x) * 4]);
        }
        const int a = band == 0 ? 0 : band == 1 ? y1 : band == 2 ? y2 : y3;
        const int b = band == 0 ? y1 : band == 1 ? y2 : band == 2 ? y3 : h;
        for (int y = a; y < b; ++y) std::memcpy(&out[size_t(y) * w * 4], row.data(), row.size() * 2);
    }
    return out;
}
