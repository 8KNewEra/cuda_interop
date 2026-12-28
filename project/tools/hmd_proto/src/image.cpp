#include "image.h"
#include <windows.h>
#include <wincodec.h>
#include <wrl/client.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>

using Microsoft::WRL::ComPtr;

namespace {
constexpr float kPi = 3.14159265358979f;
struct V3 { float x, y, z; };

// 行ごとに分けて全コアで計算する
template <typename F>
void eachRow(int h, F f)
{
    const int n = std::max(1, int(std::thread::hardware_concurrency()));
    std::vector<std::thread> t;
    for (int i = 0; i < n; ++i) t.emplace_back([=] { for (int y = i; y < h; y += n) f(y); });
    for (std::thread& x : t) x.join();
}

// 5×7 の文字
struct Glyph { char c; const char* rows; };
const Glyph kGlyphs[] = {
    { 'F', "11111100001000011110100001000010000" }, { 'B', "11110100011000111110100011000111110" },
    { 'L', "10000100001000010000100001000011111" }, { 'R', "11110100011000111110101001001010001" },
    { 'U', "10001100011000110001100011000101110" }, { 'D', "11110100011000110001100011000111110" },
    { '1', "00100011000010000100001000010001110" }, { '2', "01110100010000100010001000100011111" },
    { '4', "00010001100101010010111110001000010" },
};
// (x, y) が、左上 (0,0)・高さ 1 の文字の線の上か
bool glyph(char c, float x, float y)
{
    const int i = int(std::floor(x * 7.0f)), j = int(std::floor(y * 7.0f));
    if (i < 0 || i >= 5 || j < 0 || j >= 7) return false;
    for (const Glyph& g : kGlyphs) if (g.c == c) return g.rows[j * 5 + i] == '1';
    return false;
}

void put(uint8_t* p, V3 c)
{
    auto b = [](float v) { return uint8_t(std::min(std::max(v, 0.0f), 1.0f) * 255.0f + 0.5f); };
    p[0] = b(c.x); p[1] = b(c.y); p[2] = b(c.z); p[3] = 255;
}

// 幅 4・高さ 3・奥行き 4 m の部屋（x 右・y 上・z 前。目の高さは床から 1.5 m）。0.5 m ごとの線と、壁の文字。eye: 0 = 1 枚 / 'L' / 'R'
V3 room(V3 o, V3 d, char eye)
{
    float best = 1e9f;
    V3 col = { 0, 0, 0 };
    // 壁
    struct Wall { int axis; float at; char name; V3 color; };
    static const Wall walls[] = {
        { 2,  2.0f, 'F', { 0.25f, 0.45f, 0.75f } }, { 2, -2.0f, 'B', { 0.60f, 0.45f, 0.20f } },
        { 0,  2.0f, 'R', { 0.65f, 0.28f, 0.28f } }, { 0, -2.0f, 'L', { 0.25f, 0.55f, 0.32f } },
        { 1,  1.5f, 'U', { 0.70f, 0.70f, 0.74f } }, { 1, -1.5f, 'D', { 0.32f, 0.30f, 0.34f } },
    };
    for (const Wall& w : walls) {
        const float* dv = &d.x; const float* ov = &o.x;
        if (dv[w.axis] * w.at <= 1e-6f) continue;
        const float t = (w.at - ov[w.axis]) / dv[w.axis];
        if (t <= 0 || t >= best) continue;
        const V3 p = { o.x + d.x * t, o.y + d.y * t, o.z + d.z * t };
        if (std::fabs(p.x) > 2.001f || std::fabs(p.y) > 1.501f || std::fabs(p.z) > 2.001f) continue;
        best = t;
        // 壁の面の座標（右・下が正。部屋の中から見た向き）
        float a, b;
        switch (w.name) {
        case 'F': a = p.x;  b = -p.y; break;
        case 'B': a = -p.x; b = -p.y; break;
        case 'R': a = -p.z; b = -p.y; break;
        case 'L': a = p.z;  b = -p.y; break;
        case 'U': a = p.x;  b = p.z;  break;
        default:  a = p.x;  b = -p.z; break;
        }
        auto line = [](float v) { return std::fabs(v / 0.5f - std::round(v / 0.5f)) * 0.5f < 0.006f; };
        const float shade = 1.0f - 0.10f * std::min(1.0f, std::hypot(a, b) / 2.0f);
        col = { w.color.x * shade, w.color.y * shade, w.color.z * shade };
        if (line(a) || line(b)) col = { 0.92f, 0.92f, 0.92f };
        if (glyph(w.name, (a + 0.25f) / 0.7f, (b + 1.15f) / 0.7f)) col = { 1.0f, 1.0f, 1.0f };
        if (w.name == 'F' && eye && glyph(eye, (a - (eye == 'L' ? -0.45f : 0.20f)) / 0.35f, (b - 0.55f) / 0.35f)) col = { 1.0f, 0.85f, 0.2f };
    }
    // 1 m・1.5 m 先の球（立体の手がかり）
    struct Ball { V3 c; float r; V3 color; };
    static const Ball balls[] = { { { -0.30f, -0.25f, 0.95f }, 0.10f, { 0.95f, 0.55f, 0.15f } }, { { 0.45f, -0.10f, 1.45f }, 0.16f, { 0.55f, 0.85f, 0.95f } } };
    for (const Ball& s : balls) {
        const V3 q = { o.x - s.c.x, o.y - s.c.y, o.z - s.c.z };
        const float b = q.x * d.x + q.y * d.y + q.z * d.z, k = b * b - (q.x * q.x + q.y * q.y + q.z * q.z - s.r * s.r);
        if (k < 0) continue;
        const float t = -b - std::sqrt(k);
        if (t <= 0 || t >= best) continue;
        best = t;
        const V3 n = { (q.x + d.x * t) / s.r, (q.y + d.y * t) / s.r, (q.z + d.z * t) / s.r };
        const float l = 0.35f + 0.65f * std::max(0.0f, 0.4f * n.x + 0.7f * n.y - 0.6f * n.z);
        col = { s.color.x * l, s.color.y * l, s.color.z * l };
    }
    return col;
}

void fillSphere(Image& im, int x0, int w, float lonLeft, float lonSpan, V3 from, char eye)
{
    eachRow(im.h, [&, x0, w, lonLeft, lonSpan, from, eye](int y) {
        for (int x = 0; x < w; ++x) {
            V3 s = { 0, 0, 0 };
            for (int k = 0; k < 4; ++k) {   // 2×2 で線をなめらかに
                const float lon = lonLeft + lonSpan * (float(x) + 0.25f + 0.5f * float(k & 1)) / float(w);
                const float lat = kPi * 0.5f - kPi * (float(y) + 0.25f + 0.5f * float(k >> 1)) / float(im.h);
                const V3 c = room(from, { std::cos(lat) * std::sin(lon), std::sin(lat), std::cos(lat) * std::cos(lon) }, eye);
                s = { s.x + c.x * 0.25f, s.y + c.y * 0.25f, s.z + c.z * 0.25f };
            }
            put(&im.px[(size_t(y) * im.w + x0 + x) * 4], s);
        }
    });
}

Image blank(int w, int h)
{
    Image im;
    im.w = w; im.h = h;
    im.px.resize(size_t(w) * h * 4);
    return im;
}
} // namespace

Image makeRoom360(int w)
{
    Image im = blank(w, w / 2);
    fillSphere(im, 0, w, -kPi, 2 * kPi, { 0, 0, 0 }, 0);
    return im;
}

Image makeRoom180(int w)
{
    Image im = blank(w, w / 2);
    fillSphere(im, 0,     w / 2, -kPi / 2, kPi, { -0.032f, 0, 0 }, 'L');
    fillSphere(im, w / 2, w / 2, -kPi / 2, kPi, {  0.032f, 0, 0 }, 'R');
    return im;
}

Image makeChart(int w)
{
    Image im = blank(w, w * 9 / 16);
    const int h = im.h;
    eachRow(h, [&](int y) {
        for (int x = 0; x < w; ++x) {
            V3 c = { 0.16f, 0.17f, 0.20f };
            const float fx = float(x) / float(w), fy = float(y) / float(h);
            if (fy < 0.55f) {
                // 1・2・4 画素の縦縞と横縞
                const int col = int(fx * 3.0f), n = 1 << std::min(col, 2);
                const float in = fx * 3.0f - float(col);
                if (fy > 0.14f && fy < 0.52f && in > 0.08f && in < 0.92f) {
                    const bool on = in < 0.5f ? (x / n) & 1 : (y / n) & 1;
                    c = on ? V3{ 1, 1, 1 } : V3{ 0, 0, 0 };
                }
                if (glyph(char('0' + n), (in - 0.08f) * float(w) / 3.0f / (0.09f * float(h)), (fy - 0.03f) / 0.09f)) c = { 1, 1, 1 };
            } else if (fy > 0.60f && fy < 0.72f) {
                c = { fx, fx, fx };                                         // 黒 → 白
            } else if (fy > 0.74f && fy < 0.84f) {
                const float v = 0.12f * fx;                                 // 暗い所だけの階調（縞の確認）
                c = { v, v, v };
            } else if (fy > 0.86f && fy < 0.96f) {
                static const V3 bars[] = { { 1, 1, 1 }, { 1, 1, 0 }, { 0, 1, 1 }, { 0, 1, 0 }, { 1, 0, 1 }, { 1, 0, 0 }, { 0, 0, 1 }, { 0, 0, 0 } };
                c = bars[std::min(7, int(fx * 8.0f))];
            }
            if (x < 4 || y < 4 || x >= w - 4 || y >= h - 4) c = { 1, 0.6f, 0.1f };   // 端まで見えているか
            put(&im.px[(size_t(y) * w + x) * 4], c);
        }
    });
    return im;
}

Image halfSize(const Image& s)
{
    Image o = blank(std::max(1, s.w / 2), std::max(1, s.h / 2));
    eachRow(o.h, [&](int y) {
        for (int x = 0; x < o.w; ++x)
            for (int k = 0; k < 4; ++k) {
                const int x1 = std::min(x * 2 + 1, s.w - 1), y1 = std::min(y * 2 + 1, s.h - 1);
                const size_t r0 = size_t(std::min(y * 2, s.h - 1)) * s.w, r1 = size_t(y1) * s.w, x0 = size_t(std::min(x * 2, s.w - 1));
                o.px[(size_t(y) * o.w + x) * 4 + k] = uint8_t((s.px[(r0 + x0) * 4 + k] + s.px[(r0 + x1) * 4 + k] + s.px[(r1 + x0) * 4 + k] + s.px[(r1 + x1) * 4 + k] + 2) / 4);
            }
    });
    return o;
}

bool savePng(const Image& im, const std::wstring& path)
{
    ComPtr<IWICImagingFactory> wic;
    ComPtr<IWICStream> file;
    ComPtr<IWICBitmapEncoder> enc;
    ComPtr<IWICBitmapFrameEncode> frame;
    ComPtr<IWICBitmap> bmp;
    WICPixelFormatGUID fmt = GUID_WICPixelFormat24bppBGR;
    return SUCCEEDED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&wic)))
        && SUCCEEDED(wic->CreateBitmapFromMemory(UINT(im.w), UINT(im.h), GUID_WICPixelFormat32bppRGBA, UINT(im.w * 4), UINT(im.px.size()), const_cast<BYTE*>(im.px.data()), &bmp))
        && SUCCEEDED(wic->CreateStream(&file)) && SUCCEEDED(file->InitializeFromFilename(path.c_str(), GENERIC_WRITE))
        && SUCCEEDED(wic->CreateEncoder(GUID_ContainerFormatPng, nullptr, &enc)) && SUCCEEDED(enc->Initialize(file.Get(), WICBitmapEncoderNoCache))
        && SUCCEEDED(enc->CreateNewFrame(&frame, nullptr)) && SUCCEEDED(frame->Initialize(nullptr))
        && SUCCEEDED(frame->SetSize(UINT(im.w), UINT(im.h))) && SUCCEEDED(frame->SetPixelFormat(&fmt))
        && SUCCEEDED(frame->WriteSource(bmp.Get(), nullptr)) && SUCCEEDED(frame->Commit()) && SUCCEEDED(enc->Commit());
}

Image loadImage(const std::wstring& path, std::string& error)
{
    Image im;
    auto fail = [&](const char* what, HRESULT hr) {
        char s[128];
        snprintf(s, sizeof(s), "%s (0x%08lX)", what, (unsigned long)hr);
        error = s;
        return Image();
    };
    ComPtr<IWICImagingFactory> wic;
    HRESULT hr = CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&wic));
    if (FAILED(hr)) return fail("WIC を使えない", hr);
    ComPtr<IWICBitmapDecoder> dec;
    hr = wic->CreateDecoderFromFilename(path.c_str(), nullptr, GENERIC_READ, WICDecodeMetadataCacheOnDemand, &dec);
    if (FAILED(hr)) return fail("画像として開けない", hr);
    ComPtr<IWICBitmapFrameDecode> frame;
    if (FAILED(hr = dec->GetFrame(0, &frame))) return fail("画像を読めない", hr);
    ComPtr<IWICFormatConverter> conv;
    if (FAILED(hr = wic->CreateFormatConverter(&conv))
        || FAILED(hr = conv->Initialize(frame.Get(), GUID_WICPixelFormat32bppRGBA, WICBitmapDitherTypeNone, nullptr, 0, WICBitmapPaletteTypeCustom)))
        return fail("RGBA にできない", hr);
    UINT w = 0, h = 0;
    if (FAILED(hr = conv->GetSize(&w, &h))) return fail("大きさが分からない", hr);
    if (!w || !h || w > 32768 || h > 32768) { error = "大きすぎる（1 辺 32768 まで）"; return im; }
    im = blank(int(w), int(h));
    for (UINT y = 0; y < h; y += 256) {   // CopyPixels の 1 回の上限（4 GB）を超えないように分ける
        const WICRect r = { 0, INT(y), INT(w), INT(std::min(256u, h - y)) };
        if (FAILED(hr = conv->CopyPixels(&r, w * 4, UINT(w * 4 * size_t(r.Height)), &im.px[size_t(y) * w * 4]))) return fail("画素を読めない", hr);
    }
    return im;
}
