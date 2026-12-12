#include "src/imageprocess/procparams.h"
#include "src/main/__global__.h"
#include "src/qmlui/tonecurve.h"

#include <algorithm>
#include <array>

namespace {
// ピーキングの色（QML の Theme と同じ順: 赤・緑・青・黄・白）
const float kPeakColors[][3] = {
    {1.00f, 0.23f, 0.19f}, {0.20f, 0.78f, 0.35f}, {0.04f, 0.52f, 1.00f},
    {1.00f, 0.84f, 0.04f}, {1.00f, 1.00f, 1.00f},
};

// トーンカーブの表: RGB 全体のカーブを先に引き、その値で各チャンネルのカーブを線形補間して引く（256 段 × RGB）
std::vector<float> buildCurve(const QString pts[4])
{
    const auto master = ToneCurve::lut(ToneCurve::parse(pts[0]));
    std::array<float, 256> ch[3];
    for (int i = 0; i < 3; ++i) ch[i] = ToneCurve::lut(ToneCurve::parse(pts[i + 1]));
    std::vector<float> rgb(256 * 3);
    for (int v = 0; v < 256; ++v) {
        const float f = master[v] * 255.0f;   // master は 0..1
        const int   lo = std::clamp(int(f), 0, 255), hi = std::min(lo + 1, 255);
        for (int i = 0; i < 3; ++i) rgb[v * 3 + i] = ch[i][lo] + (ch[i][hi] - ch[i][lo]) * (f - lo);
    }
    return rgb;
}
} // namespace

void ProcParams::readSwitches(const AppSettings& a)
{
    toneOn      = a.colorEnabled;
    rgbOn       = a.rgbEnabled;
    curveOn     = a.curveEnabled;
    gaussianOn  = a.gaussianfilterEnabled;
    sobelOn     = a.sobelfilterEnabled;
    averagingOn = a.averagingfilterEnabled;
}

bool ProcParams::switchesMatch(const AppSettings& a) const
{
    return toneOn == a.colorEnabled && rgbOn == a.rgbEnabled && curveOn == a.curveEnabled
        && gaussianOn == a.gaussianfilterEnabled && sobelOn == a.sobelfilterEnabled
        && averagingOn == a.averagingfilterEnabled;
}

void ProcParams::update(const AppSettings& a, const FilterTaps& gauss, const FilterTaps& avg)
{
    readSwitches(a);

    // 画像補正
    brightness = std::clamp(a.color_brightness, -100, 100) / 200.0f;          // ±0.5
    contrast   = 1.0f + std::clamp(a.color_contrast, -100, 100) / 100.0f;     // 0..2 倍
    shadows    = std::clamp(a.color_shadows, -100, 100) / 100.0f;             // -1..1
    highlights = std::clamp(a.color_highlights, -100, 100) / 100.0f;          // -1..1
    gamma      = std::clamp(a.color_gamma100, 10, 300) / 100.0f;
    saturation = std::clamp(a.color_saturation, 0, 200) / 100.0f;

    // 色補正
    for (int i = 0; i < 3; ++i) {
        gain[i]     = std::clamp(a.rgb_gain[i], 0, 200) / 100.0f;
        offset[i]   = std::clamp(a.rgb_offset[i], -100, 100) / 200.0f;         // ±0.5
        rgbGamma[i] = std::clamp(a.rgb_gamma100[i], 10, 300) / 100.0f;
    }
    // 色温度・ティント → R/G/B の倍率。輝度（Rec.709）で割って明るさが変わらないようにする
    const float t = std::clamp(a.color_temperature, -100, 100) / 100.0f;
    const float m = std::clamp(a.color_tint, -100, 100) / 100.0f;
    wb[0] = 1.0f + 0.25f * t;
    wb[1] = 1.0f - 0.25f * m;
    wb[2] = 1.0f - 0.25f * t;
    const float y = 0.2126f * wb[0] + 0.7152f * wb[1] + 0.0722f * wb[2];
    for (float& v : wb) v /= y;

    // トーンカーブ（文字列が変わったときだけ作り直す）
    if (a.curveEnabled) {
        const QString key = a.curve_pts[0] + '|' + a.curve_pts[1] + '|' + a.curve_pts[2] + '|' + a.curve_pts[3];
        if (curve.empty() || key != curveKey_) {
            curve = buildCurve(a.curve_pts);
            curveKey_ = key;
            ++curveSerial;
        }
    }

    // ガウシアン
    gaussianMode  = a.gaussian_mode == 1 ? 1 : 0;
    sharpenAmount = std::clamp(a.sharpen_amount, 0, 500) / 100.0f;
    gaussian      = gauss;

    // ソーベル（QML の sobel_mode 0 / 1 → 1 = エッジのみ / 2 = ピーキング）
    sobelMode     = a.sobel_mode == 1 ? 2 : 1;
    peakThreshold = std::clamp(a.peaking_threshold, 0, 100) / 100.0f;
    const int ci  = std::clamp(a.peaking_color, 0, 4);
    for (int i = 0; i < 3; ++i) peakColor[i] = kPeakColors[ci][i];

    // 平均化
    averaging = avg;
}
