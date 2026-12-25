#include "src/imageprocess/procparams.h"
#include "src/main/__global__.h"
#include "src/qmlui/settings/tonecurve.h"

#include <algorithm>
#include <array>
#include <cmath>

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

int hdrGradeScale(const AppSettings& a)
{
    static const QString env = qEnvironmentVariable("CUDA_VIEWER_HDR_GRADE").trimmed().toLower();
    if (env == "log") return HDR_GRADE_LOG;
    if (env == "pq")  return HDR_GRADE_PQ;
    return a.hdr_grade_scale == HDR_GRADE_LOG ? HDR_GRADE_LOG : HDR_GRADE_PQ;
}

// SDR と同じスライダーの値で、中間の明るさ（SDR の 0.5）の動く量が近くなるようにする
//   掛けるもの: SDR は 2.2 乗のカーブの上で掛けているので、リニアでは 2.2 乗。明るさは足し算なので段（2 倍）に直す（±0.5 → ±2 段）
//   足すもの  : 補正の目盛りは SDR の値より同じ量で大きく動く（PQ・ログとも約 1.5 倍）ので kAdd を掛ける
HdrGradeArgs ProcParams::hdrGrade() const
{
    constexpr float kPow = 2.2f, kAdd = kHdrGradeStep, kStops = 4.0f;
    HdrGradeArgs a = hdrGradeInit(hdrScale_);
    const float ev = toneOn ? std::exp2(brightness * kStops) : 1.0f;
    for (int i = 0; i < 3; ++i) {
        a.gain[i] = ev * (rgbOn ? hdrWb_[i] * std::pow(gain[i], kPow) : 1.0f);
        if (std::fabs(a.gain[i] - 1.0f) < 1e-6f) a.gain[i] = 1.0f;   // 色温度などが初期値のときの丸めの誤差
        else a.gainOn = 1;
    }
    if (toneOn) {
        a.contrast   = contrast;
        a.shadows    = shadows * 0.35f * kAdd;
        a.highlights = highlights * 0.35f * kAdd;
        a.gamma      = gamma;
        a.gradeOn    = contrast != 1.0f || shadows != 0.0f || highlights != 0.0f || gamma != 1.0f;
    }
    if (rgbOn) {
        for (int i = 0; i < 3; ++i) {
            a.offset[i]   = offset[i] * kAdd;
            a.rgbGamma[i] = rgbGamma[i];
            if (offset[i] != 0.0f || rgbGamma[i] != 1.0f) a.gradeOn = 1;
        }
        a.saturation = saturation;
        if (saturation != 1.0f) a.gradeOn = 1;
    }
    if (curveOn && curve.size() == 256 * 3) {
        a.curveOn = a.gradeOn = 1;
        a.curve   = curve.data();
    }
    return a;
}

void ProcParams::readSwitches(const AppSettings& a)
{
    toneOn      = a.colorEnabled;
    rgbOn       = a.rgbEnabled;
    curveOn     = a.curveEnabled;
    gaussianOn  = a.gaussianfilterEnabled;
    sobelOn     = a.sobelfilterEnabled;
    averagingOn = a.averagingfilterEnabled;
}

void ProcParams::update(const AppSettings& a, const FilterTaps& gauss, const FilterTaps& avg, bool hdr)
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
    //   HDR 用: リニアの倍率（2.2 乗）にして、BT.2020 の輝度で割る
    for (int i = 0; i < 3; ++i) hdrWb_[i] = std::pow(wb[i], 2.2f);
    const float yh = hdrGradeLuma({ hdrWb_[0], hdrWb_[1], hdrWb_[2] });
    for (float& v : hdrWb_) v /= yh;
    for (float& v : wb) v /= y;
    hdrScale_ = hdrGradeScale(a);

    // トーンカーブ（文字列が変わったときだけ作り直す）
    if (a.curveEnabled) {
        const QString* pts = hdr ? a.curve_pts_hdr : a.curve_pts;
        const QString key = pts[0] + '|' + pts[1] + '|' + pts[2] + '|' + pts[3];
        if (curve.empty() || key != curveKey_) {
            curve = buildCurve(pts);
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
