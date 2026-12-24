#include "src/qmlui/present/vblankmeasure.h"

#include <algorithm>
#include <cmath>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <cwchar>
#endif

namespace VblankMeasure {

namespace {
constexpr double kMinIntervalNs = 3e6;         // 数える間隔（3〜50ms。333〜20Hz）
constexpr double kMaxIntervalNs = 50e6;
constexpr double kAverageGain   = 0.02;        // 周期の移動平均の重み

constexpr qint64 kWindowNs     = 250000000;    // VRR を数える区切り（250ms）。全画面に入ってから見分けるまでの時間を決める
constexpr int    kMinCount     = 8;            // 区切りの中の間隔がこれより少なければ判定を変えない（VRR で 26ms 空く間も 9 個ほど入る）
constexpr double kHighMean     = 0.03;         // ずれの平均の大きさが周期のこれ以上なら VRR らしい
constexpr double kLowMean      = 0.01;         // これ以下なら固定らしい
constexpr int    kHighWindows  = 2;            // VRR とみなすまでに続ける区切りの数（一時的な乱れで切り替えない）
}

double refreshHz(const wchar_t* gdiName)
{
#ifdef _WIN32
    if (!gdiName) return 0;
    // 表示の構成（QueryDisplayConfig）から、このモニターのパスのリフレッシュを分数のまま取る（239.96Hz なども正確）
    UINT32 nPath = 0, nMode = 0;
    if (GetDisplayConfigBufferSizes(QDC_ONLY_ACTIVE_PATHS, &nPath, &nMode) == ERROR_SUCCESS && nPath > 0) {
        DISPLAYCONFIG_PATH_INFO* paths = new DISPLAYCONFIG_PATH_INFO[nPath];
        DISPLAYCONFIG_MODE_INFO* modes = new DISPLAYCONFIG_MODE_INFO[nMode];
        double hz = 0;
        if (QueryDisplayConfig(QDC_ONLY_ACTIVE_PATHS, &nPath, paths, &nMode, modes, nullptr) == ERROR_SUCCESS) {
            for (UINT32 i = 0; i < nPath && hz <= 0; ++i) {
                DISPLAYCONFIG_SOURCE_DEVICE_NAME src = {};
                src.header.type      = DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME;
                src.header.size      = sizeof(src);
                src.header.adapterId = paths[i].sourceInfo.adapterId;
                src.header.id        = paths[i].sourceInfo.id;
                if (DisplayConfigGetDeviceInfo(&src.header) != ERROR_SUCCESS) continue;
                if (std::wcscmp(src.viewGdiDeviceName, gdiName) != 0) continue;
                const DISPLAYCONFIG_RATIONAL r = paths[i].targetInfo.refreshRate;
                if (r.Denominator > 0 && r.Numerator > 0) hz = double(r.Numerator) / double(r.Denominator);
            }
        }
        delete[] paths;
        delete[] modes;
        if (hz > 0) return hz;
    }
    // 取れなければ整数の Hz（GDI）
    DEVMODEW dm = {};
    dm.dmSize = sizeof(dm);
    if (EnumDisplaySettingsW(gdiName, ENUM_CURRENT_SETTINGS, &dm) && dm.dmDisplayFrequency > 1)
        return double(dm.dmDisplayFrequency);
#else
    Q_UNUSED(gdiName);
#endif
    return 0;
}

bool Period::add(double intervalNs)
{
    if (intervalNs < kMinIntervalNs || intervalNs > kMaxIntervalNs) return false;
    if (n_ < kWarmup) {
        first_[n_] = intervalNs;
        double sorted[kWarmup];
        std::copy(first_, first_ + n_ + 1, sorted);
        std::sort(sorted, sorted + n_ + 1);
        perNs_ = sorted[n_ / 2];
    } else {
        // 1 周期ぶんの間隔だけ平均に入れる（取りこぼして 2〜3 周期ぶん空いたものは周期の数で割る）
        const double k = std::round(intervalNs / perNs_);
        if (k >= 1 && k <= 3) perNs_ += (intervalNs / k - perNs_) * kAverageGain;
    }
    if (n_ < 1000000) ++n_;
    return true;
}

bool VrrFit::add(qint64 nowNs, double intervalNs, double nominalNs)
{
    if (nominalNs <= 0) return false;
    const double k = std::round(intervalNs / nominalNs);
    if (k >= 1 && k <= 12) {   // 長く空いた間隔（止まっていた・寝ていた）は数えない
        ++n_;
        sumNs_ += intervalNs - k * nominalNs;
    }
    if (startNs_ == 0) startNs_ = nowNs;
    if (nowNs - startNs_ < kWindowNs) return false;

    meanNs_ = n_ > 0 ? sumNs_ / n_ : 0;
    count_  = n_;
    if (n_ >= kMinCount) {
        const double m = std::abs(meanNs_) / nominalNs;
        if (m >= kHighMean) { if (++highRun_ >= kHighWindows) vrr_ = true; }
        else {
            highRun_ = 0;
            if (m <= kLowMean) vrr_ = false;
        }
    }
    startNs_ = nowNs; n_ = 0; sumNs_ = 0;
    return true;
}

}
