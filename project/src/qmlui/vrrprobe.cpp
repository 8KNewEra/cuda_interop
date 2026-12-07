#include "src/qmlui/vrrprobe.h"

#include <cmath>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <cwchar>
#endif

namespace VrrProbe {

namespace {
constexpr double kOffTolerance = 0.15;   // ログ用: 整数倍からこれ（周期に対する割合）より外れた間隔を「外れた」と数える
constexpr qint64 kWindowNs     = 250000000;   // 数える区切り（250ms）。全画面に入ってから見分けるまでの時間を決める
constexpr int    kMinCount     = 8;      // 区切りの中の間隔がこれより少なければ判定を変えない（VRR で 26ms 空く間も 9 個ほど入る）
constexpr double kHighMean     = 0.03;   // 区切りのずれの平均（符号つき）の大きさが周期のこれ以上なら VRR らしい
constexpr double kLowMean      = 0.01;   // これ以下なら固定らしい
constexpr int    kHighWindows  = 2;      // VRR とみなすまでに続ける区切りの数（一時的な乱れで切り替えない）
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

void GridFit::reset()
{
    *this = GridFit();
}

bool GridFit::add(qint64 nowNs, double intervalNs, double nominalNs)
{
    if (nominalNs <= 0) return false;
    const double k = std::round(intervalNs / nominalNs);
    if (k >= 1 && k <= 12) {   // 長く空いた間隔（止まっていた・寝ていた）は数えない
        const double res = intervalNs - k * nominalNs;   // 整数倍からのずれ（符号つき）
        ++n_;
        sumRes_ += res;
        if (std::abs(res) > nominalNs * kOffTolerance) ++off_;
    }
    if (startNs_ == 0) startNs_ = nowNs;
    if (nowNs - startNs_ < kWindowNs) return false;

    ratio_ = n_ > 0 ? double(off_) / n_ : 0;
    meanNs_ = n_ > 0 ? sumRes_ / n_ : 0;
    count_ = n_;
    if (n_ >= kMinCount) {
        const double m = std::abs(meanNs_) / nominalNs;
        if (m >= kHighMean) { if (++highRun_ >= kHighWindows) vrr_ = true; }
        else {
            highRun_ = 0;
            if (m <= kLowMean) vrr_ = false;
        }
    }
    startNs_ = nowNs; n_ = 0; off_ = 0; sumRes_ = 0;
    return true;
}

}
