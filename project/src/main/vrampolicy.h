#pragma once
// VRAM の残し方（全体の何割を空けておくか）。表示の組・開くとき・画像処理の作業用で同じ値を使う。
//
// Windows（WDDM）は VRAM が足りなくても確保を失敗させず、メインメモリへ追い出して続ける。
// そのまま再生すると GUI スレッドがドライバの中で 1 回 0.3〜3 秒待たされ続けて固まる（落ちない・エラーも出ない）。
// NVIDIA の「CUDA - システムメモリ フォールバック ポリシー」を「優先しない」にしても同じだった。
// なので確保の前（または開いた直後）に空きを測り、この割合を残せなければ確保しない・再生しない。
//
// 実測（2026-12-12、32K 10bit、34.4 GB の GPU）:
//   - 4-4-4-4 は表示用 GPU の空き 1.8 GB（5%）で固まった。1-5-5-5 は空き約 6.2 GB（18%）で再生できた。
//   - 1-5-5-5（空き 6.4 GB）で画像処理の作業用 4.25 GB × 2 を確保すると溢れて固まった。
// 詳しくは DECODE_CORE.md 3.8・IMG_PROCESS_CORE.md 5。
//
// 書き出し（encodecontroller.cpp）と画像保存（videoengine_screenshot.cpp）は、終われば放すので別の決まり（kVramKeepOnce）。

#include <QString>
#include <cmath>
#include <cstddef>

constexpr double kVramKeepRatio = 0.10;
constexpr double kVramKeepOnce  = 0.5e9;   // 書き出し・画像保存で残す分（バイト）

// 画面に出す量は 1024 刻みの GB（性能 HUD・タスク マネージャー・エクスプローラーと同じ数え方）。ログと資料の実測は 1000 刻みのまま。
//   必要な量は切り上げ、空きは切り捨て（足りないのに同じ数字が並ばないように）
constexpr double kShownGB = 1024.0 * 1024.0 * 1024.0;
inline QString needGB(double bytes) { return QString::number(std::ceil(bytes / kShownGB * 10.0 - 1e-6) / 10.0, 'f', 1); }
inline QString freeGB(double bytes) { return QString::number(std::floor(std::fmax(0.0, bytes) / kShownGB * 10.0 + 1e-6) / 10.0, 'f', 1); }

// 警告の 1 行（必要 = 確保する量 ＋ 残す量）
inline QString vramNeedText(double needBytes, double freeBytes, double totalBytes)
{
    return QString("必要 %1 GB／空き %2 GB（GPU 全体 %3 GB）").arg(needGB(needBytes), freeGB(freeBytes), freeGB(totalBytes));
}

// 全体 totalBytes のうち残しておく量（バイト）
inline double vramKeepBytes(std::size_t totalBytes) { return double(totalBytes) * kVramKeepRatio; }
