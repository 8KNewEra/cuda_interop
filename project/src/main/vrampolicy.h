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
// 画像保存（videoengine_screenshot.cpp）は保存のたびに作って放すので、別の決まり（固定 0.5 GB 残す）。

#include <cstddef>

constexpr double kVramKeepRatio = 0.10;

// 画面に出す量の 1 GB（1024 刻み。性能 HUD・タスク マネージャー・エクスプローラーと同じ数え方）。ログと資料の実測は 1000 刻みのまま
constexpr double kShownGB = 1024.0 * 1024.0 * 1024.0;

// 全体 totalBytes のうち残しておく量（バイト）
inline double vramKeepBytes(std::size_t totalBytes) { return double(totalBytes) * kVramKeepRatio; }
