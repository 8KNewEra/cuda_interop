#ifndef CUBE_LUT_H
#define CUBE_LUT_H

// ==============================================================
// .cube の 3D LUT（docs/PLAN_HDR.md 8）
//   3D の表だけを読む（1D の表・1D ＋ 3D は断る）。Qt・FFmpeg に依存しない
//   GPU に置くのは CUDA_ImageProcess::log_lut_table、引く式は cuda_kernels/log_color.h の logLut
// ==============================================================

#include "cuda_kernels/log_color.h"   // LogLutPx

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

struct CubeLut {
    static constexpr int kMaxSize = 129;
    int      size = 0;                               // 1 辺の段数（2..kMaxSize）
    float    min[3] = { 0, 0, 0 }, max[3] = { 1, 1, 1 };   // 入力の範囲（DOMAIN_MIN / MAX）
    std::vector<LogLutPx> px;                        // size³ 個。R が一番速く変わる
    uint64_t serial = 0;                             // 読むたびに変わる番号（GPU へ送り直す目印）

    // text = ファイルの中身。読めなければ false で、why に理由（画面に出す文）
    static bool parse(std::string_view text, CubeLut& out, std::string& why);
};

#endif // CUBE_LUT_H
