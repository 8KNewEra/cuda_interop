#ifndef ENCODE_CHROMA_H
#define ENCODE_CHROMA_H

// 書き出しの色差（4:2:0 / 4:2:2 / 4:4:4）を決める所。設定画面と save_encode が同じ判定を使う（docs/PLAN_CHROMA.md）

#include "src/main/__global__.h"
extern "C" {
#include <libavutil/pixfmt.h>
}

// NVENC に渡す形式（10bit は上位詰め）
AVPixelFormat encodePixFmt(ChromaFmt c, bool tenBit);

// その GPU の HEVC で書き出せるか。GPU の世代と、FFmpeg の hevc_nvenc が受け取れる形式の一覧だけで決める（すぐ終わる）
//   4:2:2 は 12.0 以上（RTX 50 / RTX PRO Blackwell）。10.x の Blackwell（データセンター・Jetson）は数えない: Jetson Thor の NVENC は 4:2:2 に対応しない
bool encodeChromaOk(const GPUInfo& g, ChromaFmt c, bool tenBit);

// 実際に書き出す色差。希望（s.chroma）が使えなければ 4:2:0。4:2:0 のほかは HEVC で、対応する GPU が 1 枚でもあるときだけ
//   （タイルは対応する GPU だけに割り振る。EncodeController::gpuBlock）
ChromaFmt encode_chroma(const EncodeSettings& s, bool tenBit);

#endif // ENCODE_CHROMA_H
