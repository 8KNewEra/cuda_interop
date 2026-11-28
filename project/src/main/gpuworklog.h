#ifndef GPUWORKLOG_H
#define GPUWORKLOG_H

// ==============================================================
// GpuWorkLog（診断。CUDA_VIEWER_PRESENT_TRACE=<パス> のときだけ動く。どのスレッドから呼んでもよい）
//
//   責任: 表示用 GPU の重い仕事が GPU 上でいつ走ったかを、1 回 1 行で CSV に書くこと（<パス> の拡張子の前に _gpu を付けたファイル）。
//   Present ごとの記録（PresentTrace）と突き合わせて、描画や画面合成の時間帯にどの仕事が重なっていたかを見る。
//     ・expand  … デコーダが別 GPU のタイルを表示用 GPU で戻す（圧縮転送の解凍・2 段コピーの送り込み。xfer_stream_）
//     ・convert … engine の変換（YUV → RGBA。CUDA。interop の変換ストリーム）
//     ・process … engine の GL の処理（フィルタ・ヒストグラム・表示の最終パス）
//   時刻は mono_now_ns の時計の ms（絶対値。CUDA_VIEWER_LOG_FILE の行頭・PresentTrace の t0 と同じ時計）。
//   expand・convert の時刻は、ストリームがその位置に来たときに動く CPU のコールバックの時刻（GPU の実際より少し後になりうる）。
//   process は GL のタイムスタンプ
// ==============================================================

#include <cstdint>

class GpuWorkLog
{
public:
    static bool enabled();
    // kind: "expand" / "convert" / "process"。id: 区別用の番号（リングの段・upload の番号など）。どちらかの時刻が無ければ書かない
    static void add(const char* kind, long long id, int64_t startNs, int64_t endNs);
};

#endif // GPUWORKLOG_H
