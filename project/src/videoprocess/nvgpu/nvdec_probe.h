#ifndef NVDEC_PROBE_H
#define NVDEC_PROBE_H
// ==============================================================
// NVDEC で扱えるかを GPU に聞く（docs/DECODE_CORE.md 3.1）
//   4:2:0（H.264 は 8bit・4096 以下、HEVC / AV1 / VP9 は 10bit・8192 以下）はどの世代でも扱えるので聞かない。
//   そのほか（4:4:4・4:2:2・12bit・H.264 の 10bit と 4096 超）は世代で違う:
//     HEVC 4:4:4（12bit まで）は Turing から、H.264 / HEVC の 4:2:2 と H.264 の 10bit は Blackwell から。H.264 / AV1 の 4:4:4 は無い
// ==============================================================
#include <QString>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
}

// 同時に使えるデコード用の面の数（cuvid の surfaces。リング 8 段 ＋ 余裕。nvgpudecode と、試しに開くとき）
constexpr int kNvdecSurfaces = 8 + 20;

// GPU gpu の FFmpeg デバイスコンテキストを作る（gpu が今の CUDA デバイスであること）。戻り値は FFmpeg のエラー（0 以上 = できた）
//   shared: Runtime API と同じコンテキストか（同じなら NVDEC の出力の完了をイベントで待てる）
int nvdecCreateDevice(AVBufferRef** out, int gpu, bool& shared);

// *_cuvid の名前（無ければ nullptr）
const char* nvdecDecoderName(AVCodecID codec);

// NVDEC の基数（cuvidGetDecoderCaps の nNumNVDECs）。取れない・この形式を扱えないなら 0。性能 HUD のデコード上限の目安に使う
//   1 タイル = 1 セッション = 1 基なので、タイル数が基数より少ない GPU は一部の基が遊ぶ
//   log2cw / log2ch: 色差の間引き（4:2:0 = 1・1、4:2:2 = 1・0、4:4:4 = 0・0）
int nvdecEngines(int gpu, AVCodecID codec, int log2cw, int log2ch, int bitdepth);

// この映像（fmt の stream 番）を GPU gpu の NVDEC で開けるか。GPU に聞いてから、最初の 1 コマを実際にデコードして確かめる
//   （GPU が扱えても、FFmpeg が 4:2:2 を入れずにビルドされていることがある）。fmt のパケットを読み進めるので、呼んだ後は閉じるだけにする
bool nvdecTryStream(AVFormatContext* fmt, int stream, int gpu);

#endif // NVDEC_PROBE_H
