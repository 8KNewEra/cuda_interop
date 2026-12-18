#pragma once
// FFmpeg のログ（av_log）を Qt のログへ流し、同じ内容はファイルごとに 1 回だけ出す。
//   壊れた素材ではパーサ・デコーダが 1 パケットごとに同じ警告を出し（"missing picture in access unit with size N" など）、
//   ループ再生では終端に着くたびに繰り返して、ほかのログが読めなくなる。
//   同じ内容 = 発信元（h264 など）と本文が数字を除いて同じもの。FFmpeg の AV_LOG_SKIP_REPEATED は
//   続けて全く同じ行しかまとめないので、サイズだけ違う行は減らない。
//   Qt のログへ流すので CUDA_VIEWER_LOG_FILE のファイルにも残る（以前は stderr だけ）。
namespace FfmpegLog {
void install();          // main で 1 回
void startNewFile();     // ファイルを開くたび（PlayerController::start_decode_thread）。省略した数をログに出して数え直す
}
