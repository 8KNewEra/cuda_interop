#ifndef PIXFMT_LAYOUT_H
#define PIXFMT_LAYOUT_H
// ==============================================================
// CPU デコードの画素形式 → プレーンの読み方（cuda_kernels/plane_layout.h の PlaneLayout。docs/DECODE_CORE.md 4.1）
//   直接読めない形式（パレット・ビット詰め・ベイヤー・XYZ など）は swscale で並べ替えてから読む（色の計算はしない）
// ==============================================================
#include <stddef.h>
#include "cuda_kernels/plane_layout.h"

// pixfmt（AVPixelFormat）を直接読めるなら L と各プレーンの 1 行のバイト数を埋めて true
bool layout_from_pixfmt(int pixfmt, int width, int height, PlaneLayout& L, size_t rowBytes[3]);
// NVDEC の出力の面（swfmt: NV16・P216・YUV444P16 など）の読み方。depth = 素材のビット数
//   9bit 以上は 16bit の語の上に詰めて出るので、ずらして素材の値のまま読む（CPU デコードと同じ値・同じ係数になる）
bool layout_from_nvdec(int swfmt, int depth, int width, int height, PlaneLayout& L);
// 直接読めない形式の並べ替え先（8bit 以下: YUV なら yuv444p・それ以外は bgra / 9bit 以上: yuv444p16le・gbrp16le）。
//   swscale も読めなければ AV_PIX_FMT_NONE（-1）
int  sws_target_for(int pixfmt);
// CPU デコードの経路で表示できるか（直接か swscale 経由）
bool pixfmt_readable(int pixfmt);

#endif // PIXFMT_LAYOUT_H
