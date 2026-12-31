// ==============================================================
// タイル分割の入出力のカーネルへ値渡しする引数（8bit・10bit 共通。名前は最初に作った形式のまま）
//   .cu（decode_* / encode_*）と cuda_imageprocess.cpp の両方から読む。
//   注意: 並びを変えたら両方を再ビルドする（qmake の依存で .cu は自動で再コンパイル）
// ==============================================================
#ifndef TILES_10BIT_H
#define TILES_10BIT_H
#include <stddef.h>
#include <stdint.h>
#include "tile_layout.h"   // kMaxTiles
#include "chroma_format.h" // ChromaFmt

// NVDEC のタイル（デコード入力）。タイルは左上から行ごとの順。8bit の NV12 も同じ並びで渡す（decode_rows.cuh）
struct P010Tiles {
    const uint8_t* y [kMaxTiles];
    const uint8_t* uv[kMaxTiles];
    size_t         yp[kMaxTiles];
    size_t         uvp[kMaxTiles];
    int            cols;    // 横のタイル数（tile_layout.h の tileGrid）
    int            count;   // タイル数（1 / 2 / 4 / 8 / 16）
    int            srcW;    // 1 タイルの幅・高さ
    int            srcH;
    // 圧縮転送で届いたタイル（docs/DECODE_CORE.md 8.5.2）。packed[q] = 1 なら y / uv / v は詰めた並び
    //   （pitch = 1 行のバイト数）で、値はそのまま（P010 は >>6 済み）。delta = 1 なら行内の差分（ジグザグ）で、変換と一緒に戻す
    uint8_t        packed[kMaxTiles];
    int            delta;
    // 4:2:2 は uv の行数が Y と同じ。4:4:4 は uv = U の面、v = V の面（v はほかでは使わない）
    const uint8_t* v [kMaxTiles];
    size_t         vp[kMaxTiles];
    ChromaFmt      chroma;   // 起動するカーネルを選ぶ（CUDA_ImageProcess。カーネルの中では見ない）
};

// NVENC へ渡すタイル（エンコード出力）。タイルは左上から行ごとの順。10bit の P010 も同じ並びで渡す。
//   4:2:2 は uv の行数が Y と同じ。4:4:4 は uv = U の面、v = V の面（v はほかでは使わない）
struct NV12Tiles {
    uint8_t* y [kMaxTiles];
    uint8_t* uv[kMaxTiles];
    size_t   yp[kMaxTiles];
    size_t   uvp[kMaxTiles];
    int      cols;      // 横のタイル数
    int      count;     // タイル数
    int      outW;      // 1 タイルの幅・高さ
    int      outH;
    // 圧縮転送で送るタイル（encode_rows.cuh。docs/ENCODE_CORE.md 5.1）。packed[q] = 1 なら y / uv / v は XferCodec の
    //   詰めた並び（pitch = 1 行のバイト数）で、値はそのまま（P010 も <<6 しない）。delta = 1 なら行内の差分（ジグザグ）で書く
    //   （P010Tiles の packed / delta と対）
    uint8_t  packed[kMaxTiles];
    int      delta;
    uint8_t*  v [kMaxTiles];
    size_t    vp[kMaxTiles];
    ChromaFmt chroma;    // 起動するカーネルを選ぶ（CUDA_ImageProcess。カーネルの中では見ない）
};

#endif // TILES_10BIT_H
