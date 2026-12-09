// ==============================================================
// タイル分割の動画の並び（タイルの本数の上限と、本数 → 列 × 行）
//   デコード（nvgpudecode）・変換（decode_rows / decode_10bit）・書き出し（save_encode / encode_rows）・UI（EncodeController）が
//   同じ上限と同じ並びを見るように、ここ 1 か所で決める。.cu と C++ の両方から読む（README.md の予定 3「3-1」）
//   タイルは左上から行ごとの順。1 本は NVDEC / NVENC の上限（HEVC・AV1 は 8192、H.264 は 4096）まで。
//   最大 4×4 = 16 本で、全体は 32768×32768 まで（32K = 30720×17280 は 7680×4320 の 4×4）
// ==============================================================
#ifndef TILE_LAYOUT_H
#define TILE_LAYOUT_H

constexpr int kMaxTiles = 16;

// 本数 → 列 × 行。扱えない本数なら false（cols / rows は 1×1）
inline bool tileGrid(int count, int& cols, int& rows)
{
    cols = 1; rows = 1;
    switch (count) {
    case 1:  return true;
    case 2:  cols = 2; rows = 1; return true;
    case 4:  cols = 2; rows = 2; return true;
    case 8:  cols = 4; rows = 2; return true;
    case 16: cols = 4; rows = 4; return true;
    default: return false;
    }
}

inline bool tileCountSupported(int count)
{
    int c = 1, r = 1;
    return tileGrid(count, c, r);
}

#endif // TILE_LAYOUT_H
