// ==============================================================
// 画像の向き（回転・反転）。表示用の縮小（display_view.cu）・画像保存・画面の座標（VideoItem）・書き出しの印で共用
//   全解像度の画像はデコードしたままの向きで持ち、画素を読むときだけ「表示の位置 → 元画像の位置」に直す:
//     1. kTurnSwap なら x と y を入れ替える  2. kTurnFlipX / kTurnFlipY なら元画像の幅 / 高さから引く
//   この 3 ビットで 90° ごとの回転と反転の 8 通りが全部表せる。位置は端が 0 と幅の連続した座標（画素 i の中心は i + 0.5）
// ==============================================================
#ifndef ORIENTATION_H
#define ORIENTATION_H

#ifdef __CUDACC__
#define OR_HD __host__ __device__ __forceinline__
#else
#define OR_HD inline
#endif

enum TurnBits { kTurnFlipX = 1, kTurnFlipY = 2, kTurnSwap = 4 };   // 0 = そのまま

// 表示の位置 (dx, dy) → 元画像の位置（srcW × srcH）
OR_HD void turnToSource(int t, float srcW, float srcH, float dx, float dy, float& sx, float& sy)
{
    sx = (t & kTurnSwap) ? dy : dx;
    sy = (t & kTurnSwap) ? dx : dy;
    if (t & kTurnFlipX) sx = srcW - sx;
    if (t & kTurnFlipY) sy = srcH - sy;
}

// 同じく画素の番号で
OR_HD void turnToSourcePixel(int t, int srcW, int srcH, int dx, int dy, int& sx, int& sy)
{
    sx = (t & kTurnSwap) ? dy : dx;
    sy = (t & kTurnSwap) ? dx : dy;
    if (t & kTurnFlipX) sx = srcW - 1 - sx;
    if (t & kTurnFlipY) sy = srcH - 1 - sy;
}

// ---- 今の見え方 t に操作を重ねる ----
inline int turnRight(int t)   { return (t ^ kTurnSwap) ^ ((t & kTurnSwap) ? kTurnFlipX : kTurnFlipY); }   // 右へ 90°
inline int turnLeft(int t)    { return (t ^ kTurnSwap) ^ ((t & kTurnSwap) ? kTurnFlipY : kTurnFlipX); }   // 左へ 90°
inline int turnMirrorH(int t) { return t ^ ((t & kTurnSwap) ? kTurnFlipY : kTurnFlipX); }                 // 左右反転
inline int turnMirrorV(int t) { return t ^ ((t & kTurnSwap) ? kTurnFlipX : kTurnFlipY); }                 // 上下反転

// EXIF / TIFF の Orientation（1〜8。ほかは「そのまま」）
inline int turnFromExif(int o)
{
    static const int k[9] = { 0, 0, kTurnFlipX, kTurnFlipX | kTurnFlipY, kTurnFlipY,
                              kTurnSwap, kTurnSwap | kTurnFlipY, kTurnSwap | kTurnFlipX | kTurnFlipY, kTurnSwap | kTurnFlipX };
    return o >= 1 && o <= 8 ? k[o] : 0;
}

// 動画の表示行列（FFmpeg の AV_PKT_DATA_DISPLAYMATRIX。3×3 の 16.16 固定小数。元 → 表示: x' = m0·x + m3·y、y' = m1·x + m4·y）
//   90° ごとでない回転は、近いほうに丸める
inline int turnFromMatrix(const int* m)
{
    const double a = m[0], b = m[1], c = m[3], d = m[4];
    const double ad = (a < 0 ? -a : a) + (d < 0 ? -d : d), bc = (b < 0 ? -b : b) + (c < 0 ? -c : c);
    if (ad + bc == 0) return 0;                              // 壊れた行列
    if (bc > ad) return kTurnSwap | (b < 0 ? kTurnFlipX : 0) | (c < 0 ? kTurnFlipY : 0);
    return (a < 0 ? kTurnFlipX : 0) | (d < 0 ? kTurnFlipY : 0);
}
inline void turnToMatrix(int t, int* m)
{
    const int fx = (t & kTurnFlipX) ? -65536 : 65536, fy = (t & kTurnFlipY) ? -65536 : 65536;
    const bool s = (t & kTurnSwap) != 0;
    m[0] = s ? 0 : fx;  m[1] = s ? fx : 0;  m[2] = 0;
    m[3] = s ? fy : 0;  m[4] = s ? 0 : fy;  m[5] = 0;
    m[6] = 0;           m[7] = 0;           m[8] = 1 << 30;
}

#endif // ORIENTATION_H
