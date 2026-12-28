// ==============================================================
// 変換しながら補正するカーネル（decode_8bit.cu / decode_10bit.cu の *_color_* / *_graded_*）が、
//   全解像度の入力（補正前）と処理後（補正後）のどこを書くか。決めるのは VideoEngine::writeArea
// ==============================================================
#ifndef WRITE_AREA_H
#define WRITE_AREA_H

#ifdef __CUDACC__
#define WA_HD __host__ __device__ __forceinline__
#else
#define WA_HD inline
#endif

// 変換しながら補正するとき、補正前（in）・補正後（out）のどこを書くか（元画像の画素。[x0, x1) × [y0, y1)）
//   両方を全画素に書くと 16K では間に合わないので、再生中は画面に出すのに要る所だけ書く:
//     比較表示は境目の片側ずつ、タイル境界の段差は境目の前後だけ、スポイトは 1 画素だけ補正前を書く
struct WriteArea
{
    int inAll = 0, outAll = 1;
    int inX0 = 0, inY0 = 0, inX1 = 0, inY1 = 0;       // 補正前を書く範囲（inAll でないとき）
    int outX0 = 0, outY0 = 0, outX1 = 0, outY1 = 0;   // 補正後を書く範囲（outAll でないとき）
    int tileW = 0, tileH = 0;                         // 0 でなければ、タイルの境目の前後 kSeamKeep 画素も補正前を書く
    int pickX = -1, pickY = -1;                       // この 1 画素も補正前を書く
};
constexpr int kCompareMargin = 256;                   // 比較表示の境目の両側に余分に書く幅（画素）。縮小の読みと、HDR 化で縞をならすときに見る所の分
constexpr int kSeamKeep = 4;                          // display_view.cu の seamScore が読むのは前後 2 画素

WA_HD bool inWriteRect(int x, int y, int x0, int y0, int x1, int y1) { return x >= x0 && x < x1 && y >= y0 && y < y1; }
WA_HD bool nearSeam(int v, int tile)
{
    if (tile <= 0) return false;
    const int m = v % tile;
    return m < kSeamKeep || m >= tile - kSeamKeep;
}
WA_HD bool writesInput(const WriteArea& a, int x, int y)
{
    return a.inAll || inWriteRect(x, y, a.inX0, a.inY0, a.inX1, a.inY1) || nearSeam(x, a.tileW) || nearSeam(y, a.tileH)
        || (x == a.pickX && y == a.pickY);
}
WA_HD bool writesOutput(const WriteArea& a, int x, int y)
{
    return a.outAll || inWriteRect(x, y, a.outX0, a.outY0, a.outX1, a.outY1);
}

#endif // WRITE_AREA_H
