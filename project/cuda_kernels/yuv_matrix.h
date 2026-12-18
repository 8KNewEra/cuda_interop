// ==============================================================
// YUV → RGB の係数（色の行列とレンジ）。デコードの変換カーネル（decode_8bit.cu / decode_10bit.cu）へ値渡しする
//   行列とレンジはデコーダが開くときにストリームの情報から決める（decode_thread::set_color_info。docs/DECODE_CORE.md 5.4）。
//   VideoEngine が毎コマ makeYuvCoef で作ってカーネルへ渡す。.cu と C++ の両方から読む（Qt・FFmpeg に依存しない）
//   BT.709 の係数は以前のカーネルに書いていた値そのもの（BT.709 の素材は以前と 1 画素も変わらない）。
// ==============================================================
#ifndef YUV_MATRIX_H
#define YUV_MATRIX_H

enum YuvMatrixId {
    YUVMAT_BT709 = 0,
    YUVMAT_BT601,       // BT.470BG / SMPTE 170M
    YUVMAT_BT2020,      // 非定輝度。定輝度（BT2020_CL）も同じ係数で読む（近似）
    YUVMAT_SMPTE240M,
    YUVMAT_FCC
};

struct YuvCoef {
    // 正規化: Yn = (Y − yOff) / yDiv、Cn = (C − cOff) / cDiv（Y・C は入力のビット数の値のまま）
    float yOff, yDiv, cOff, cDiv;
    // RGB（0..1）: R = Yn + rv·Vn、G = Yn − gu·Un − gv·Vn、B = Yn + bu·Un
    float rv, gu, gv, bu;
    // 8bit 入力から 0..255 へ（bits = 8 で作ったときだけ使う）: R = ky·(Y − yOff) + krv·(V − cOff) …
    float ky, krv, kgu, kgv, kbu;
};

inline const char* yuvMatrixName(int m)
{
    switch (m) {
    case YUVMAT_BT601:     return "BT.601";
    case YUVMAT_BT2020:    return "BT.2020";
    case YUVMAT_SMPTE240M: return "SMPTE 240M";
    case YUVMAT_FCC:       return "FCC";
    default:               return "BT.709";
    }
}

// matrix: YuvMatrixId、full: full range（0..最大）なら true、bits: 入力の値のビット数（8 / 10）
inline YuvCoef makeYuvCoef(int matrix, bool full, int bits)
{
    YuvCoef c{};
    const float s = float(1 << (bits - 8));
    if (full) {
        const float maxv = float((1 << bits) - 1);
        c.yOff = 0.0f;      c.yDiv = maxv;
        c.cOff = 128.0f * s; c.cDiv = maxv;
    } else {
        c.yOff = 16.0f * s;  c.yDiv = 219.0f * s;
        c.cOff = 128.0f * s; c.cDiv = 224.0f * s;
    }

    double kr = 0.2126, kb = 0.0722;   // BT.709
    switch (matrix) {
    case YUVMAT_BT601:     kr = 0.299;  kb = 0.114;  break;
    case YUVMAT_BT2020:    kr = 0.2627; kb = 0.0593; break;
    case YUVMAT_SMPTE240M: kr = 0.212;  kb = 0.087;  break;
    case YUVMAT_FCC:       kr = 0.30;   kb = 0.11;   break;
    default: break;
    }
    const double kg = 1.0 - kr - kb;
    const double rv = 2.0 * (1.0 - kr), bu = 2.0 * (1.0 - kb);
    const double gu = 2.0 * kb * (1.0 - kb) / kg, gv = 2.0 * kr * (1.0 - kr) / kg;

    const bool bt709 = matrix != YUVMAT_BT601 && matrix != YUVMAT_BT2020 && matrix != YUVMAT_SMPTE240M && matrix != YUVMAT_FCC;
    if (bt709) {   // 以前のカーネルの値（丸めた係数）をそのまま使う
        c.rv = 1.5748f; c.gu = 0.1873f; c.gv = 0.4681f; c.bu = 1.8556f;
    } else {
        c.rv = float(rv); c.gu = float(gu); c.gv = float(gv); c.bu = float(bu);
    }

    if (bt709 && !full && bits == 8) {   // 以前の 8bit のカーネルの値
        c.ky = 1.1644f; c.krv = 1.7927f; c.kgu = 0.2132f; c.kgv = 0.5329f; c.kbu = 2.1124f;
    } else {
        const double ys = 255.0 / c.yDiv, cs = 255.0 / c.cDiv;
        c.ky  = float(ys);
        c.krv = float(c.rv * cs); c.kgu = float(c.gu * cs); c.kgv = float(c.gv * cs); c.kbu = float(c.bu * cs);
    }
    return c;
}

#endif // YUV_MATRIX_H
