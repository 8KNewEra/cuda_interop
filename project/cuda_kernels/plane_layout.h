// ==============================================================
// CPU デコードのプレーン → RGBA（読み方の表と、1 画素の変換。docs/DECODE_CORE.md 4.1）
//
//   CPU でデコードしたコマは、プレーンのまま GPU へ上げて CUDA で RGBA にする（RGBA にしてから上げるより転送が少なく、
//   色の計算も NVDEC の経路と同じ所でできる）。画素形式ごとにカーネルを書かず、FFmpeg の画素形式の表
//   （av_pix_fmt_desc_get）を「成分ごとに、どのプレーンの何バイト目から何ビット読むか」に落として渡す。
//   これで平面の YUV・半平面（NV12 など）・packed の YUV / RGB・平面の RGB・浮動小数を 1 本で読める。
//   表を作るのはデコーダ（cpudecode::setup_planes）。ここは FFmpeg にも Qt にも依存しない（.cu とホストの両方から読む）。
//
//   ・YUV: 8bit は RGBA8（NVDEC の NV12 と同じ式）、9〜16bit は RGBA16（P010 と同じ式。係数は値のビット数で作る）
//   ・RGB: 8bit 以下は RGBA8、9〜16bit は RGBA16（値 ÷ 最大値）。浮動小数（EXR など。リニア）は sRGB の明るさに直して RGBA16
//   ・GRAY（成分 1 つ）: 色差が中央の YUV として計算する（レンジは素材の情報どおり: PNG・TIFF はフル、動画のモノクロは limited）。
//                        浮動小数の GRAY は RGB と同じ扱い
//   ・アルファ: 画像（連番・1 枚）だけ読んで背景と重ねる（alpha_bg。docs/DECODE_CORE.md 4.1）。動画は読まない（不透明）
//       整数の素材はアルファが掛かっていない（ストレート。PNG）、浮動小数はもう掛かっている（EXR の決まり）として計算する
// ==============================================================
#ifndef PLANE_LAYOUT_H
#define PLANE_LAYOUT_H

#include <stdint.h>
#include <stddef.h>
#include <math.h>
#include "yuv_matrix.h"

#ifdef __CUDACC__
#define PL_HD __host__ __device__ __forceinline__
#else
#define PL_HD inline
#endif

enum PlaneKind {
    PLK_NONE = 0,
    PLK_YUV,     // c[0] = Y, c[1] = U（Cb）, c[2] = V（Cr）
    PLK_RGB,     // c[0] = R, c[1] = G, c[2] = B
    PLK_GRAY     // c[0] だけ
};

// 透明な所の背景（設定 alpha_bg）
enum AlphaBg {
    ALPHA_BG_IGNORE = 0,    // アルファを見ない（不透明として出す）
    ALPHA_BG_BLACK,
    ALPHA_BG_WHITE,
    ALPHA_BG_CHECKER,       // 画面だけ市松模様。全解像度の画像は黒と重ねて A にアルファを残し、模様は表示用の縮小で足す（display_view.cu）
    ALPHA_BG_KEEP           // 画像保存だけ（設定には無い）: 背景と重ねず、元の色（ストレート）と A をそのまま
};

// 1 成分の読み方（AVComponentDescriptor と同じ意味。値は画素の先頭からのバイト数・ビット数）
struct PlaneComp {
    uint8_t plane  = 0;   // どのプレーン（0..2）
    uint8_t step   = 0;   // 隣の画素（間引いた成分は間引いた後の隣）まで何バイト
    uint8_t offset = 0;   // 画素の先頭から何バイト目に値の語があるか
    uint8_t shift  = 0;   // 語を右へ何ビットずらすと値か
    uint8_t depth  = 0;   // 値のビット数（浮動小数は 16 = half / 32 = float）
    uint8_t bytes  = 0;   // 語のバイト数（1..4）
};

struct PlaneLayout {
    int kind     = PLK_NONE;
    int log2_cw  = 0;     // YUV の色差の間引き（横・縦。4:2:0 は 1・1、4:2:2 は 1・0）
    int log2_ch  = 0;
    int is_be    = 0;     // 語がビッグエンディアン
    int is_float = 0;     // 値が浮動小数（リニア）
    int flip_y   = 0;     // 下から上に並んだコマ（linesize が負）を逆順のまま上げた: 読むときに行を返す
    int planes   = 0;     // 上げるプレーンの数（1..3）
    int rows[3]  = {};    // 各プレーンの行数（flip_y で使う）
    PlaneComp c[3];

    // アルファ（a.bytes == 0 = 無い・読まない）と、重ねる背景（ALPHA_BG_*。VideoEngine が設定から入れる）
    PlaneComp a;
    int alpha_bg = 0;

    // 色でない浮動小数（EXR の深度・法線など）: 値 × view_mul ＋ view_add をそのまま 0..1 の明るさにする（sRGB に直さない）
    int   view = 0;
    float view_mul = 1.0f, view_add = 0.0f;

    PL_HD bool hasAlpha() const { return a.bytes > 0; }
    PL_HD bool valid() const { return kind != PLK_NONE && planes > 0; }
    // YUV の式で計算するか（YUV と、整数の GRAY）。係数は c[0].depth のビット数で作る
    PL_HD bool usesYuvMath() const { return kind == PLK_YUV || (kind == PLK_GRAY && !is_float); }
    // RGBA16 に書くか（9bit 以上の成分・浮動小数がある）
    PL_HD bool wants16() const {
        if (is_float) return true;
        for (int i = 0; i < 3; i++) if (c[i].depth > 8) return true;
        return false;
    }
};

// プレーンの先頭と pitch（カーネルへ値渡し）
struct PlanePtrs {
    const uint8_t* p[3]  = {};
    size_t         pitch[3] = {};
};

struct PlRgba8  { uint8_t  r, g, b, a; };
struct PlRgba16 { uint16_t r, g, b, a; };

// ---------------------------------------------------------------
// 成分・プレーンの取り出し
//   カーネルの引数の配列を実行時の番号で引かない（L.c[ci]・s.p[c.plane] の形）。nvcc 13 で、引数の先頭に SplitSurf がある
//   本番のカーネルだけ U が輝度のプレーンの左端から読まれる誤りが出た（同じ式を SplitSurf の無いカーネルで動かすと正しい）。
//   値で取り出し、番号は定数の分岐で選ぶ
// ---------------------------------------------------------------
PL_HD PlaneComp pl_comp(const PlaneLayout& L, int ci)
{
    return ci == 0 ? L.c[0] : (ci == 1 ? L.c[1] : (ci == 2 ? L.c[2] : L.a));   // 3 = アルファ
}

PL_HD void pl_plane(const PlanePtrs& s, const PlaneLayout& L, int plane, const uint8_t*& base, size_t& pitch, int& rows)
{
    if (plane == 0)      { base = s.p[0]; pitch = s.pitch[0]; rows = L.rows[0]; }
    else if (plane == 1) { base = s.p[1]; pitch = s.pitch[1]; rows = L.rows[1]; }
    else                 { base = s.p[2]; pitch = s.pitch[2]; rows = L.rows[2]; }
}

// ---------------------------------------------------------------
// 1 成分の語を読む（バイトごとに組み立てる: 揃っていない位置・ビッグエンディアンも同じ式）
// ---------------------------------------------------------------
PL_HD uint32_t pl_word(const PlanePtrs& s, const PlaneLayout& L, int ci, int x, int y)
{
    const PlaneComp c = pl_comp(L, ci);
    const uint8_t* base;
    size_t pitch;
    int rows;
    pl_plane(s, L, c.plane, base, pitch, rows);
    int sx = x, sy = y;
    if (L.kind == PLK_YUV && ci > 0 && ci < 3) { sx >>= L.log2_cw; sy >>= L.log2_ch; }
    if (L.flip_y) sy = rows - 1 - sy;
    const uint8_t* p = base + (size_t)sy * pitch + (size_t)sx * c.step + c.offset;
    uint32_t w = 0;
    if (L.is_be) {
        for (int i = 0; i < c.bytes; i++) w = (w << 8) | p[i];
    } else {
        for (int i = 0; i < c.bytes; i++) w |= uint32_t(p[i]) << (8 * i);
    }
    return w;
}

// 整数の値（shift と depth で切り出す）
PL_HD int pl_int(const PlanePtrs& s, const PlaneLayout& L, int ci, int x, int y)
{
    const PlaneComp c = pl_comp(L, ci);
    const uint32_t w = pl_word(s, L, ci, x, y) >> c.shift;
    return int(c.depth >= 32 ? w : (w & ((1u << c.depth) - 1u)));
}

// half（IEEE 754 binary16）→ float（ホストと GPU で同じ式）
PL_HD float pl_half_to_float(uint32_t h)
{
    const uint32_t s = (h >> 15) & 1u, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
    float v;
    if (e == 0)       v = float(m) * (1.0f / 16777216.0f);              // 非正規化数（m × 2^-24）
    else if (e == 31) v = m ? 0.0f : 65504.0f;                          // NaN は 0、∞ は最大値に寄せる
    else {
        // 1.m × 2^(e − 15)
        float f = 1.0f + float(m) * (1.0f / 1024.0f);
        int ex = int(e) - 15;
        while (ex > 0) { f *= 2.0f; ex--; }
        while (ex < 0) { f *= 0.5f; ex++; }
        v = f;
    }
    return s ? -v : v;
}

PL_HD float pl_float(const PlanePtrs& s, const PlaneLayout& L, int ci, int x, int y)
{
    const uint32_t w = pl_word(s, L, ci, x, y);
    if (pl_comp(L, ci).depth == 16) return pl_half_to_float(w);
    union { uint32_t u; float f; } cv;
    cv.u = w;
    return cv.f != cv.f ? 0.0f : cv.f;   // NaN は 0
}

// ---------------------------------------------------------------
// 出力の 1 チャンネル（以前のカーネルの式そのまま: decode_8bit.cu の yuv8_to_rgba_8bit、decode_10bit.cu の to_u16）
// ---------------------------------------------------------------
PL_HD uint16_t pl_to_u16(float v)
{
    v = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
    return (uint16_t)(v * 65535.0f + 0.5f);
}

PL_HD uint8_t pl_to_u8_trunc(float v)   // 8bit の YUV の式（小数点以下は切り捨て）
{
    v = v < 0.0f ? 0.0f : (v > 255.0f ? 255.0f : v);
    return (uint8_t)v;
}

// リニア → sRGB の明るさ（浮動小数の素材。EXR などはリニアで入っている）
PL_HD float pl_linear_to_srgb(float v)
{
    v = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
    return v <= 0.0031308f ? 12.92f * v : 1.055f * powf(v, 1.0f / 2.4f) - 0.055f;
}

// アルファ 0..1
PL_HD float pl_alpha(const PlanePtrs& s, const PlaneLayout& L, int x, int y)
{
    const PlaneComp c = pl_comp(L, 3);
    const float v = L.is_float ? pl_float(s, L, 3, x, y)
                               : (float)((double)((uint32_t)pl_int(s, L, 3, x, y)) / (double)((1u << c.depth) - 1u));
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}

// 背景と重ねる（整数の素材。sRGB の値のまま。画像ソフトのふつうの重ね方と同じ）
PL_HD void pl_blend8(const PlanePtrs& s, const PlaneLayout& L, int x, int y, PlRgba8& o)
{
    if (L.a.bytes == 0 || L.alpha_bg == ALPHA_BG_IGNORE) return;
    const int A = (int)(pl_alpha(s, L, x, y) * 255.0f + 0.5f);
    if (L.alpha_bg == ALPHA_BG_KEEP) { o.a = (uint8_t)A; return; }
    const int bg = L.alpha_bg == ALPHA_BG_WHITE ? 255 * (255 - A) : 0;
    o.r = (uint8_t)((o.r * A + bg + 127) / 255);
    o.g = (uint8_t)((o.g * A + bg + 127) / 255);
    o.b = (uint8_t)((o.b * A + bg + 127) / 255);
    if (L.alpha_bg == ALPHA_BG_CHECKER) o.a = (uint8_t)A;
}

PL_HD void pl_blend16(const PlanePtrs& s, const PlaneLayout& L, int x, int y, PlRgba16& o)
{
    if (L.a.bytes == 0 || L.alpha_bg == ALPHA_BG_IGNORE) return;
    const float A = pl_alpha(s, L, x, y);
    if (!L.is_float && L.alpha_bg != ALPHA_BG_KEEP) {
        const float bg = L.alpha_bg == ALPHA_BG_WHITE ? 65535.0f * (1.0f - A) : 0.0f;
        o.r = (uint16_t)(o.r * A + bg + 0.5f);
        o.g = (uint16_t)(o.g * A + bg + 0.5f);
        o.b = (uint16_t)(o.b * A + bg + 0.5f);
    }
    if (L.alpha_bg == ALPHA_BG_CHECKER || L.alpha_bg == ALPHA_BG_KEEP) o.a = (uint16_t)(A * 65535.0f + 0.5f);
}

// ---------------------------------------------------------------
// 1 画素 → RGBA8（8bit 以下の素材）
//   YUV: c は 8bit で作った係数（makeYuvCoef(…, 8)）。NV12・以前の yuv420p / yuv422p / uyvy422 のカーネルと同じ式
// ---------------------------------------------------------------
PL_HD PlRgba8 pl_pixel_rgba8(const PlanePtrs& s, const PlaneLayout& L, int x, int y, const YuvCoef& c)
{
    PlRgba8 o;
    o.a = 255;
    if (L.usesYuvMath()) {
        const bool gray = L.kind == PLK_GRAY;
        const float fY = (float)pl_int(s, L, 0, x, y) - c.yOff;
        const float fU = gray ? 0.0f : (float)pl_int(s, L, 1, x, y) - c.cOff;
        const float fV = gray ? 0.0f : (float)pl_int(s, L, 2, x, y) - c.cOff;
        o.r = pl_to_u8_trunc(c.ky * fY + c.krv * fV);
        o.g = pl_to_u8_trunc(c.ky * fY - c.kgu * fU - c.kgv * fV);
        o.b = pl_to_u8_trunc(c.ky * fY + c.kbu * fU);
        pl_blend8(s, L, x, y, o);
        return o;
    }
    uint8_t v[3];
    const int n = L.kind == PLK_GRAY ? 1 : 3;
    for (int i = 0; i < n; i++) {
        const int d = pl_comp(L, i).depth;
        const int iv = pl_int(s, L, i, x, y);
        v[i] = d == 8 ? (uint8_t)iv : (uint8_t)((iv * 255 + ((1 << d) - 1) / 2) / ((1 << d) - 1));   // 5・6bit（RGB565 など）は丸めて広げる
    }
    if (n == 1) v[1] = v[2] = v[0];
    o.r = v[0]; o.g = v[1]; o.b = v[2];
    pl_blend8(s, L, x, y, o);
    return o;
}

// ---------------------------------------------------------------
// 1 画素 → RGBA16（9bit 以上・浮動小数の素材）
//   YUV: c は値のビット数で作った係数（makeYuvCoef(…, depth)）。以前の yuv420p10 / yuv422p10 のカーネル・P010 と同じ式
//   RGB: 値 ÷ 最大値（以前の gbrp10 のカーネルと同じ式）
// ---------------------------------------------------------------
PL_HD PlRgba16 pl_pixel_rgba16(const PlanePtrs& s, const PlaneLayout& L, int x, int y, const YuvCoef& c)
{
    PlRgba16 o;
    o.a = 65535;
    if (L.usesYuvMath()) {
        const bool gray = L.kind == PLK_GRAY;
        const float Yf = (pl_int(s, L, 0, x, y) - c.yOff) / c.yDiv;
        const float Uf = gray ? 0.0f : (pl_int(s, L, 1, x, y) - c.cOff) / c.cDiv;
        const float Vf = gray ? 0.0f : (pl_int(s, L, 2, x, y) - c.cOff) / c.cDiv;
        o.r = pl_to_u16(Yf + c.rv * Vf);
        o.g = pl_to_u16(Yf - c.gu * Uf - c.gv * Vf);
        o.b = pl_to_u16(Yf + c.bu * Uf);
        pl_blend16(s, L, x, y, o);
        return o;
    }
    uint16_t v[3];
    const int n = L.kind == PLK_GRAY ? 1 : 3;
    // 浮動小数（アルファは掛かっている）に白を足すのはリニアのまま
    const float add = L.is_float && L.a.bytes > 0 && L.alpha_bg == ALPHA_BG_WHITE ? 1.0f - pl_alpha(s, L, x, y) : 0.0f;
    // 元の色のまま保存するときは、掛かっているアルファを割って戻す（A = 0 の所は黒）
    float mul = 1.0f;
    if (L.is_float && L.a.bytes > 0 && L.alpha_bg == ALPHA_BG_KEEP) {
        const float A = pl_alpha(s, L, x, y);
        mul = A > 0.0f ? 1.0f / A : 0.0f;
    }
    for (int i = 0; i < n; i++) {
        if (L.is_float && L.view) {
            v[i] = pl_to_u16(pl_float(s, L, i, x, y) * L.view_mul + L.view_add);
        } else if (L.is_float) {
            v[i] = pl_to_u16(pl_linear_to_srgb(pl_float(s, L, i, x, y) * mul + add));
        } else {
            const int d = pl_comp(L, i).depth;
            v[i] = pl_to_u16(pl_int(s, L, i, x, y) / (float)((1 << d) - 1));
        }
    }
    if (n == 1) v[1] = v[2] = v[0];
    o.r = v[0]; o.g = v[1]; o.b = v[2];
    pl_blend16(s, L, x, y, o);
    return o;
}

// ---------------------------------------------------------------
// 1 画素の信号（R'G'B'）を 0..1 に切らずに返す（整数の素材。Log 用）。式は pl_pixel_rgba16 と同じ。c は値のビット数で作った係数
// ---------------------------------------------------------------
PL_HD void pl_signal(const PlanePtrs& s, const PlaneLayout& L, int x, int y, const YuvCoef& c, float& r, float& g, float& b)
{
    if (L.kind == PLK_RGB) {
        r = pl_int(s, L, 0, x, y) / (float)((1 << pl_comp(L, 0).depth) - 1);
        g = pl_int(s, L, 1, x, y) / (float)((1 << pl_comp(L, 1).depth) - 1);
        b = pl_int(s, L, 2, x, y) / (float)((1 << pl_comp(L, 2).depth) - 1);
        return;
    }
    const bool gray = L.kind == PLK_GRAY;
    const float Yf = (pl_int(s, L, 0, x, y) - c.yOff) / c.yDiv;
    const float Uf = gray ? 0.0f : (pl_int(s, L, 1, x, y) - c.cOff) / c.cDiv;
    const float Vf = gray ? 0.0f : (pl_int(s, L, 2, x, y) - c.cOff) / c.cDiv;
    r = Yf + c.rv * Vf;
    g = Yf - c.gu * Uf - c.gv * Vf;
    b = Yf + c.bu * Uf;
}

#endif // PLANE_LAYOUT_H
