#include "src/videoprocess/cpu/pixfmt_layout.h"

#include <cstring>
extern "C" {
#include <libavutil/pixdesc.h>
#include <libavutil/imgutils.h>
#include <libavutil/common.h>
#include <libswscale/swscale.h>
}

namespace {
// 表に書けても、1 画素の並びが step で表せない形式（4 画素で 6 バイトなど）
bool layoutUnusable(const AVPixFmtDescriptor* d)
{
    return std::strcmp(d->name, "uyyvyy411") == 0;
}
}

bool layout_from_pixfmt(int pixfmt, int width, int height, PlaneLayout& L, size_t rowBytes[3])
{
    L = PlaneLayout{};
    const AVPixelFormat pf = static_cast<AVPixelFormat>(pixfmt);
    const AVPixFmtDescriptor* d = av_pix_fmt_desc_get(pf);
    if (!d || width <= 0 || height <= 0) return false;
    if (d->flags & (AV_PIX_FMT_FLAG_PAL | AV_PIX_FMT_FLAG_BITSTREAM | AV_PIX_FMT_FLAG_HWACCEL | AV_PIX_FMT_FLAG_BAYER)) return false;
    if (std::strncmp(d->name, "xyz", 3) == 0 || layoutUnusable(d)) return false;   // XYZ は色の計算が別

    const bool rgb   = d->flags & AV_PIX_FMT_FLAG_RGB;
    const bool flt   = d->flags & AV_PIX_FMT_FLAG_FLOAT;
    const bool alpha = d->flags & AV_PIX_FMT_FLAG_ALPHA;
    const int  ncolor = d->nb_components - (alpha ? 1 : 0);
    if (ncolor == 1)       L.kind = PLK_GRAY;
    else if (ncolor == 3)  L.kind = rgb ? PLK_RGB : PLK_YUV;
    else return false;
    if (L.kind == PLK_YUV && (flt || d->log2_chroma_w > 2 || d->log2_chroma_h > 2)) return false;

    for (int i = 0; i < ncolor; i++) {
        const AVComponentDescriptor& c = d->comp[i];   // RGB の形式も comp[0..2] = R, G, B（プレーンの順とは別）
        if (c.plane > 2 || c.step <= 0 || c.step > 255 || c.offset < 0 || c.offset > 255) return false;
        if (flt ? (c.depth != 16 && c.depth != 32) : (c.depth < 1 || c.depth > 16)) return false;
        if (L.kind == PLK_YUV && (c.depth < 8 || c.depth != d->comp[0].depth)) return false;
        const int bytes = flt ? c.depth / 8 : (c.shift + c.depth + 7) / 8;
        if (bytes < 1 || bytes > 4) return false;
        PlaneComp& o = L.c[i];
        o.plane  = uint8_t(c.plane);
        o.step   = uint8_t(c.step);
        o.offset = uint8_t(c.offset);
        o.shift  = uint8_t(c.shift);
        o.depth  = uint8_t(c.depth);
        o.bytes  = uint8_t(bytes);
        if (c.plane + 1 > L.planes) L.planes = c.plane + 1;
    }
    // アルファは色と同じプレーンにあるときだけ（プレーン 4 枚の形式は上げる先が 3 枚まで）
    if (alpha) {
        const AVComponentDescriptor& c = d->comp[ncolor];
        const int bytes = flt ? c.depth / 8 : (c.shift + c.depth + 7) / 8;
        if (c.plane < L.planes && c.step > 0 && c.step <= 255 && c.offset >= 0 && c.offset <= 255 && bytes >= 1 && bytes <= 4
            && (flt ? (c.depth == 16 || c.depth == 32) : (c.depth >= 1 && c.depth <= 16))) {
            L.a.plane  = uint8_t(c.plane);
            L.a.step   = uint8_t(c.step);
            L.a.offset = uint8_t(c.offset);
            L.a.shift  = uint8_t(c.shift);
            L.a.depth  = uint8_t(c.depth);
            L.a.bytes  = uint8_t(bytes);
        }
    }
    L.log2_cw  = L.kind == PLK_YUV ? d->log2_chroma_w : 0;
    L.log2_ch  = L.kind == PLK_YUV ? d->log2_chroma_h : 0;
    L.is_be    = (d->flags & AV_PIX_FMT_FLAG_BE) ? 1 : 0;
    L.is_float = flt ? 1 : 0;

    int lines[4] = {};
    if (av_image_fill_linesizes(lines, pf, width) < 0) return false;
    for (int p = 0; p < 3; p++) {
        rowBytes[p] = p < L.planes ? size_t(lines[p]) : 0;
        // FFmpeg と同じ: プレーン 1・2 は縦の間引きぶん少ない（RGB の形式は間引き 0）
        L.rows[p] = p < L.planes ? ((p == 1 || p == 2) ? AV_CEIL_RSHIFT(height, d->log2_chroma_h) : height) : 0;
        if (p < L.planes && rowBytes[p] == 0) return false;
    }
    return true;
}

bool layout_from_nvdec(int swfmt, int depth, int width, int height, PlaneLayout& L)
{
    size_t rowBytes[3];
    if (!layout_from_pixfmt(swfmt, width, height, L, rowBytes) || L.kind != PLK_YUV || L.is_float || L.is_be) return false;
    if ((L.c[0].bytes == 2) != (depth > 8) || depth < 8 || depth > 16) return false;
    if (depth > 8)
        for (PlaneComp& c : L.c) { c.shift = uint8_t(16 - depth); c.depth = uint8_t(depth); }
    return true;
}

int sws_target_for(int pixfmt)
{
    const AVPixelFormat pf = static_cast<AVPixelFormat>(pixfmt);
    const AVPixFmtDescriptor* d = av_pix_fmt_desc_get(pf);
    if (!d || (d->flags & AV_PIX_FMT_FLAG_HWACCEL) || !sws_isSupportedInput(pf)) return AV_PIX_FMT_NONE;
    const int ncolor = d->nb_components - ((d->flags & AV_PIX_FMT_FLAG_ALPHA) ? 1 : 0);
    const bool yuv = ncolor >= 3 && !(d->flags & (AV_PIX_FMT_FLAG_RGB | AV_PIX_FMT_FLAG_PAL | AV_PIX_FMT_FLAG_BAYER))
                  && std::strncmp(d->name, "xyz", 3) != 0;
    int depth = 0;
    for (int i = 0; i < d->nb_components; i++) depth = d->comp[i].depth > depth ? d->comp[i].depth : depth;
    // 8bit 以下は 8bit の並びへ（パレット・1bit は swscale の専用の変換で元の値のまま。16bit へ広げると途中の YUV で 2 段ほどずれる）
    if (depth <= 8) return yuv ? AV_PIX_FMT_YUV444P : AV_PIX_FMT_BGRA;
    return yuv ? AV_PIX_FMT_YUV444P16LE : AV_PIX_FMT_GBRP16LE;
}

bool pixfmt_readable(int pixfmt)
{
    PlaneLayout L;
    size_t rb[3];
    return layout_from_pixfmt(pixfmt, 16, 16, L, rb) || sws_target_for(pixfmt) != AV_PIX_FMT_NONE;
}
