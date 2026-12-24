// 以前の 6 つのカーネル（decode_8bit.cu / decode_10bit.cu）の式と、新しい汎用の式が全画素で同じ値か
#include "src/videoprocess/cpu/pixfmt_layout.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
extern "C" {
#include <libavutil/pixdesc.h>
#include <libavutil/imgutils.h>
#include <libavutil/mem.h>
}
// ---- 以前の式（カーネルから写したもの）----
static PlRgba8 old_yuv8(int Y, int U, int V, const YuvCoef& c) {
    float fY = (float)Y - c.yOff, fU = (float)U - c.cOff, fV = (float)V - c.cOff;
    float R = c.ky * fY + c.krv * fV, G = c.ky * fY - c.kgu * fU - c.kgv * fV, B = c.ky * fY + c.kbu * fU;
    PlRgba8 p; p.r = (uint8_t)fminf(fmaxf(R, 0.0f), 255.0f); p.g = (uint8_t)fminf(fmaxf(G, 0.0f), 255.0f);
    p.b = (uint8_t)fminf(fmaxf(B, 0.0f), 255.0f); p.a = 255; return p;
}
static unsigned short old_u16(float v) { v = fminf(fmaxf(v, 0.0f), 1.0f); return (unsigned short)(v * 65535.0f + 0.5f); }
static PlRgba16 old_yuv10(int Y10, int U10, int V10, const YuvCoef& c) {
    float Yf = (Y10 - c.yOff) / c.yDiv, Uf = (U10 - c.cOff) / c.cDiv, Vf = (V10 - c.cOff) / c.cDiv;
    PlRgba16 p; p.r = old_u16(Yf + c.rv * Vf); p.g = old_u16(Yf - c.gu * Uf - c.gv * Vf); p.b = old_u16(Yf + c.bu * Uf); p.a = 65535; return p;
}
int main() {
    const int W = 64, H = 36;
    const AVPixelFormat fmts[] = { AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV422P, AV_PIX_FMT_UYVY422,
                                   AV_PIX_FMT_YUV420P10LE, AV_PIX_FMT_YUV422P10LE, AV_PIX_FMT_GBRP10LE };
    long checked = 0, bad = 0;
    srand(7);
    for (AVPixelFormat pf : fmts) {
        PlaneLayout L; size_t rb[3];
        if (!layout_from_pixfmt(pf, W, H, L, rb)) { printf("layout fail %s\n", av_get_pix_fmt_name(pf)); return 1; }
        uint8_t* data[4]; int ls[4];
        av_image_alloc(data, ls, W, H, pf, 32);
        const int total = av_image_get_buffer_size(pf, W, H, 32);
        const bool ten = pf != AV_PIX_FMT_YUV420P && pf != AV_PIX_FMT_YUV422P && pf != AV_PIX_FMT_UYVY422;
        // 値: 8bit は全範囲、10bit は 0..1023（以前のカーネルは下位 10bit だけ読む）
        for (int i = 0; i < total; i += ten ? 2 : 1) {
            if (ten) { uint16_t v = rand() % 1024; memcpy(data[0] + i, &v, 2); } else data[0][i] = rand() & 0xFF;
        }
        PlanePtrs s; for (int p = 0; p < 3; p++) { s.p[p] = data[p]; s.pitch[p] = ls[p]; }
        for (int m = 0; m < 5; m++) for (int full = 0; full < 2; full++) {
            const YuvCoef c = makeYuvCoef(m, full, ten ? 10 : 8);
            for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
                checked++;
                if (!ten) {
                    int Y, U, V;
                    if (pf == AV_PIX_FMT_UYVY422) {   // 以前の uyvy422_to_rgba_8bit_surf_kernel
                        const uint8_t* row = data[0] + y * ls[0]; int pair = (x >> 1) * 4;
                        U = row[pair]; Y = row[pair + 1 + ((x & 1) << 1)]; V = row[pair + 2];
                    } else {
                        const int cy = pf == AV_PIX_FMT_YUV420P ? (y >> 1) : y;
                        Y = data[0][y * ls[0] + x]; U = data[1][cy * ls[1] + (x >> 1)]; V = data[2][cy * ls[2] + (x >> 1)];
                    }
                    PlRgba8 o = old_yuv8(Y, U, V, c), n = pl_pixel_rgba8(s, L, x, y, c);
                    if (memcmp(&o, &n, sizeof o)) { if (bad++ < 10) printf("8bit %s m%d f%d (%d,%d)\n", av_get_pix_fmt_name(pf), m, full, x, y); }
                } else if (pf == AV_PIX_FMT_GBRP10LE) {   // 以前の gbrp10_to_rgba16_surf_kernel（data[0]=G, [1]=B, [2]=R）
                    auto px = [&](int p) { return (int)(*(uint16_t*)(data[p] + y * ls[p] + 2 * x) & 0x03FF); };
                    PlRgba16 o; o.r = old_u16(px(2) / 1023.0f); o.g = old_u16(px(0) / 1023.0f); o.b = old_u16(px(1) / 1023.0f); o.a = 65535;
                    PlRgba16 n = pl_pixel_rgba16(s, L, x, y, c);
                    if (memcmp(&o, &n, sizeof o)) { if (bad++ < 10) printf("gbrp10 (%d,%d)\n", x, y); }
                } else {   // 以前の yuv420p10 / yuv422p10（LE、下位 10bit）
                    const int cy = pf == AV_PIX_FMT_YUV420P10LE ? (y >> 1) : y;
                    auto at = [&](int p, int xx, int yy) { return (int)(*(uint16_t*)(data[p] + yy * ls[p] + 2 * xx) & 0x03FF); };
                    PlRgba16 o = old_yuv10(at(0, x, y), at(1, x >> 1, cy), at(2, x >> 1, cy), c), n = pl_pixel_rgba16(s, L, x, y, c);
                    if (memcmp(&o, &n, sizeof o)) { if (bad++ < 10) printf("10bit %s m%d f%d (%d,%d)\n", av_get_pix_fmt_name(pf), m, full, x, y); }
                }
            }
        }
        av_freep(&data[0]);
    }
    printf("以前の 6 形式: %ld 画素（5 行列 × 2 レンジ）を比べて、違ったのは %ld\n", checked, bad);
    return bad != 0;
}
