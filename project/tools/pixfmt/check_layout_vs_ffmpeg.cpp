// 読み方の表が FFmpeg 自身の読み方（av_read_image_line2）と全画素で一致するか
#include "src/videoprocess/cpu/pixfmt_layout.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <string>
#include <cstring>
extern "C" {
#include <libavutil/pixdesc.h>
#include <libavutil/imgutils.h>
#include <libavutil/mem.h>
}
int main() {
    const int W = 37, H = 23;   // 奇数で端の間引きも見る
    int accepted = 0, rejected = 0, sws = 0, unreadable = 0, bad = 0;
    std::string acc, swsl, none;
    srand(1);
    for (const AVPixFmtDescriptor* d = av_pix_fmt_desc_next(nullptr); d; d = av_pix_fmt_desc_next(d)) {
        const AVPixelFormat pf = av_pix_fmt_desc_get_id(d);
        PlaneLayout L; size_t rb[3];
        if (!layout_from_pixfmt(pf, W, H, L, rb)) {
            rejected++;
            if (sws_target_for(pf) != AV_PIX_FMT_NONE) { sws++; swsl += std::string(d->name) + " "; }
            else if (!(d->flags & AV_PIX_FMT_FLAG_HWACCEL)) { unreadable++; none += std::string(d->name) + " "; }
            continue;
        }
        accepted++; acc += std::string(d->name) + " ";
        uint8_t* data[4]; int ls[4];
        if (av_image_alloc(data, ls, W, H, pf, 32) < 0) { printf("alloc fail %s\n", d->name); bad++; continue; }
        int total = av_image_get_buffer_size(pf, W, H, 32);
        for (int i = 0; i < total; i++) data[0][i] = rand() & 0xFF;   // 1 つの塊に全プレーンがある
        for (int flip = 0; flip < 2; flip++) {
            PlanePtrs s;
            std::vector<std::vector<uint8_t>> flipped(3);
            for (int p = 0; p < 3; p++) {
                if (p >= L.planes) continue;
                if (!flip) { s.p[p] = data[p]; s.pitch[p] = ls[p]; continue; }
                // 下から上に並んだコマを逆順のまま上げた形を作る
                flipped[p].resize((size_t)ls[p] * L.rows[p]);
                for (int r = 0; r < L.rows[p]; r++)
                    memcpy(&flipped[p][(size_t)r * ls[p]], data[p] + (size_t)(L.rows[p] - 1 - r) * ls[p], ls[p]);
                s.p[p] = flipped[p].data(); s.pitch[p] = ls[p];
            }
            PlaneLayout LL = L; LL.flip_y = flip;
            const int n = L.kind == PLK_GRAY ? 1 : 3;
            for (int ci = 0; ci < n; ci++) {
                const int cw = (L.kind == PLK_YUV && ci > 0) ? d->log2_chroma_w : 0;
                const int ch = (L.kind == PLK_YUV && ci > 0) ? d->log2_chroma_h : 0;
                for (int y = 0; y < H; y++) {
                    for (int x = 0; x < W; x++) {
                        uint32_t ref = 0;
                        av_read_image_line2(&ref, (const uint8_t**)data, ls, d, x >> cw, y >> ch, ci, 1, 0, 4);
                        uint32_t got = L.is_float ? pl_word(s, LL, ci, x, y) : (uint32_t)pl_int(s, LL, ci, x, y);
                        if (got != ref) {
                            if (bad < 20) printf("MISMATCH %s flip=%d c%d (%d,%d) got=%u ref=%u\n", d->name, flip, ci, x, y, got, ref);
                            bad++; goto next;
                        }
                    }
                }
            }
        }
    next:
        av_freep(&data[0]);
    }
    printf("直接読む: %d 形式 / swscale 経由: %d / 読めない: %d / 不一致: %d\n", accepted, sws, unreadable, bad);
    printf("\n[直接] %s\n\n[swscale] %s\n\n[読めない] %s\n", acc.c_str(), swsl.c_str(), none.c_str());
    return bad != 0;
}
