#include "src/videoprocess/cpu/pixfmt_layout.h"
#include <cstdio>
#include <cstring>
#include <cmath>
#include <vector>
extern "C" {
#include <libavformat/avformat.h>
#include <libavcodec/avcodec.h>
#include <libavutil/pixdesc.h>
#include <libswscale/swscale.h>
}
static AVFrame* first(const char* fn) {
    AVFormatContext* fc = nullptr; avformat_open_input(&fc, fn, nullptr, nullptr); avformat_find_stream_info(fc, nullptr);
    int vi = av_find_best_stream(fc, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    const AVCodec* d = avcodec_find_decoder(fc->streams[vi]->codecpar->codec_id); AVCodecContext* cc = avcodec_alloc_context3(d);
    avcodec_parameters_to_context(cc, fc->streams[vi]->codecpar); avcodec_open2(cc, d, nullptr);
    AVPacket* pk = av_packet_alloc(); AVFrame* f = av_frame_alloc();
    while (av_read_frame(fc, pk) >= 0) { if (pk->stream_index == vi && avcodec_send_packet(cc, pk) == 0 && avcodec_receive_frame(cc, f) == 0) return f; av_packet_unref(pk); }
    return nullptr;
}
// アプリと同じ: 並べ替え先 → 同じフラグで swscale → 読み方の表 → 1 画素の変換
static void appPath(AVFrame* f, PlaneLayout& L, std::vector<std::vector<uint8_t>>& keep, PlanePtrs& s, const char*& upName) {
    const int W = f->width, H = f->height; size_t rb[3];
    const int up = sws_target_for(f->format); upName = av_get_pix_fmt_name((AVPixelFormat)up);
    layout_from_pixfmt(up, W, H, L, rb);
    SwsContext* c = sws_getContext(W, H, (AVPixelFormat)f->format, W, H, (AVPixelFormat)up, SWS_POINT | SWS_ACCURATE_RND | SWS_FULL_CHR_H_INT | SWS_FULL_CHR_H_INP, 0, 0, 0);
    AVFrame* g = av_frame_alloc(); g->format = up; g->width = W; g->height = H; av_frame_get_buffer(g, 0);
    sws_scale_frame(c, g, f);
    keep.resize(3);
    for (int p = 0; p < L.planes; p++) { keep[p].resize(rb[p] * L.rows[p]); for (int r = 0; r < L.rows[p]; r++) memcpy(&keep[p][r * rb[p]], g->data[p] + r * g->linesize[p], rb[p]); s.p[p] = keep[p].data(); s.pitch[p] = rb[p]; }
}
int main(int argc, char** argv) {
    av_log_set_level(AV_LOG_ERROR);
    const YuvCoef c = makeYuvCoef(0, false, 8);
    {
        AVFrame* f = first(argc > 1 ? argv[1] : "pf09_raw_pal8.avi"); PlaneLayout L; std::vector<std::vector<uint8_t>> k; PlanePtrs s; const char* up;
        appPath(f, L, k, s, up); double md = 0;
        for (int y = 0; y < f->height; y++) for (int x = 0; x < f->width; x++) {
            const uint32_t argb = ((const uint32_t*)f->data[1])[f->data[0][y * f->linesize[0] + x]];
            const int t[3] = { int((argb >> 16) & 255), int((argb >> 8) & 255), int(argb & 255) };
            const PlRgba8 o = pl_pixel_rgba8(s, L, x, y, c);
            md = fmax(md, fmax(fabs(o.r - t[0]), fmax(fabs(o.g - t[1]), fabs(o.b - t[2]))));
        }
        printf("pal8 → %s → %s: 手で引いた色との差 最大 %.0f（全画素）\n", up, L.wants16() ? "RGBA16" : "RGBA8", md);
    }
    {
        AVFrame* f = first(argc > 2 ? argv[2] : "pf16_raw_bayer_rggb8.nut"); PlaneLayout L; std::vector<std::vector<uint8_t>> k; PlanePtrs s; const char* up;
        appPath(f, L, k, s, up); double mr = 0, mb = 0, mg = 0;
        for (int y = 0; y + 1 < f->height; y += 2) for (int x = 0; x + 1 < f->width; x += 2) {
            const PlRgba8 r = pl_pixel_rgba8(s, L, x, y, c), b = pl_pixel_rgba8(s, L, x + 1, y + 1, c), g = pl_pixel_rgba8(s, L, x + 1, y, c);
            mr = fmax(mr, fabs(r.r - f->data[0][y * f->linesize[0] + x]));
            mb = fmax(mb, fabs(b.b - f->data[0][(y + 1) * f->linesize[0] + x + 1]));
            mg = fmax(mg, fabs(g.g - f->data[0][y * f->linesize[0] + x + 1]));
        }
        printf("bayer_rggb8 → %s → %s: マスの元の値との差 R 最大 %.0f / G 最大 %.0f / B 最大 %.0f\n", up, L.wants16() ? "RGBA16" : "RGBA8", mr, mg, mb);
    }
}
