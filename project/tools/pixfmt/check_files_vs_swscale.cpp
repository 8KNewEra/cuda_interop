// cpudecode の上げ方（setup_planes / publish_frame）を同じ手順でホストに写し、swscale の RGB 変換と比べる
#include "src/videoprocess/cpu/pixfmt_layout.h"
#include <cstdio>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
extern "C" {
#include <libavformat/avformat.h>
#include <libavcodec/avcodec.h>
#include <libavutil/pixdesc.h>
#include <libavutil/imgutils.h>
#include <libswscale/swscale.h>
}
static int matrixOf(const AVCodecParameters* par, int W, int H) {   // decode_thread::set_color_info と同じ
    switch (par->color_space) {
    case AVCOL_SPC_BT709: return YUVMAT_BT709;
    case AVCOL_SPC_BT470BG: case AVCOL_SPC_SMPTE170M: return YUVMAT_BT601;
    case AVCOL_SPC_BT2020_NCL: case AVCOL_SPC_BT2020_CL: return YUVMAT_BT2020;
    default: return (W >= 1280 || H > 576) ? YUVMAT_BT709 : YUVMAT_BT601;
    }
}
int main(int argc, char** argv) {
    av_log_set_level(AV_LOG_ERROR);
    for (int ai = 1; ai < argc; ai++) {
        AVFormatContext* fc = nullptr;
        if (avformat_open_input(&fc, argv[ai], nullptr, nullptr) < 0) { printf("%s: open fail\n", argv[ai]); continue; }
        avformat_find_stream_info(fc, nullptr);
        int vi = av_find_best_stream(fc, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
        AVCodecParameters* par = fc->streams[vi]->codecpar;
        const AVCodec* dec = par->codec_id == AV_CODEC_ID_AV1 ? avcodec_find_decoder_by_name("libdav1d") : nullptr;
        if (!dec) dec = avcodec_find_decoder(par->codec_id);
        AVCodecContext* cc = avcodec_alloc_context3(dec); avcodec_parameters_to_context(cc, par);
        cc->thread_count = 0; cc->thread_type = FF_THREAD_FRAME; avcodec_open2(cc, dec, nullptr);
        AVPacket* pk = av_packet_alloc(); AVFrame* f = av_frame_alloc(); int got = 0;
        while (got < 5 && av_read_frame(fc, pk) >= 0) {
            if (pk->stream_index == vi && avcodec_send_packet(cc, pk) == 0) while (got < 5 && avcodec_receive_frame(cc, f) == 0) got++;
            av_packet_unref(pk);
        }
        if (!got) { printf("%s: no frame\n", argv[ai]); continue; }
        const int W = par->width, H = par->height;
        const AVPixelFormat pf = (AVPixelFormat)f->format;
        // ---- setup_planes と同じ ----
        PlaneLayout L; size_t rb[3]; SwsContext* sws = nullptr; AVFrame* sf = nullptr; int up = pf;
        if (!layout_from_pixfmt(pf, W, H, L, rb)) {
            up = sws_target_for(pf);
            if (up == AV_PIX_FMT_NONE || !layout_from_pixfmt(up, W, H, L, rb)) { printf("%-36s %s 読めない\n", argv[ai], av_get_pix_fmt_name(pf)); continue; }
            sws = sws_getContext(W, H, pf, W, H, (AVPixelFormat)up, SWS_POINT, nullptr, nullptr, nullptr);
            sf = av_frame_alloc(); sf->format = up; sf->width = W; sf->height = H; av_frame_get_buffer(sf, 0);
        }
        // ---- publish_frame と同じ: 並べ替え → 下から上なら逆順のまま上げる ----
        const AVFrame* src = f;
        if (sws) { sws_scale_frame(sws, sf, f); src = sf; }
        L.flip_y = src->linesize[0] < 0;
        std::vector<std::vector<uint8_t>> dev(3); PlanePtrs s;
        for (int p = 0; p < L.planes; p++) {
            const size_t pitch = (rb[p] + 255) & ~size_t(255);   // cudaMallocPitch の代わり
            dev[p].assign(pitch * L.rows[p], 0);
            const uint8_t* sp = src->data[p]; int ls = src->linesize[p];
            if (ls < 0) { sp += (ptrdiff_t)(L.rows[p] - 1) * ls; ls = -ls; }
            for (int r = 0; r < L.rows[p]; r++) memcpy(&dev[p][r * pitch], sp + (size_t)r * ls, rb[p]);   // cudaMemcpy2D の代わり
            s.p[p] = dev[p].data(); s.pitch[p] = pitch;
        }
        // ---- VideoEngine::cpuFrameToSurface と同じ係数 ----
        const bool yuvj = pf == AV_PIX_FMT_YUVJ420P || pf == AV_PIX_FMT_YUVJ422P || pf == AV_PIX_FMT_YUVJ444P;
        const bool full = par->color_range == AVCOL_RANGE_JPEG || yuvj;
        const int m = matrixOf(par, W, H);
        const YuvCoef c = makeYuvCoef(m, full, L.usesYuvMath() ? L.c[0].depth : 8);
        // ---- 基準: 同じコマを swscale で rgb48（YUV は同じ行列・レンジ）----
        uint8_t* ref[4]; int rls[4]; av_image_alloc(ref, rls, W, H, AV_PIX_FMT_RGB48LE, 32);
        SwsContext* b = sws_getContext(W, H, pf, W, H, AV_PIX_FMT_RGB48LE, SWS_POINT | SWS_ACCURATE_RND | SWS_FULL_CHR_H_INT, nullptr, nullptr, nullptr);
        const int swsCs[] = { SWS_CS_ITU709, SWS_CS_ITU601, SWS_CS_BT2020, SWS_CS_SMPTE240M, SWS_CS_FCC };
        const int* t = sws_getCoefficients(swsCs[m]);
        sws_setColorspaceDetails(b, t, full ? 1 : 0, t, 1, 0, 1 << 16, 1 << 16);
        sws_scale(b, f->data, f->linesize, 0, H, ref, rls);
        double maxd = 0, sum = 0; long n = 0;
        for (int y = 0; y < H; y += 3) for (int x = 0; x < W; x += 3) {
            const uint16_t* r = (const uint16_t*)(ref[0] + y * rls[0]) + 3 * x;
            double g[3];
            if (L.wants16()) { PlRgba16 o = pl_pixel_rgba16(s, L, x, y, c); g[0] = o.r; g[1] = o.g; g[2] = o.b; }
            else { PlRgba8 o = pl_pixel_rgba8(s, L, x, y, c); g[0] = o.r * 257.0; g[1] = o.g * 257.0; g[2] = o.b * 257.0; }
            for (int k = 0; k < 3; k++) { double dd = fabs(g[k] - r[k]) / 257.0; maxd = fmax(maxd, dd); sum += dd; n++; }
        }
        const char* nm = strrchr(argv[ai], '/'); nm = nm ? nm + 1 : argv[ai];
        printf("%-34s %-14s %-24s %s %s  ずれ(8bit): 最大 %.2f 平均 %.3f\n", nm, av_get_pix_fmt_name(pf),
               sws ? (std::string("swscale→") + av_get_pix_fmt_name((AVPixelFormat)up)).c_str() : "直接",
               L.wants16() ? "RGBA16" : "RGBA8 ", L.flip_y ? "下から上" : "        ", maxd, sum / n);
    }
}
