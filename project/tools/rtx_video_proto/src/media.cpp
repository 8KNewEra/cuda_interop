#include "media.h"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/opt.h>
#include <libavutil/pixdesc.h>
#include <libswscale/swscale.h>
}
#include <cmath>
#include <cstdio>

static std::string avError(int r)
{
    char b[AV_ERROR_MAX_STRING_SIZE] = {};
    av_strerror(r, b, sizeof b);
    return b;
}

// ---- 読む ----

std::string VideoReader::open(const std::string& path)
{
    close();
    int r = avformat_open_input(&m_fmt, path.c_str(), nullptr, nullptr);
    if (r < 0) return "開けない: " + avError(r);
    r = avformat_find_stream_info(m_fmt, nullptr);
    if (r < 0) return "読めない: " + avError(r);
    m_stream = av_find_best_stream(m_fmt, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    if (m_stream < 0) return "映像が無い";
    const AVStream* st = m_fmt->streams[m_stream];
    const AVCodecParameters* par = st->codecpar;

    // AV1 の標準のデコーダは GPU 専用のことがあるので、CPU 用（dav1d）→ NVDEC の順
    std::vector<const AVCodec*> tries;
    if (par->codec_id == AV_CODEC_ID_AV1) {
        for (const char* n : { "libdav1d", "av1_cuvid" })
            if (const AVCodec* c = avcodec_find_decoder_by_name(n)) tries.push_back(c);
    }
    if (const AVCodec* c = avcodec_find_decoder(par->codec_id)) tries.push_back(c);
    r = AVERROR_DECODER_NOT_FOUND;
    for (const AVCodec* c : tries) {
        m_dec = avcodec_alloc_context3(c);
        if (!m_dec) return "メモリ不足";
        avcodec_parameters_to_context(m_dec, par);
        m_dec->pkt_timebase = st->time_base;
        m_dec->thread_count = 0;
        r = avcodec_open2(m_dec, c, nullptr);
        if (r >= 0) break;
        avcodec_free_context(&m_dec);
    }
    if (r < 0) return "デコーダを開けない: " + avError(r);

    m_w = par->width;
    m_h = par->height;
    const AVRational f = av_guess_frame_rate(m_fmt, m_fmt->streams[m_stream], nullptr);
    m_fps = f.num > 0 && f.den > 0 ? av_q2d(f) : 30.0;
    m_seconds = m_fmt->duration > 0 ? double(m_fmt->duration) / AV_TIME_BASE : 0.0;
    m_hdr = par->color_trc == AVCOL_TRC_SMPTE2084 || par->color_trc == AVCOL_TRC_ARIB_STD_B67;
    m_frame = av_frame_alloc();
    m_pkt = av_packet_alloc();
    if (!m_frame || !m_pkt) return "メモリ不足";
    char b[200];
    snprintf(b, sizeof b, "%dx%d %.3f fps %s（%s）", m_w, m_h, m_fps, avcodec_get_name(par->codec_id), m_dec->codec->name);
    m_info = b;
    return {};
}

void VideoReader::close()
{
    av_frame_free(&m_frame);
    av_packet_free(&m_pkt);
    avcodec_free_context(&m_dec);
    avformat_close_input(&m_fmt);
    m_eof = false;
}

bool VideoReader::seek(double sec)
{
    const AVStream* st = m_fmt->streams[m_stream];
    const int64_t start = st->start_time == AV_NOPTS_VALUE ? 0 : st->start_time;
    const int64_t to = start + int64_t(sec / av_q2d(st->time_base));
    if (av_seek_frame(m_fmt, m_stream, to, AVSEEK_FLAG_BACKWARD) < 0) return false;
    avcodec_flush_buffers(m_dec);
    m_eof = false;
    while (next())
        if (m_frame->best_effort_timestamp == AV_NOPTS_VALUE || m_frame->best_effort_timestamp >= to) return true;
    return false;
}

bool VideoReader::next()
{
    for (;;) {
        const int r = avcodec_receive_frame(m_dec, m_frame);
        if (r >= 0) return true;
        if (r != AVERROR(EAGAIN) || m_eof) return false;
        while (!m_eof) {
            if (av_read_frame(m_fmt, m_pkt) < 0) {
                m_eof = true;
                avcodec_send_packet(m_dec, nullptr);
                break;
            }
            const bool mine = m_pkt->stream_index == m_stream;
            const int s = mine ? avcodec_send_packet(m_dec, m_pkt) : 0;
            av_packet_unref(m_pkt);
            if (mine && s < 0 && s != AVERROR_INVALIDDATA) return false;
            if (mine) break;
        }
    }
}

std::string VideoReader::get(Image& out, int w, int h)
{
    const auto fmt = AVPixelFormat(m_frame->format);
    SwsContext* sws = sws_getContext(m_frame->width, m_frame->height, fmt, w, h, AV_PIX_FMT_RGBA,
                                     SWS_AREA | SWS_ACCURATE_RND | SWS_FULL_CHR_H_INT, nullptr, nullptr, nullptr);
    if (!sws) return "色の変換を作れない";
    int cs = SWS_CS_ITU709;
    if (m_frame->colorspace == AVCOL_SPC_BT470BG || m_frame->colorspace == AVCOL_SPC_SMPTE170M) cs = SWS_CS_ITU601;
    else if (m_frame->colorspace == AVCOL_SPC_BT2020_NCL) cs = SWS_CS_BT2020;
    sws_setColorspaceDetails(sws, sws_getCoefficients(cs), m_frame->color_range == AVCOL_RANGE_JPEG,
                             sws_getCoefficients(cs), 1, 0, 1 << 16, 1 << 16);
    out.resize(w, h);
    uint8_t* dst[4] = { out.px.data() };
    const int pitch[4] = { w * 4 };
    const int r = sws_scale(sws, m_frame->data, m_frame->linesize, 0, m_frame->height, dst, pitch);
    sws_freeContext(sws);
    return r == h ? std::string() : "色の変換に失敗";
}

// ---- 書く ----

std::string VideoWriter::open(const std::string& path, int w, int h, double fps, Kind kind, int64_t bitrate)
{
    close();
    m_kind = kind;
    m_n = 0;
    int r = avformat_alloc_output_context2(&m_fmt, nullptr, "mp4", path.c_str());
    if (r < 0) return avError(r);

    const AVRational rate = av_d2q(fps, 100000);
    r = AVERROR_ENCODER_NOT_FOUND;
    for (const char* name : { "hevc_nvenc", "libx265" }) {
        const AVCodec* c = avcodec_find_encoder_by_name(name);
        if (!c) continue;
        m_enc = avcodec_alloc_context3(c);
        if (!m_enc) return "メモリ不足";
        const bool nv = std::string(name) == "hevc_nvenc";
        m_enc->width = w;
        m_enc->height = h;
        m_enc->time_base = av_inv_q(rate);
        m_enc->framerate = rate;
        m_enc->pix_fmt = nv ? AV_PIX_FMT_P010LE : AV_PIX_FMT_YUV420P10LE;
        m_enc->color_range = AVCOL_RANGE_MPEG;
        m_enc->color_primaries = kind == Pq ? AVCOL_PRI_BT2020 : AVCOL_PRI_BT709;
        m_enc->color_trc = kind == Pq ? AVCOL_TRC_SMPTE2084 : AVCOL_TRC_BT709;
        m_enc->colorspace = kind == Pq ? AVCOL_SPC_BT2020_NCL : AVCOL_SPC_BT709;
        m_enc->codec_tag = MKTAG('h', 'v', 'c', '1');
        if (m_fmt->oformat->flags & AVFMT_GLOBALHEADER) m_enc->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
        if (bitrate) {
            m_enc->bit_rate = bitrate;
            m_enc->rc_max_rate = bitrate * 3 / 2;
            m_enc->rc_buffer_size = int(bitrate * 2);
        } else if (nv) {
            av_opt_set(m_enc->priv_data, "rc", "constqp", 0);
            av_opt_set_int(m_enc->priv_data, "qp", 12, 0);
        } else {
            av_opt_set(m_enc->priv_data, "x265-params", "qp=12:log-level=none", 0);
        }
        av_opt_set(m_enc->priv_data, "preset", nv ? "p5" : "ultrafast", 0);
        r = avcodec_open2(m_enc, c, nullptr);
        if (r >= 0) break;
        avcodec_free_context(&m_enc);
    }
    if (r < 0) return "エンコーダを開けない: " + avError(r);

    m_st = avformat_new_stream(m_fmt, nullptr);
    if (!m_st) return "メモリ不足";
    avcodec_parameters_from_context(m_st->codecpar, m_enc);
    m_st->time_base = m_enc->time_base;
    r = avio_open(&m_fmt->pb, path.c_str(), AVIO_FLAG_WRITE);
    if (r < 0) return "書けない: " + avError(r);
    r = avformat_write_header(m_fmt, nullptr);
    if (r < 0) return avError(r);

    m_frame = av_frame_alloc();
    m_pkt = av_packet_alloc();
    if (!m_frame || !m_pkt) return "メモリ不足";
    m_frame->format = m_enc->pix_fmt;
    m_frame->width = w;
    m_frame->height = h;
    m_frame->color_range = m_enc->color_range;
    m_frame->colorspace = m_enc->colorspace;
    m_frame->color_primaries = m_enc->color_primaries;
    m_frame->color_trc = m_enc->color_trc;
    r = av_frame_get_buffer(m_frame, 0);
    if (r < 0) return avError(r);

    m_sws = sws_getContext(w, h, kind == Pq ? AV_PIX_FMT_X2BGR10LE : AV_PIX_FMT_RGBA, w, h, m_enc->pix_fmt,
                           SWS_BICUBIC | SWS_ACCURATE_RND, nullptr, nullptr, nullptr);
    if (!m_sws) return "色の変換を作れない";
    const int* cs = sws_getCoefficients(kind == Pq ? SWS_CS_BT2020 : SWS_CS_ITU709);
    sws_setColorspaceDetails(m_sws, cs, 1, cs, 0, 0, 1 << 16, 1 << 16);
    return {};
}

std::string VideoWriter::drain()
{
    for (;;) {
        int r = avcodec_receive_packet(m_enc, m_pkt);
        if (r == AVERROR(EAGAIN) || r == AVERROR_EOF) return {};
        if (r < 0) return avError(r);
        av_packet_rescale_ts(m_pkt, m_enc->time_base, m_st->time_base);
        m_pkt->stream_index = m_st->index;
        r = av_interleaved_write_frame(m_fmt, m_pkt);
        if (r < 0) return avError(r);
    }
}

std::string VideoWriter::write(const void* px)
{
    int r = av_frame_make_writable(m_frame);
    if (r < 0) return avError(r);
    const uint8_t* src[4] = { static_cast<const uint8_t*>(px) };
    const int pitch[4] = { m_enc->width * 4 };
    sws_scale(m_sws, src, pitch, 0, m_enc->height, m_frame->data, m_frame->linesize);
    m_frame->pts = m_n++;
    r = avcodec_send_frame(m_enc, m_frame);
    return r < 0 ? avError(r) : drain();
}

std::string VideoWriter::close()
{
    std::string err;
    if (m_enc && m_pkt && m_sws) {                  // 最後まで開けていたときだけ締める
        avcodec_send_frame(m_enc, nullptr);
        err = drain();
        const int r = av_write_trailer(m_fmt);
        if (r < 0 && err.empty()) err = avError(r);
    }
    sws_freeContext(m_sws);
    m_sws = nullptr;
    av_frame_free(&m_frame);
    av_packet_free(&m_pkt);
    avcodec_free_context(&m_enc);
    if (m_fmt) {
        avio_closep(&m_fmt->pb);
        avformat_free_context(m_fmt);
        m_fmt = nullptr;
    }
    m_st = nullptr;
    return err;
}

// ---- 画像 ----

std::string writePng(const std::string& path, const Image& img)
{
    const AVCodec* c = avcodec_find_encoder(AV_CODEC_ID_PNG);
    AVCodecContext* e = c ? avcodec_alloc_context3(c) : nullptr;
    if (!e) return "PNG のエンコーダが無い";
    e->width = img.w;
    e->height = img.h;
    e->pix_fmt = AV_PIX_FMT_RGB24;
    e->time_base = { 1, 1 };
    AVFrame* f = av_frame_alloc();
    AVPacket* p = av_packet_alloc();
    int r = avcodec_open2(e, c, nullptr);
    if (r >= 0) {
        f->format = e->pix_fmt;
        f->width = img.w;
        f->height = img.h;
        r = av_frame_get_buffer(f, 0);
    }
    if (r >= 0) {
        for (int y = 0; y < img.h; ++y) {
            const uint8_t* s = &img.px[size_t(y) * img.w * 4];
            uint8_t* d = f->data[0] + ptrdiff_t(y) * f->linesize[0];
            for (int x = 0; x < img.w; ++x, s += 4, d += 3) { d[0] = s[0]; d[1] = s[1]; d[2] = s[2]; }
        }
        r = avcodec_send_frame(e, f);
        if (r >= 0) avcodec_send_frame(e, nullptr);
        if (r >= 0) r = avcodec_receive_packet(e, p);
    }
    if (r >= 0) {
        AVIOContext* io = nullptr;
        r = avio_open(&io, path.c_str(), AVIO_FLAG_WRITE);
        if (r >= 0) {
            avio_write(io, p->data, p->size);
            r = avio_closep(&io);
        }
    }
    av_packet_free(&p);
    av_frame_free(&f);
    avcodec_free_context(&e);
    return r < 0 ? avError(r) : std::string();
}

void resizeLanczos(const Image& in, Image& out)
{
    SwsContext* s = sws_getContext(in.w, in.h, AV_PIX_FMT_RGBA, out.w, out.h, AV_PIX_FMT_RGBA,
                                   SWS_LANCZOS | SWS_ACCURATE_RND, nullptr, nullptr, nullptr);
    if (!s) return;
    const uint8_t* src[4] = { in.px.data() };
    uint8_t* dst[4] = { out.px.data() };
    const int sp[4] = { in.w * 4 }, dp[4] = { out.w * 4 };
    sws_scale(s, src, sp, 0, in.h, dst, dp);
    sws_freeContext(s);
}
