#include "src/videoprocess/common/thumbnail.h"
#include "src/videoprocess/common/stream_info.h"
#include "cuda_kernels/tile_layout.h"

#include <QTransform>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/display.h>
#include <libswscale/swscale.h>
}

namespace {
constexpr int kMaxPackets = 6000;   // これだけ読んでも絵が出なければ、あきらめる（キーフレームがほとんど無いファイル）

struct CloseFormat { void operator()(AVFormatContext* p) const { avformat_close_input(&p); } };
struct FreeCodec   { void operator()(AVCodecContext* p) const { avcodec_free_context(&p); } };
struct FreeFrame   { void operator()(AVFrame* p) const { av_frame_free(&p); } };
struct FreePacket  { void operator()(AVPacket* p) const { av_packet_free(&p); } };
struct FreeSws     { void operator()(SwsContext* p) const { sws_freeContext(p); } };
using Codec = std::unique_ptr<AVCodecContext, FreeCodec>;
using Frame = std::unique_ptr<AVFrame, FreeFrame>;

int interrupted(void* stop) { return static_cast<const std::atomic<bool>*>(stop)->load() ? 1 : 0; }

Codec openDecoder(const AVStream* st)
{
    const AVCodec* dec = avcodec_find_decoder(st->codecpar->codec_id);
    Codec c(dec ? avcodec_alloc_context3(dec) : nullptr);
    if (!c || avcodec_parameters_to_context(c.get(), st->codecpar) < 0) return nullptr;
    c->thread_count = 1;   // 呼んだスレッドの優先度のまま動かす
    return avcodec_open2(c.get(), dec, nullptr) >= 0 ? std::move(c) : nullptr;
}

// キーフレーム 1 つだけを入れて、すぐ出させる
bool decodeKey(AVCodecContext* c, const AVPacket* pkt, AVFrame* out)
{
    const bool got = avcodec_send_packet(c, pkt) >= 0 && avcodec_send_packet(c, nullptr) >= 0 && avcodec_receive_frame(c, out) >= 0;
    if (!got) avcodec_flush_buffers(c);
    return got;
}

// 縮めて、RGB 16bit の絵の (x, y) から w × h に書く
bool shrink(const AVFrame* f, std::vector<uint16_t>& rgb, int stride, int x, int y, int w, int h)
{
    const std::unique_ptr<SwsContext, FreeSws> s(sws_getContext(f->width, f->height, AVPixelFormat(f->format), w, h, AV_PIX_FMT_RGB48LE, SWS_AREA, nullptr, nullptr, nullptr));
    if (!s) return false;
    int cs = f->colorspace;
    if (cs == AVCOL_SPC_UNSPECIFIED || cs == AVCOL_SPC_RGB) cs = f->height >= 720 ? AVCOL_SPC_BT709 : AVCOL_SPC_SMPTE170M;
    // 失敗するのは変換のいらない形式（RGB など）だけなので、見ない
    sws_setColorspaceDetails(s.get(), sws_getCoefficients(cs), f->color_range == AVCOL_RANGE_JPEG, sws_getCoefficients(SWS_CS_DEFAULT), 1, 0, 1 << 16, 1 << 16);
    uint8_t* dst[4] = { reinterpret_cast<uint8_t*>(rgb.data() + (size_t(y) * stride + x) * 3) };
    const int line[4] = { stride * 6 };
    return sws_scale(s.get(), f->data, f->linesize, 0, f->height, dst, line) == h;
}

// PQ / HLG を、一覧で見分けられる程度の SDR にする（白 = 203 nit。それより明るい所はゆるく縮める）
void hdrToSdr(std::vector<uint16_t>& rgb, bool pq, bool wide)
{
    auto toNit = [pq](float v) {
        if (pq) {
            const float p = std::pow(v, 1 / 78.84375f);
            return 10000.0f * std::pow(std::max(p - 0.8359375f, 0.0f) / (18.8515625f - 18.6875f * p), 1 / 0.1593017578125f);
        }
        const float e = v <= 0.5f ? v * v / 3 : (std::exp((v - 0.55991073f) / 0.17883277f) + 0.28466892f) / 12;
        return 1000.0f * std::pow(e, 1.2f);
    };
    std::vector<float> lut(1024);
    for (size_t i = 0; i < lut.size(); ++i) lut[i] = toNit(i / 1023.0f) / 203.0f;
    for (size_t i = 0; i + 2 < rgb.size(); i += 3) {
        const float r = lut[rgb[i] >> 6], g = lut[rgb[i + 1] >> 6], b = lut[rgb[i + 2] >> 6];
        float o[3] = { r, g, b };
        if (wide) {
            o[0] = 1.6605f * r - 0.5876f * g - 0.0728f * b;
            o[1] = -0.1246f * r + 1.1329f * g - 0.0083f * b;
            o[2] = -0.0182f * r - 0.1006f * g + 1.1187f * b;
        }
        const float peak = std::max({ o[0], o[1], o[2], 1e-6f });
        const float k = peak > 0.7f ? (0.7f + 0.3f * (1 - std::exp(-(peak - 0.7f) / 0.6f))) / peak : 1;
        for (int c = 0; c < 3; ++c) rgb[i + size_t(c)] = uint16_t(std::lround(65535 * std::pow(std::clamp(o[c] * k, 0.0f, 1.0f), 1 / 2.2f)));
    }
}
} // namespace

QImage videoThumbnail(const QString& path, QSize box, const std::atomic<bool>& stop)
{
    AVFormatContext* raw = avformat_alloc_context();
    if (!raw) return {};
    raw->interrupt_callback = { interrupted, const_cast<std::atomic<bool>*>(&stop) };
    if (avformat_open_input(&raw, path.toUtf8().constData(), nullptr, nullptr) < 0) return {};   // 失敗なら raw も解放される
    const std::unique_ptr<AVFormatContext, CloseFormat> fmt(raw);
    if (readStreamInfo(fmt.get()) < 0) return {};

    std::vector<AVStream*> tiles;
    for (unsigned i = 0; i < fmt->nb_streams; ++i) {
        AVStream* st = fmt->streams[i];
        if (st->codecpar->codec_type == AVMEDIA_TYPE_VIDEO && !(st->disposition & AV_DISPOSITION_ATTACHED_PIC)) tiles.push_back(st);
        else st->discard = AVDISCARD_ALL;
    }
    if (tiles.empty()) return {};
    int cols = 1, rows = 1;
    const AVCodecParameters* first = tiles[0]->codecpar;
    const bool same = std::all_of(tiles.begin(), tiles.end(), [&](const AVStream* s) { return s->codecpar->width == first->width && s->codecpar->height == first->height; });
    if (!same || !tileGrid(int(tiles.size()), cols, rows)) {   // タイルではない: 最初の映像だけ
        for (size_t i = 1; i < tiles.size(); ++i) tiles[i]->discard = AVDISCARD_ALL;
        tiles.resize(1);
        cols = rows = 1;
    }
    if (first->width <= 0 || first->height <= 0) return {};

    if (fmt->duration > 0) {   // 失敗したら先頭のまま
        const int64_t start = fmt->start_time != AV_NOPTS_VALUE ? fmt->start_time : 0;
        av_seek_frame(fmt.get(), -1, start + fmt->duration / 10, AVSEEK_FLAG_BACKWARD);
    }

    const double wide = double(first->width) * cols, high = double(first->height) * rows;
    const double k = std::min({ box.width() / wide, box.height() / high, 1.0 });
    const int tw = std::max(1, int(std::lround(wide * k / cols))), th = std::max(1, int(std::lround(high * k / rows)));
    const int w = tw * cols, h = th * rows;
    std::vector<uint16_t> rgb(size_t(w) * h * 3);

    const Frame frame(av_frame_alloc());
    const std::unique_ptr<AVPacket, FreePacket> pkt(av_packet_alloc());
    if (!frame || !pkt) return {};
    size_t left = tiles.size();
    bool pq = false, hlg = false, bt2020 = false;
    std::vector<Codec> decoders(tiles.size());
    for (int n = 0; left > 0 && n < kMaxPackets && !stop && av_read_frame(fmt.get(), pkt.get()) >= 0; ++n) {
        const auto it = std::find_if(tiles.begin(), tiles.end(), [&](const AVStream* s) { return s->index == pkt->stream_index; });
        if (it != tiles.end() && (*it)->discard != AVDISCARD_ALL && (pkt->flags & AV_PKT_FLAG_KEY)) {
            const int i = int(it - tiles.begin());
            Codec& c = decoders[size_t(i)];
            if (!c) c = openDecoder(*it);
            if (!c) return {};
            if (decodeKey(c.get(), pkt.get(), frame.get())) {
                pq = frame->color_trc == AVCOL_TRC_SMPTE2084;
                hlg = frame->color_trc == AVCOL_TRC_ARIB_STD_B67;
                bt2020 = frame->color_primaries == AVCOL_PRI_BT2020;
                if (!shrink(frame.get(), rgb, w, i % cols * tw, i / cols * th, tw, th)) return {};
                av_frame_unref(frame.get());
                c.reset();   // 16K のタイルは 1 枚 40 MB 前後あるので、すぐ手放す
                (*it)->discard = AVDISCARD_ALL;
                --left;
            }
        }
        av_packet_unref(pkt.get());
    }
    if (left > 0 || stop) return {};
    if (pq || hlg) hdrToSdr(rgb, pq, bt2020);

    QImage image(w, h, QImage::Format_RGB888);
    for (int y = 0; y < h; ++y) {
        uchar* d = image.scanLine(y);
        const uint16_t* s = rgb.data() + size_t(y) * w * 3;
        for (int x = 0; x < w * 3; ++x) d[x] = uchar((s[x] * 255u + 32767u) / 65535u);
    }
    // 動画に書かれた向き（スマホの縦の動画など）
    if (const AVPacketSideData* sd = av_packet_side_data_get(first->coded_side_data, first->nb_coded_side_data, AV_PKT_DATA_DISPLAYMATRIX); sd && sd->size >= 36) {
        const double r = av_display_rotation_get(reinterpret_cast<const int32_t*>(sd->data));
        const int turn = std::isfinite(r) ? (int(std::lround(-r / 90.0)) % 4 + 4) % 4 : 0;
        if (turn) image = image.transformed(QTransform().rotate(90 * turn)).scaled(box, Qt::KeepAspectRatio, Qt::SmoothTransformation);
    }
    return image;
}
