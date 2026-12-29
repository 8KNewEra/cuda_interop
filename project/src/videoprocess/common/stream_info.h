#ifndef STREAM_INFO_H
#define STREAM_INFO_H

// ==============================================================
// 動画のストリームを調べる（avformat_find_stream_info の代わり。docs/DECODE_CORE.md 4.6.4）
//   AV1 は入れ物（MP4・MKV）から画素形式が入らず、FFmpeg は知るためだけに映像 1 本につき 1 コマを CPU でデコードする
//   （libaom。16K の 4 タイルで約 0.8 秒。開くときに 3 回通る）。AV1 の設定（av1C）に書いてあるので、先に入れて省かせる。
//   入れるのは 4:2:0 だけ。4:4:4 は RGB かどうかが av1C では分からないので、今までどおり調べさせる
//   （省くと画素の縦横比は入れ物にあるものだけになる。1:1 は 0/1 = 未記入）
// ==============================================================

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
}

inline int readStreamInfo(AVFormatContext* fmt)
{
    for (unsigned i = 0; i < fmt->nb_streams; ++i) {
        AVCodecParameters* p = fmt->streams[i]->codecpar;
        if (p->codec_id != AV_CODEC_ID_AV1 || p->format != AV_PIX_FMT_NONE || p->width <= 0 || p->height <= 0) continue;
        if (!p->extradata || p->extradata_size < 4 || p->extradata[0] != 0x81) continue;   // av1C の目印と版
        const int b = p->extradata[2];   // tier・high_bitdepth・twelve_bit・monochrome・横と縦の間引き・色差の位置（2bit）
        if ((b & 0x1C) != 0x0C) continue;
        p->format = !(b & 0x40) ? AV_PIX_FMT_YUV420P : (b & 0x20) ? AV_PIX_FMT_YUV420P12 : AV_PIX_FMT_YUV420P10;
    }
    return avformat_find_stream_info(fmt, nullptr);
}

#endif // STREAM_INFO_H
