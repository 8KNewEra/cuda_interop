#include "src/videoprocess/encode/encode_chroma.h"
extern "C" {
#include <libavcodec/avcodec.h>
}

AVPixelFormat encodePixFmt(ChromaFmt c, bool tenBit)
{
    switch (c) {
    case CHROMA_422: return tenBit ? AV_PIX_FMT_P216 : AV_PIX_FMT_NV16;
    case CHROMA_444: return tenBit ? AV_PIX_FMT_YUV444P16 : AV_PIX_FMT_YUV444P;
    default:         return tenBit ? AV_PIX_FMT_P010 : AV_PIX_FMT_NV12;
    }
}

// FFmpeg の hevc_nvenc が受け取れる形式か（4:2:2 は FFmpeg 8.0 以降で、SDK 13 のヘッダでビルドしたものだけ）
static bool ffmpegTakes(AVPixelFormat f)
{
    const AVCodec* codec = avcodec_find_encoder_by_name("hevc_nvenc");
    const void* list = nullptr;
    int n = 0;
    if (!codec || avcodec_get_supported_config(nullptr, codec, AV_CODEC_CONFIG_PIX_FORMAT, 0, &list, &n) < 0 || !list) return false;
    const AVPixelFormat* p = static_cast<const AVPixelFormat*>(list);
    return std::find(p, p + n, f) != p + n;
}

bool encodeChromaOk(const GPUInfo& g, ChromaFmt c, bool tenBit)
{
    if (c == CHROMA_420) return true;
    const bool gpu = c == CHROMA_422 ? g.CC_major >= 12 : g.CC_major > 7 || (g.CC_major == 7 && g.CC_minor >= 5);
    return gpu && ffmpegTakes(encodePixFmt(c, tenBit));
}

ChromaFmt encode_chroma(const EncodeSettings& s, bool tenBit)
{
    if (s.chroma == CHROMA_420 || !s.codec.contains("hevc")) return CHROMA_420;
    for (const GPUInfo& g : g_GPUInfo)
        if (g.deviceID == g_openglDeviceID) return encodeChromaOk(g, s.chroma, tenBit) ? s.chroma : CHROMA_420;
    return CHROMA_420;
}
