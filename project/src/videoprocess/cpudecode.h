#ifndef CPUDECODE_H
#define CPUDECODE_H
#include "src/videoprocess/decode_thread.h"
#include "src/videoprocess/yuv_plane_ring.h"

class cpudecode : public decode_thread
{
    Q_OBJECT
public:
    using decode_thread::decode_thread;

protected:
    bool initialized_ffmpeg() override;
    const char*selectDecoder(const char* codec_name);
    // リングの今の枠のコマを GPU の面へ上げて送る（RGBA への変換は GUI スレッド）。再生・シークは decode_thread
    void publish_frame() override;

    // ★ CPU デコード結果の GPU 面。変換は GUI スレッドで走るので、上書き防止のため多面化する（NVDEC 経路は不要）
    YuvPlaneRing planeRing;
};

#endif // CPUDECODE_H
