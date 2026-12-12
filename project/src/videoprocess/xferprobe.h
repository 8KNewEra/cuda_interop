#ifndef XFERPROBE_H
#define XFERPROBE_H

// ==============================================================
// 処理後の RGB がどれくらい縮むかを測る（3-4a。CUDA_VIEWER_XFER_PROBE=1、CUDA_VIEWER_PROC_SPLIT と一緒に使う。
//   docs/IMG_PROCESS_CORE.md 5.8）
//   TileSplitProc が処理したタイル（内側）を 1 コマに 1 本ずつ（順番に回す）、送る並び 2 通り × 圧縮 2 通りで圧縮して、
//   大きさと時間を数える（送りはしない）。並び: R・G・B そのまま / G・R−G・B−G ＋ 左との差。圧縮: Bitcomp / ANS（64KB チャンク）
//   測るたびに結果を待つ（デコードが遅くなる）。120 本ごとにまとめをログに出す
// ==============================================================

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <map>
#include <vector>

class XferProbe
{
public:
    XferProbe() = default;
    ~XferProbe() { release(); }
    XferProbe(const XferProbe&) = delete;
    XferProbe& operator=(const XferProbe&) = delete;

    // タイル 1 本の大きさと形式（bps = 1: RGBA8、2: RGBA16）
    void setup(int tileW, int tileH, int bps) { w_ = tileW; h_ = tileH; bps_ = bps; }
    // dev の GPU のストリーム s に、src（RGBA の線形バッファ、w × h）を測る仕事を積む（current は dev にしておく）
    bool measure(int dev, cudaStream_t s, const void* src, size_t pitch);
    // measure で積んだ仕事を待って数える（呼ぶ側の都合のよいときに。積んでいなければ何もしない）
    void collect();
    void release();

    static constexpr int kModes = 2, kAlgos = 2;   // 並び（0 そのまま・1 G・R−G・B−G ＋ 差）× 圧縮（0 Bitcomp・1 ANS）

private:
    struct Gpu {
        uint8_t* tight = nullptr;        // 送る並び（3 面）
        void*    bcPlan = nullptr;       // Bitcomp
        uint8_t* bcOut = nullptr;
        size_t*  bcSize = nullptr;       // デバイス
        // ANS（バッチ。64KB チャンク）
        void**   inPtrs = nullptr;  size_t* inBytes = nullptr;
        void**   outPtrs = nullptr; uint8_t* outBuf = nullptr; size_t* outBytes = nullptr;
        int*     statuses = nullptr; void* temp = nullptr; size_t tempBytes = 0;
        cudaEvent_t ev[kModes][kAlgos][2] = {};   // 圧縮の始まり・終わり（時間）
        cudaEvent_t done = nullptr;
        bool ready = false;
    };
    bool init(int dev, Gpu& g);
    void freeGpu(int dev, Gpu& g);

    int w_ = 0, h_ = 0, bps_ = 1;
    size_t total_ = 0;      // 3 面のバイト数
    int    nChunks_ = 0;
    std::map<int, Gpu> gpus_;
    // 測った結果を受けるメインメモリ（ページ固定）: [mode][algo] ごとの圧縮後の大きさ（ANS はチャンクごと）
    size_t* hBytes_ = nullptr;   // kModes × kAlgos × nChunks_
    int     pendingDev_ = -1;    // collect を待っている GPU
    // まとめ
    double sumBytes_[kModes][kAlgos] = {}, sumMs_[kModes][kAlgos] = {};
    int    count_ = 0;
};

#endif // XFERPROBE_H
