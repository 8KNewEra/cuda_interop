#ifndef TILESPLITPROC_H
#define TILESPLITPROC_H

// ==============================================================
// 各 GPU で自分のタイルを変換・処理して、圧縮して表示用 GPU へ送る（3-3b・3-4b。docs/IMG_PROCESS_CORE.md 5.7・5.9）
//   デコードのスレッド（nvgpudecode）が使う。1 コマごとに:
//     1. 各 GPU が自分のタイル（cuvid の出力の NV12 / P010）を、周りに縁（proc_halo 画素）を足した作業画像の内側へ変換する
//     2. 縁に、隣のタイルの作業画像の内側（変換した画素）を写す。同じ GPU なら直接、別の GPU なら
//        送る側が縁の分を 1 つの領域に詰めてメインメモリ（ページ固定）へ 1 回で送り、受ける側が取り込む（tilesplithalo.cpp）
//     3. 作業画像に処理パスをかけ（その GPU の CUDA_ImageProcess）、内側を「G・R−G・B−G ＋ 左との差」に並べて（xfer_rgb_pack）
//        ANS で圧縮し、表示用 GPU のリングの段へ取り込む（XferCodec::initRgb。表示用 GPU のタイルも同じ形。メインメモリは通さない）
//   縁の幅は ON のパスの半径の合計なので、内側の画素は画像全体を 1 枚で処理したのと同じ値になる
//   （作業画像は画像の外へははみ出さない = 画像の端は今の処理と同じく端の画素を伸ばす）。
//   engine は upload で解凍して全解像度の処理後へ戻す（SplitResult::unpack。xfer_rgb_unpack）。
//   CUDA_VIEWER_PROC_SPLIT=1 で使う（=2 は表示用 GPU でも処理して 1 画素ずつ比べる）
// ==============================================================

#include "src/imageprocess/gpuprocpool.h"
#include "src/imageprocess/procsnapshot.h"
#include "src/videoprocess/xfer_codec.h"
#include "src/videoprocess/xferprobe.h"
#include "cuda_kernels/proc_filters.h"   // procgpu::Image

#include <cuda_runtime.h>
#include <QString>
#include <cstdint>
#include <map>
#include <memory>
#include <vector>

// 1 コマの各 GPU の結果（VideoFrame::split）。engine が upload で、split_done を待ってから変換ストリームで戻す
struct SplitResult
{
    struct Part {
        std::shared_ptr<XferCodec> codec;   // その GPU の受け渡し（面 k = tiles[k] のタイル）
        std::vector<int> tiles;
    };
    std::vector<Part> parts;
    int ring = 0;                 // 取り込み先の段（デコーダのリングの段）
    int cols = 1, tileW = 0, tileH = 0, bps = 1;
    quint64 serial = 0;           // 作った順の番号（engine が一時停止中に新しい結果が来たかを見る）
    // 解凍して out（全解像度の処理後か、比べるための線形バッファ）の各タイルの位置へ戻す。st は engine の変換ストリーム
    //   （解凍の展開先は GPU ごとに 1 面なので、戻すのも同じストリームで順に）
    bool unpack(const procgpu::Image& out, cudaStream_t st) const;
};

class TileSplitProc
{
public:
    struct Layout {
        int cols = 1, count = 1;        // タイルの並び（左上から行ごと）
        int tileW = 0, tileH = 0;
        bool rgba16 = false;            // 10bit 経路（P010 → RGBA16）。false は NV12 → RGBA8
        int displayDev = 0;
        int ringSlots = 1;              // 取り込み先の段数（デコーダのリングの段数）
        std::vector<int> gpu;           // タイルごとのデコードした GPU
    };
    // タイルごとの入力（cuvid の出力）と、その出力を書いているストリーム（このストリームの仕事の後から読む）
    struct TileIn {
        const uint8_t* y = nullptr;  size_t yp = 0;
        const uint8_t* uv = nullptr; size_t uvp = 0;
        cudaStream_t ready = nullptr;
    };
    struct Result {
        std::shared_ptr<const SplitResult> split;
        cudaEvent_t done = nullptr;      // 表示用 GPU への取り込みが揃った
        cudaEvent_t consumed = nullptr;  // engine が戻し終えたら記録する
    };

    TileSplitProc() = default;
    ~TileSplitProc() { release(); }
    TileSplitProc(const TileSplitProc&) = delete;
    TileSplitProc& operator=(const TileSplitProc&) = delete;

    // 作業画像・受け渡し・ストリームを用意する。VRAM が足りなければ false（理由は error()）
    bool init(const Layout& l);
    bool ready() const { return ready_; }
    const QString& error() const { return error_; }

    // 1 コマを処理して送り、表示用 GPU の取り込み先（段 slot）を out に返す。処理パスが全部 OFF なら false（engine は今までどおり）。
    //   積むだけで待たない。呼んだ後の current の GPU は表示用 GPU
    bool run(const std::vector<TileIn>& in, const ProcSnapshot& snap, int slot, Result& out);

    void release();

private:
    struct Rect { int x0 = 0, y0 = 0, x1 = 0, y1 = 0; int w() const { return x1 - x0; } int h() const { return y1 - y0; } };
    struct Buf  { void* ptr = nullptr; size_t pitch = 0; };
    static constexpr int kStage = 3;     // メインメモリの枠（nvgpudecode の kStage と同じ数）
    struct Gpu {
        cudaStream_t stream = nullptr;
        cudaEvent_t  inReady = nullptr, convDone = nullptr, finalDone = nullptr, packDone = nullptr;
        cudaEvent_t  haloSent = nullptr;  // 縁をメインメモリへ送り終えた
        uint8_t*     haloSend = nullptr;  // 送る縁を詰める領域（この GPU）
        uint8_t*     haloRecv = nullptr;  // 受け取った縁（この GPU）
        size_t       haloSendCap = 0, haloRecvCap = 0;
        size_t       haloHostBase = 0;    // メインメモリの領域のうち、この GPU が送る分の先頭
        bool         used = false;       // finalDone を記録したことがある
        Buf          out;                // 処理パスの出力（作業画像と同じ大きさ。タイルごとに順に使う）
        std::vector<int> tiles;
        std::shared_ptr<XferCodec> codec;               // この GPU → 表示用 GPU
        cudaEvent_t  stageFree[kStage] = {};            // 枠を表示用 GPU が取り込み終えた
        bool         stageUsed[kStage] = {};
    };

    // ---- 縁の受け渡し（tilesplithalo.cpp）----
    //   別の GPU の隣のタイルから受け取る縁の 1 片。r は画像全体の座標
    struct HaloSeg {
        int    dst = 0, src = 0;            // 受けるタイル・送るタイル
        Rect   r;
        size_t bytes = 0;                   // 詰めた大きさ（r.w() × bpp × r.h()）
        size_t sendOff = 0, recvOff = 0;    // 送る側の領域・受ける側の領域での位置
        size_t hostOff = 0;                 // メインメモリの領域での位置
    };
    std::vector<HaloSeg> haloPlan(int halo, std::map<int, size_t>* sendBytes, std::map<int, size_t>* recvBytes) const;
    bool haloAlloc();                                            // 縁が最大（kMaxProcHalo）の大きさで確保する
    void haloRelease();
    bool haloSend(int g, Gpu& G, const std::vector<HaloSeg>& segs, int halo);   // 送る側: 詰めてメインメモリへ（G.stream）
    bool haloRecv(int g, Gpu& G, const std::vector<HaloSeg>& segs, int q, int halo);   // 受ける側: タイル q の縁へ

    Rect tileRect(int q) const;
    Rect workRect(int q, int halo) const;   // 縁つきの作業画像（画像の中に切る）
    bool alloc(Buf& b, int dev, int w, int h);
    bool copy2D(const Buf& dst, int dx, int dy, const Buf& src, int sx, int sy, int w, int h, cudaStream_t s) const;

    Layout l_;
    int    bpp_ = 4;
    int    W_ = 0, H_ = 0;
    bool   ready_ = false;
    QString error_;
    std::vector<Buf> work_;              // タイルごとの作業画像（そのタイルの GPU）
    uint8_t*     haloHost_ = nullptr;    // 縁の受け渡しのメインメモリ（ページ固定・全 GPU から使える）
    size_t       haloHostBytes_ = 0;
    std::map<int, Gpu> gpus_;
    std::vector<cudaEvent_t> done_, consumed_;   // 表示用 GPU（段ごと）
    cudaStream_t dispStream_ = nullptr;  // 表示用 GPU: 取り込み（XferCodec::fetch）
    int          stage_ = 0;
    GpuProcPool  procs_;                 // GPU ごとの処理パス（このスレッドだけが使う）
    bool         warnedShort_ = false;
    // 計測: 送った量（240 コマごとにログ）
    quint64 statFrames_ = 0;
    quint64 serial_ = 0;          // SplitResult::serial
    double  statRaw_ = 0, statComp_ = 0, statCmpMs_ = 0, statFetchMs_ = 0;
    int     statFetchN_ = 0;
    // 3-4a: 処理後の RGB の縮み方を測る（CUDA_VIEWER_XFER_PROBE=1。1 コマに 1 本ずつ順に）
    XferProbe    probe_;
    bool         probeOn_ = false;
    int          probeNext_ = 0;
};

#endif // TILESPLITPROC_H
