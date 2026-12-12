#ifndef TILESPLITPROC_H
#define TILESPLITPROC_H

// ==============================================================
// 各 GPU で自分のタイルを変換・処理する（3-3b。docs/IMG_PROCESS_CORE.md 5.7）
//   デコードのスレッド（nvgpudecode）が使う。1 コマごとに:
//     1. 各 GPU が自分のタイル（cuvid の出力の NV12 / P010）を、周りに縁（proc_halo 画素）を足した作業画像の内側へ変換する
//     2. 縁に、隣のタイルの作業画像の内側（変換した画素）を写す（別の GPU なら GPU 間のコピー）
//     3. 作業画像に処理パスをかけ（その GPU の CUDA_ImageProcess）、内側だけを表示用 GPU の結果（全解像度）へ写す
//   縁の幅は ON のパスの半径の合計なので、内側の画素は画像全体を 1 枚で処理したのと同じ値になる
//   （作業画像は画像の外へははみ出さない = 画像の端は今の処理と同じく端の画素を伸ばす）。
//   結果は表示用 GPU にリングの段数ぶん持つ（engine がそのコマを読み終えるまで書き直さない）。
//   3-3b では確かめるための経路（CUDA_VIEWER_PROC_SPLIT=1）で、結果は圧縮せずに送る（VRAM は多く要る）。
// ==============================================================

#include "src/imageprocess/gpuprocpool.h"
#include "src/imageprocess/procsnapshot.h"
#include "src/videoprocess/xferprobe.h"

#include <cuda_runtime.h>
#include <QString>
#include <cstdint>
#include <map>
#include <vector>

class TileSplitProc
{
public:
    struct Layout {
        int cols = 1, count = 1;        // タイルの並び（左上から行ごと）
        int tileW = 0, tileH = 0;
        bool rgba16 = false;            // 10bit 経路（P010 → RGBA16）。false は NV12 → RGBA8
        int displayDev = 0;
        int ringSlots = 1;                  // 結果の段数（デコーダのリングの段数）
        std::vector<int> gpu;           // タイルごとのデコードした GPU
    };
    // タイルごとの入力（cuvid の出力）と、その出力を書いているストリーム（このストリームの仕事の後から読む）
    struct TileIn {
        const uint8_t* y = nullptr;  size_t yp = 0;
        const uint8_t* uv = nullptr; size_t uvp = 0;
        cudaStream_t ready = nullptr;
    };
    struct Result {
        void*       ptr = nullptr;
        size_t      pitch = 0;
        cudaEvent_t done = nullptr;      // 表示用 GPU の結果が揃った
        cudaEvent_t consumed = nullptr;  // engine が読み終えたら記録する
    };

    TileSplitProc() = default;
    ~TileSplitProc() { release(); }
    TileSplitProc(const TileSplitProc&) = delete;
    TileSplitProc& operator=(const TileSplitProc&) = delete;

    // 作業画像・結果・ストリームを用意する。VRAM が足りなければ false（理由は error()）
    bool init(const Layout& l);
    bool ready() const { return ready_; }
    const QString& error() const { return error_; }

    // 1 コマを処理して、表示用 GPU の結果（段 slot）を out に返す。処理パスが全部 OFF なら false（engine は今までどおり）。
    //   積むだけで待たない。呼んだ後の current の GPU は表示用 GPU
    bool run(const std::vector<TileIn>& in, const ProcSnapshot& snap, int slot, Result& out);

    void release();

private:
    struct Rect { int x0 = 0, y0 = 0, x1 = 0, y1 = 0; int w() const { return x1 - x0; } int h() const { return y1 - y0; } };
    struct Buf  { void* ptr = nullptr; size_t pitch = 0; };
    struct Gpu {
        cudaStream_t stream = nullptr;
        cudaEvent_t  inReady = nullptr, convDone = nullptr, finalDone = nullptr;
        bool         used = false;       // finalDone を記録したことがある
        Buf          out;                // 処理パスの出力（作業画像と同じ大きさ。タイルごとに順に使う）
        std::vector<int> tiles;
    };

    Rect tileRect(int q) const;
    Rect workRect(int q, int halo) const;   // 縁つきの作業画像（画像の中に切る）
    bool alloc(Buf& b, int dev, int w, int h);
    bool copy2D(const Buf& dst, int dstDev, int dx, int dy, const Buf& src, int srcDev, int sx, int sy,
                int w, int h, cudaStream_t s) const;

    Layout l_;
    int    bpp_ = 4;
    int    W_ = 0, H_ = 0;
    bool   ready_ = false;
    QString error_;
    std::vector<Buf> work_;              // タイルごとの作業画像（そのタイルの GPU）
    std::map<int, Gpu> gpus_;
    std::vector<Buf> result_;            // 表示用 GPU の結果（段ごと）
    std::vector<cudaEvent_t> done_, consumed_;
    cudaStream_t dispStream_ = nullptr;  // 表示用 GPU: 各 GPU の結果の写しの完了をまとめる
    GpuProcPool  procs_;                 // GPU ごとの処理パス（このスレッドだけが使う）
    bool         warnedShort_ = false;
    // 3-4a: 処理後の RGB の縮み方を測る（CUDA_VIEWER_XFER_PROBE=1。1 コマに 1 本ずつ順に）
    XferProbe    probe_;
    bool         probeOn_ = false;
    int          probeNext_ = 0;
};

#endif // TILESPLITPROC_H
