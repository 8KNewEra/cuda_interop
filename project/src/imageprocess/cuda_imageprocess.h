#ifndef CUDA_IMAGEPROCESS_H
#define CUDA_IMAGEPROCESS_H
#pragma once
#include <QThread>
#include <cuda_runtime.h>
#include <QDebug>
#include "src/main/__global__.h"
#include "cuda_kernels/tiles_10bit.h"      // P010Tiles / NV12Tiles（10bit 経路の引数）
#include "cuda_kernels/split_image.h"      // SplitSurf / SplitTex（全解像度の画像。1 辺 16384 を超えると面に分かれる）
#include "cuda_kernels/histogram_10bit.h"  // HistData10（10bit 経路のヒストグラム、1024 段）
#include "cuda_kernels/proc_filters.h"     // 処理パスのカーネルの引数（procgpu::Image など）
#include "cuda_kernels/display_view.h"     // 表示用の縮小と表示ツールの引数（dispgpu::ViewArgs）
#include "src/imageprocess/procparams.h"   // 処理パスの値
#include <QElapsedTimer>
#include <QString>

// CUDA カーネルの起動口（実装は cuda_imageprocess.cpp、カーネルは cuda_kernels/*.cu）
//   処理パス（proc_*）だけは状態を持つ（パスの間のバッファ・トーンカーブの表。cuda_imageprocess_filters.cpp）
class CUDA_ImageProcess {
public:
    CUDA_ImageProcess();
    ~CUDA_ImageProcess();

    // ---- CPU デコードの YUV / RGB プレーン → RGBA の surface（RGBA8）----
    bool yuv420p_to_RGBA_8bit_surf(SplitSurf out,
                                   uint8_t* d_y, size_t pitch_y,
                                   uint8_t* d_u, size_t pitch_u,
                                   uint8_t* d_v, size_t pitch_v,
                                   int width, int height, cudaStream_t stream);
    bool yuv420p_to_RGBA_10bit_surf(SplitSurf out,
                                    uint8_t* d_y, size_t pitch_y,
                                    uint8_t* d_u, size_t pitch_u,
                                    uint8_t* d_v, size_t pitch_v,
                                    int width, int height, int is_be, cudaStream_t stream);
    bool yuv422p_to_RGBA_8bit_surf(SplitSurf out,
                                   uint8_t* d_y, size_t pitch_y,
                                   uint8_t* d_u, size_t pitch_u,
                                   uint8_t* d_v, size_t pitch_v,
                                   int width, int height, cudaStream_t stream);
    bool yuv422p_to_RGBA_10bit_surf(SplitSurf out,
                                    uint8_t* d_y, size_t pitch_y,
                                    uint8_t* d_u, size_t pitch_u,
                                    uint8_t* d_v, size_t pitch_v,
                                    int width, int height, int is_be, cudaStream_t stream);
    bool uyvy422_to_RGBA_8bit_surf(SplitSurf out,
                                   uint8_t* d_yuv, size_t pitch_yuv,
                                   int width, int height, cudaStream_t stream);
    bool rgb_to_RGBA_10bit_surf(SplitSurf out,
                                uint8_t* d_r, size_t pitch_r,
                                uint8_t* d_g, size_t pitch_g,
                                uint8_t* d_b, size_t pitch_b,
                                int width, int height, cudaStream_t stream);


    // ---- ヒストグラム ----
    bool calc_histgram(HistData* Histdata,SplitTex texObj,int width,int height, cudaStream_t stream = 0);


    // ==========================================================
    // 10bit 経路（RGBA16 テクスチャ。10bit 以上の素材のとき VideoEngine が使う）
    // ==========================================================
    // NVDEC のタイル → RGBA の surface（QML 版。タイルの本数によらない。P010Tiles に NV12 / P010 のタイルを入れて渡す）
    //   decode_rows_*: 本線（行ごと。圧縮転送の詰めたタイルも扱う。条件: 先頭と pitch が 16 の倍数）
    //   *_tiles_*    : 画素ごとの予備。先頭・pitch が 16 の倍数でないとき（詰めたタイルは扱えない）
    bool decode_rows_nv12_to_rgba8(SplitSurf out, const P010Tiles& tiles,
                                   int outW, int outH, cudaStream_t stream);
    bool decode_rows_p010_to_rgba16(SplitSurf out, const P010Tiles& tiles,
                                    int outW, int outH, cudaStream_t stream);
    // 同じ変換で、タイル 1 本（tiles.count = 1・cols = 1）を線形バッファの (offX, offY) から書く（3-3。各 GPU の作業画像へ。
    //   rgba16 = P010 → RGBA16、false = NV12 → RGBA8。条件は decode_rows_* と同じ）
    bool decode_rows_to_linear(void* out, size_t pitch, int offX, int offY, const P010Tiles& tiles,
                               bool rgba16, cudaStream_t stream);
    bool nv12_tiles_to_rgba8_surf(SplitSurf out, const P010Tiles& tiles,
                                  int outW, int outH, cudaStream_t stream);
    bool p010_tiles_to_rgba16_surf(SplitSurf out, const P010Tiles& tiles,
                                   int outW, int outH, cudaStream_t stream);
    // CPU デコードの 10bit プレーン → RGBA の surface（RGBA16）
    bool yuv420p10_to_rgba16_surf(SplitSurf out,
                                  uint8_t* d_y, size_t pitch_y,
                                  uint8_t* d_u, size_t pitch_u,
                                  uint8_t* d_v, size_t pitch_v,
                                  int width, int height, int is_be, cudaStream_t stream);
    bool yuv422p10_to_rgba16_surf(SplitSurf out,
                                  uint8_t* d_y, size_t pitch_y,
                                  uint8_t* d_u, size_t pitch_u,
                                  uint8_t* d_v, size_t pitch_v,
                                  int width, int height, int is_be, cudaStream_t stream);
    bool gbrp10_to_rgba16_surf(SplitSurf out,
                               uint8_t* d_r, size_t pitch_r,
                               uint8_t* d_g, size_t pitch_g,
                               uint8_t* d_b, size_t pitch_b,
                               int width, int height, cudaStream_t stream);
    // RGBA16 の画像 → RGBA8（画像保存用）
    //   dither: 8bit に落とすときに ±0.5 段階のノイズを足して縞を目立たなくする
    bool rgba16_to_rgba8_tex(SplitTex in, uint8_t* out, size_t pitch,
                             int width, int height, bool dither, cudaStream_t stream);
    // RGBA の画像 → エンコード入力（行ごと。encode_rows.cuh。タイル分割共通。デコード側の decode_rows_* と対）
    //   RGBA8 → NV12、RGBA16 → NV12 / P010（ポインタ・ピッチはバイト単位）。入力は上の行が 0 行目
    //   dither: RGBA16 → NV12 で 8bit に落とすときのディザ。圧縮転送のタイル（tiles.packed[q]）は詰めた並びへ直接書く
    bool encode_rows_rgba8_to_nv12(SplitTex in, const NV12Tiles& tiles,
                                   int srcW, int srcH, cudaStream_t stream);
    bool encode_rows_rgba16_to_nv12(SplitTex in, const NV12Tiles& tiles,
                                    int srcW, int srcH, bool dither, cudaStream_t stream);
    bool encode_rows_rgba16_to_p010(SplitTex in, const NV12Tiles& tiles,
                                    int srcW, int srcH, cudaStream_t stream);
    // RGBA16 の画像 からヒストグラム（1024 段 = 10bit の値ごと）。統計の値は 0..1023
    bool calc_histgram_rgba16(HistData10* Histdata, SplitTex texObj, int width, int height, cudaStream_t stream = 0);


    // ==========================================================
    // 処理パス（画像補正・色補正・トーンカーブ → ガウシアン → ソーベル → 平均化。8bit / 10bit 経路共通）
    //   値は ProcParams。docs/IMG_PROCESS_CORE.md 5.5
    //   入力・出力は procgpu::Image（CUDA の array の surface か線形バッファ）。パスの間は自前の線形バッファを交互に使い、
    //   最後のパスが出力へ書く。補正の後に畳み込み・ソーベルが続くときは、補正をそのパスにまとめる
    //   カーネルは proc_filters.cu、パスの並び・バッファは cuda_imageprocess_filters.cpp
    // ==========================================================
    // src → dst へ処理パスを全部かける（ON のものが無ければ素通し）。積むだけで待たない
    bool proc_run(const procgpu::Image& src, const procgpu::Image& dst, int w, int h, bool rgba16,
                  const ProcParams& p, cudaStream_t stream);
    // パスの間のバッファとトーンカーブの表を放す（呼ぶ側はストリームの仕事を終えてから）
    void proc_release();
    // ON のパスが 1 つも無い（素通し。呼ぶ側は処理後の画像を作らず処理前をそのまま使う）
    static bool proc_is_identity(const ProcParams& p);
    // 1 画素の結果が読む周りの画素の幅（ON の畳み込み・ソーベルの半径の合計。0〜9）。3-3 でタイルを周りの縁つきで処理するとき、
    //   縁がこの幅あれば内側は画像全体を 1 枚で処理したのと同じ値になる
    static int proc_halo(const ProcParams& p);
    // a と b を比べる（3-3b の確かめる経路）。out（デバイス、4 個、0 にしておく）: 違う画素の数・R/G/B の差の最大・その 1 つの x, y
    bool proc_compare(const procgpu::Image& a, const procgpu::Image& b, int w, int h, bool rgba16,
                      unsigned int* out, cudaStream_t stream);
    static constexpr int kMaxProcHalo = 9;   // ガウシアン 4 ＋ ソーベル 1 ＋ 平均化 4
    // パスの間のバッファが今使っている表示用 GPU のメモリ（バイト。メモリの内訳のログ用）
    qint64 proc_buf_bytes() const;
    // 直前の proc_run が VRAM の空きが足りずにバッファを確保しなかったとき、その説明（空 = 足りた・別の理由）
    const QString& proc_vram_shortage() const { return procShortage_; }
    // そのとき、今の空きで持てるパスの間のバッファの数（0〜2）。畳み込み・ソーベルのパスはこの数 ＋ 1 までかけられる
    //   （補正は次のパスにまとめるのでバッファを使わない）
    int proc_vram_fit_bufs() const { return procFitBufs_; }

    // ==========================================================
    // 表示（display_view.cu）: 全解像度の処理後・処理前 → 表示の大きさの絵（RGBA16）＋ 表示ツール
    //   引数は dispgpu::ViewArgs（cuda_kernels/display_view.h）。rgba16 は入力の形式（10bit 経路）
    // ==========================================================
    bool display_view(const dispgpu::ViewArgs& a, bool rgba16, cudaStream_t stream);

private:
    // ---- 処理パスのカーネルの起動（cuda_imageprocess.cpp）----
    //   pre: 前の補正（color）のパスをまとめてかける（null なら無し）
    bool proc_color(const procgpu::Image& src, const procgpu::Image& dst, int w, int h, bool rgba16,
                    const procgpu::ColorArgs& a, cudaStream_t stream);
    bool proc_convolve(const procgpu::Image& src, const procgpu::Image& dst, int w, int h, bool rgba16,
                       const procgpu::ConvArgs& a, const procgpu::ColorArgs* pre, cudaStream_t stream);
    bool proc_sobel(const procgpu::Image& src, const procgpu::Image& dst, int w, int h, bool rgba16,
                    const procgpu::SobelArgs& a, const procgpu::ColorArgs* pre, cudaStream_t stream);
    // src をそのまま dst へ写す（ON のパスが無いとき。ふつうは呼ぶ側が処理後を作らず処理前を使う）
    bool proc_copy(const procgpu::Image& src, const procgpu::Image& dst, int w, int h, bool rgba16, cudaStream_t stream);
    bool proc_burn(const procgpu::Image& img, int w, int h, bool rgba16, int iters, cudaStream_t stream);   // 診断

    // ---- 処理パスの並びとバッファ（cuda_imageprocess_filters.cpp）----
    struct ProcBuf { void* ptr = nullptr; size_t pitch = 0; };
    bool proc_into(const procgpu::Image& src, const procgpu::Image& dst, int w, int h, bool rgba16,
                   const ProcParams& p, cudaStream_t stream);
    bool proc_ensure_buf(int i, int w, int h, bool rgba16);
    bool proc_buf_outgrown(int w, int h, bool rgba16) const;
    bool proc_upload_curve(const ProcParams& p, cudaStream_t stream);
    procgpu::Image proc_buf_image(int i) const;

    static constexpr int kProcBufs = 2;   // パスの間（0・1 を交互に）
    ProcBuf procBuf_[kProcBufs];
    int     procBufW_ = 0, procBufH_ = 0;
    bool    procBuf16_ = false;
    float*  procCurve_ = nullptr;         // トーンカーブの表（デバイス。256 段 × RGB）
    QString procShortage_;                // 空きが足りずに確保しなかった説明（proc_vram_shortage）
    int     procFitBufs_ = kProcBufs;     // 今の空きで持てるバッファの数（proc_vram_fit_bufs）
    bool proc_check_vram(int bufs, int missing, int w, int h, bool rgba16);
    quint64 procCurveSerial_ = ~0ull;
};

#endif // CUDA_IMAGEPROCESS_H
