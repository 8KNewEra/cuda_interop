#ifndef CUDA_IMAGEPROCESS_H
#define CUDA_IMAGEPROCESS_H
#pragma once
#include <QThread>
#include <cuda_runtime.h>
#include <QDebug>
#include "src/main/__global__.h"
#include "cuda_kernels/hdr_color.h"        // HdrSource
#include "cuda_kernels/hdr_grade.h"        // HdrGradeArgs
#include "cuda_kernels/hdr_peak.h"         // HdrPeakSource / HdrPeakState
#include "cuda_kernels/write_area.h"       // WriteArea
#include "cuda_kernels/tiles_10bit.h"      // P010Tiles / NV12Tiles（10bit 経路の引数）
#include "cuda_kernels/split_image.h"      // SplitSurf / SplitTex（全解像度の画像。1 辺 16384 を超えると面に分かれる）
#include "cuda_kernels/dovi_color.h"       // DoviParams
#include "cuda_kernels/yuv_matrix.h"       // YuvCoef（デコードの変換の色の行列とレンジ）
#include "cuda_kernels/plane_layout.h"     // PlaneLayout / PlanePtrs（CPU デコードのプレーンの読み方）
#include "cuda_kernels/histogram_10bit.h"  // HistData10（10bit 経路のヒストグラム、1024 段）
#include "cuda_kernels/proc_filters.h"     // 処理パスのカーネルの引数（procgpu::Image など）
#include "cuda_kernels/display_view.h"     // 表示用の縮小と表示ツールの引数（dispgpu::ViewArgs）
#include "src/imageprocess/procparams.h"   // 処理パスの値
#include "src/imageprocess/cube_lut.h"     // CubeLut
#include "cuda_kernels/log_color.h"        // LogArgs
#include "cuda_kernels/waveform.h"         // WaveArgs
#include <QElapsedTimer>
#include <QString>

// CUDA カーネルの起動口（実装は cuda_imageprocess.cpp、カーネルは cuda_kernels/*.cu）
//   処理パス（proc_*）だけは状態を持つ（パスの間のバッファ・トーンカーブの表。cuda_imageprocess_filters.cpp）
class CUDA_ImageProcess {
public:
    CUDA_ImageProcess();
    ~CUDA_ImageProcess();

    // ---- CPU デコードのプレーン → RGBA の surface（decode_cpu.cu。画素形式は L の表で読む。docs/DECODE_CORE.md 4.1）----
    //   out16: RGBA16 へ書く（L.wants16() の素材）/ RGBA8 へ書く
    //   c: 色の行列とレンジ（makeYuvCoef。値のビット数 = L.c[0].depth で作ったもの。RGB の素材では使わない）
    bool cpu_frame_to_surf(SplitSurf out, const PlanePtrs& src, const PlaneLayout& L,
                        int width, int height, const YuvCoef& c, bool out16, cudaStream_t stream);

    // ---- HDR 素材（PQ / HLG。hdr_color.h、docs/PLAN_HDR.md）----
    //   デコード結果 → RGBA16F の surface（BT.2020 のリニア、1.0 = 203 nit）。引数は RGBA16 のものと同じ
    bool cpu_frame_to_surf_hdr(SplitSurf out, const PlanePtrs& src, const PlaneLayout& L,
                               int width, int height, const YuvCoef& c, HdrSource hs, cudaStream_t stream);
    //   map: 場面ごとの明るさの、測る点の値も書く（hdr_peak_map。px が null なら書かない）
    //   perPixel: 画素ごとの予備（先頭・pitch が 16 の倍数でないとき。詰めたタイルは扱えない）
    //   nv12: 8bit の素材（c も 8bit で作る）。false なら P010
    bool decode_tiles_to_rgba16f(SplitSurf out, const P010Tiles& tiles, bool nv12, int outW, int outH, const YuvCoef& c,
                                HdrSource hs, bool perPixel, const HdrPeakMap& map, cudaStream_t stream);
    //   Dolby Vision プロファイル 5（dovi_color.h）。行ごとのカーネルだけ
    bool decode_p010_dovi_to_rgba16f(SplitSurf out, const P010Tiles& tiles, int outW, int outH, const DoviParams& params, const HdrPeakMap& map, cudaStream_t stream);
    //   Log 素材（log_color.h）。a.out が LOG_OUT_LUT_SDR なら RGBA16、ほかは RGBA16F を書く。行ごとのカーネルだけ
    bool decode_tiles_log(SplitSurf out, const P010Tiles& tiles, bool nv12, int outW, int outH, const YuvCoef& c, const LogArgs& a, const HdrPeakMap& map, cudaStream_t stream);
    bool cpu_frame_log(SplitSurf out, const PlanePtrs& src, const PlaneLayout& L, int width, int height, const YuvCoef& c, const LogArgs& a, cudaStream_t stream);
    //   LUT をデバイスに置いて a に入れる（前と同じ LUT なら送り直さない）。置けなければ false
    bool log_lut_table(const CubeLut& lut, LogArgs& a, cudaStream_t stream);
    //   変換しながら補正をかけて out（処理後）へ。補正前が要る所は in へも（area）。行ごとのカーネルだけ
    bool decode_tiles_to_rgba16f_graded(SplitSurf in, SplitSurf out, const WriteArea& area, const P010Tiles& tiles, bool nv12, int outW, int outH, const YuvCoef& c,
                                       HdrSource hs, const HdrGradeArgs& grade, const HdrPeakMap& map, cudaStream_t stream);
    //   RGBA16F の画像 → SDR の RGBA16（保存・SDR での書き出し用）。peak: 処理後の最大の明るさ ÷ 203（scenePeak があればそこから）。grade があれば補正をかけてから（in は補正前）
    bool hdr_to_sdr16(SplitTex in, SplitSurf out, int width, int height, float peak, const float* scenePeak, const HdrGradeArgs* grade, HdrLook look, cudaStream_t stream);

    // 場面ごとの明るさ（hdr_peak.cu）: s のコマを測って、圧縮の基準を進める。積むだけで待たない。grade は s.gradeOn のときの補正
    //   測る点の値を入れる小さい画像。変換のカーネルに渡し、同じものを s.map に入れる。確保できなければ px は null
    HdrPeakMap hdr_peak_map(int w, int h);
    bool hdr_peak_measure(const HdrPeakSource& s, const HdrPeakStep& step, const HdrGradeArgs& grade, cudaStream_t stream);
    //   デバイスの値（[0] 処理後、[1] 処理前。÷ 203 nit）。同じストリームのカーネルへ渡す
    const float* hdr_peaks() const { return peakState_ ? peakState_->peak : nullptr; }
    //   画面に出す用の写し（処理後。少し前のコマのことがある。0 = まだ）
    float hdr_peak_shown() const { return peakHost_ ? *const_cast<const volatile float*>(peakHost_) : 0.0f; }

    // ---- ヒストグラム ----
    bool calc_histgram(HistData* Histdata,SplitTex texObj,int width,int height, cudaStream_t stream = 0);


    // ==========================================================
    // 10bit 経路（RGBA16 テクスチャ。10bit 以上の素材のとき VideoEngine が使う）
    // ==========================================================
    //   色差の形式は tiles.chroma で選ぶ。4:2:2 / 4:4:4 は行ごとの decode_rows_nv12_to_rgba8・decode_rows_p010_to_rgba16・
    //   decode_tiles_to_rgba16f（perPixel なし）・decode_tiles_log だけ（補正をまとめるもの・画素ごとの予備は 4:2:0 だけ）
    // NVDEC のタイル → RGBA の surface（QML 版。タイルの本数によらない。P010Tiles に NV12 / P010 のタイルを入れて渡す）
    //   decode_rows_*: 本線（行ごと。圧縮転送の詰めたタイルも扱う。条件: 先頭と pitch が 16 の倍数）
    //   *_tiles_*    : 画素ごとの予備。先頭・pitch が 16 の倍数でないとき（詰めたタイルは扱えない）
    //   c: 色の行列とレンジ（makeYuvCoef。nv12 は 8bit、p010 は 10bit で作ったもの）
    bool decode_rows_nv12_to_rgba8(SplitSurf out, const P010Tiles& tiles,
                                   int outW, int outH, const YuvCoef& c, cudaStream_t stream);
    bool decode_rows_p010_to_rgba16(SplitSurf out, const P010Tiles& tiles,
                                    int outW, int outH, const YuvCoef& c, cudaStream_t stream);
    //   変換しながら補正（SDR 素材）をかけて out（処理後）へ。補正前が要る所は in へも（area）。rgba16: P010 → RGBA16、でなければ NV12 → RGBA8
    bool decode_rows_color(SplitSurf in, SplitSurf out, const WriteArea& area, const P010Tiles& tiles, int outW, int outH, const YuvCoef& c,
                           bool rgba16, const procgpu::ColorArgs& color, cudaStream_t stream);
    bool nv12_tiles_to_rgba8_surf(SplitSurf out, const P010Tiles& tiles,
                                  int outW, int outH, const YuvCoef& c, cudaStream_t stream);
    bool p010_tiles_to_rgba16_surf(SplitSurf out, const P010Tiles& tiles,
                                   int outW, int outH, const YuvCoef& c, cudaStream_t stream);
    // A を不透明にする（decode_cpu.cu の alpha_opaque_kernel。今の GPU のメモリ）
    bool alpha_opaque(uint8_t* img, size_t pitch, int width, int height, bool is16, cudaStream_t stream);
    // 向き（orientation.h）を直した写しを作る（width × height は元画像。今の GPU のメモリ同士。decode_cpu.cu の turn_copy_kernel）
    bool turn_copy(const uint8_t* src, size_t srcPitch, uint8_t* dst, size_t dstPitch, int width, int height, int turn, int bpp, cudaStream_t stream);
    // src の A を dst の A へ（同じ大きさ・形式の全解像度の画像。decode_cpu.cu の alpha_copy_kernel）
    bool alpha_copy(const SplitSurf& src, const SplitSurf& dst, int width, int height, bool is16, cudaStream_t stream);
    // RGBA16 の画像 → RGBA8（画像保存用）
    //   dither: 8bit に落とすときに ±0.5 段階のノイズを足して縞を目立たなくする。keepAlpha: A も写す（false = 不透明）
    bool rgba16_to_rgba8_tex(SplitTex in, uint8_t* out, size_t pitch,
                             int width, int height, bool dither, bool keepAlpha, cudaStream_t stream);
    // RGBA の画像 → エンコード入力（行ごと。encode_rows.cuh。タイル分割共通。デコード側の decode_rows_* と対）
    //   RGBA8 → NV12、RGBA16 → NV12 / P010（ポインタ・ピッチはバイト単位）。入力は上の行が 0 行目
    //   色差の形式は tiles.chroma で選ぶ（名前は 4:2:0 のもの。4:2:2 は NV16 / P216、4:4:4 は U と V が別の面）
    //   dither: RGBA16 → NV12 で 8bit に落とすときのディザ。圧縮転送のタイル（tiles.packed[q]）は詰めた並びへ直接書く
    bool encode_rows_rgba8_to_nv12(SplitTex in, const NV12Tiles& tiles,
                                   int srcW, int srcH, cudaStream_t stream);
    bool encode_rows_rgba16_to_nv12(SplitTex in, const NV12Tiles& tiles,
                                    int srcW, int srcH, bool dither, cudaStream_t stream);
    bool encode_rows_rgba16_to_p010(SplitTex in, const NV12Tiles& tiles,
                                    int srcW, int srcH, cudaStream_t stream);
    //   HDR 素材の入力（RGBA16F）→ PQ / HLG の P010。trc: HdrTrc
    bool encode_rows_rgba16f_to_p010(SplitTex in, const NV12Tiles& tiles,
                                     int srcW, int srcH, int trc, cudaStream_t stream);
    //   Log 素材（RGBA16F）→ 元の Log・原色の P010（素材と同じ行列の limited）
    bool encode_rows_rgba16f_to_log_p010(SplitTex in, const NV12Tiles& tiles, int srcW, int srcH, const LogEncodeArgs& e, cudaStream_t stream);
    // RGBA16 の画像 からヒストグラム（1024 段 = 10bit の値ごと）。統計の値は 0..1023
    bool calc_histgram_rgba16(HistData10* Histdata, SplitTex texObj, int width, int height, cudaStream_t stream = 0);
    //   HDR 素材（RGBA16F）。SDR に圧縮した値で数える。grade があれば、補正をかけてから（texObj は補正前）
    bool calc_histgram_rgba16f(HistData10* Histdata, SplitTex texObj, int width, int height, float peak, const float* scenePeak, const HdrGradeArgs* grade, HdrLook look, cudaStream_t stream);
    // 波形モニター: 全解像度の処理後 → 線の画像（a.out。waveform.h）。grade は HDR 素材だけ（calc_histgram_rgba16f と同じ）
    bool waveform(const WaveArgs& a, bool rgba16, bool hdr, const HdrGradeArgs* grade, cudaStream_t stream);


    // ==========================================================
    // 処理パス（画像補正・色補正・トーンカーブ → ガウシアン → ソーベル → 平均化。8bit / 10bit 経路共通）
    //   値は ProcParams。docs/IMG_PROCESS_CORE.md 5
    //   入力・出力は procgpu::Image（CUDA の array の surface か線形バッファ）。パスの間は自前の線形バッファを交互に使い、
    //   最後のパスが出力へ書く。補正の後に畳み込み・ソーベルが続くときは、補正をそのパスにまとめる
    //   カーネルは proc_filters.cu、パスの並び・バッファは cuda_imageprocess_filters.cpp
    // ==========================================================
    // src → dst へ処理パスを全部かける（ON のものが無ければ素通し）。積むだけで待たない
    //   hdr: HDR 素材（どちらも RGBA16F のリニア）。流れは同じで、計算を補正の目盛りの上でする。フィルタが 1 つも ON でなければ proc_color_hdr を使う
    bool proc_run(const procgpu::Image& src, const procgpu::Image& dst, int w, int h, bool rgba16, bool hdr,
                  const ProcParams& p, cudaStream_t stream);
    // SDR 素材の補正だけを、変換や書き出しのカーネルが読みながらかけるときの引数（トーンカーブの表を送り、デバイスの表を指す）
    bool proc_color_args(const ProcParams& p, procgpu::ColorArgs& out, cudaStream_t stream);
    // HDR 素材の補正（RGBA16F → RGBA16F。proc_hdr.cu。変換と一緒にかけられないコマ用）。値は p.hdrGrade()。トーンカーブの表はここで送る
    bool proc_color_hdr(SplitTex in, SplitSurf out, int w, int h, const ProcParams& p, cudaStream_t stream);
    //   表示・ヒストグラム・書き出し・SDR への圧縮のカーネルが読みながらかけるときの引数（トーンカーブの表を送り、デバイスの表を指す）
    bool hdr_grade_args(const ProcParams& p, HdrGradeArgs& out, cudaStream_t stream);
    // パスの間のバッファとトーンカーブの表を放す（呼ぶ側はストリームの仕事を終えてから）
    void proc_release();
    // ON のパスが 1 つも無い（素通し。呼ぶ側は処理後の画像を作らず処理前をそのまま使う）
    static bool proc_is_identity(const ProcParams& p);
    // パスの間のバッファが今使っている表示用 GPU のメモリ（バイト。メモリの内訳のログ用）
    qint64 proc_buf_bytes() const;
    // 直前の proc_run が VRAM の空きが足りずにバッファを確保しなかったとき、その説明（空 = 足りた・別の理由）
    const QString& proc_vram_shortage() const { return procShortage_; }
    // そのとき、今の空きで持てるパスの間のバッファの数（0〜2）。畳み込み・ソーベルのパスはこの数 ＋ 1 までかけられる
    //   （補正は次のパスにまとめるのでバッファを使わない）
    int proc_vram_fit_bufs() const { return procFitBufs_; }

    // ==========================================================
    // 表示（display_view.cu）: 全解像度の処理後・処理前 → 表示の大きさの絵（RGBA16）＋ 表示ツール
    //   引数は dispgpu::ViewArgs（cuda_kernels/display_view.h）。rgba16 は入力の形式（10bit 経路）。hdr なら入力は RGBA16F（a.hdrPeak を使う）
    // ==========================================================
    bool display_view(const dispgpu::ViewArgs& a, bool rgba16, bool hdr, cudaStream_t stream);
    //   HMD の片目（a.vr は vrAimFov まで済ませたもの、出力はリニア）。HMD のスレッドから呼ぶ
    static bool display_view_hmd(const dispgpu::ViewArgs& a, bool rgba16, bool hdr, cudaStream_t stream);
    //   その元になる 1/k の画像（w × h。src は線形補間の texture、out はリニアの RGBA16F）
    static bool hmd_shrink(const SplitTex& src, cudaSurfaceObject_t out, int w, int h, int k, bool hdr, cudaStream_t stream);
    //   display_view の出力（SDR）を RGBA8 / RGBA16 に（見えている画面の画像保存）
    bool display_view_pack(cudaSurfaceObject_t src, uint8_t* dst, size_t pitch, int width, int height, bool is16, cudaStream_t stream);
    // 速さ重視のフィルタ（5.7）: a.proc（補正まで済んだもの）の映す範囲を小さい画像にして、フィルタ（ガウシアン・ソーベル・平均化）をかけ、
    //   a.small を埋める（この後の display_view がそこから読む）。係数は縮めた分に合わせて狭める
    bool proc_view(dispgpu::ViewArgs& a, const ProcParams& p, bool rgba16, bool hdr, cudaStream_t stream);

private:
    // ---- 処理パスのカーネルの起動（cuda_imageprocess.cpp）----
    //   pre: 前の補正（color）のパスをまとめてかける（null なら無し）
    bool proc_color(const procgpu::Image& src, const procgpu::Image& dst, int w, int h, bool rgba16,
                    const procgpu::ColorArgs& a, cudaStream_t stream);
    bool proc_convolve(const procgpu::Image& src, const procgpu::Image& dst, int w, int h, bool rgba16,
                       const procgpu::ConvArgs& a, const procgpu::ColorArgs* pre, cudaStream_t stream);
    bool proc_sobel(const procgpu::Image& src, const procgpu::Image& dst, int w, int h, bool rgba16,
                    const procgpu::SobelArgs& a, const procgpu::ColorArgs* pre, cudaStream_t stream);
    bool proc_filter_hdr(const procgpu::Image& src, const procgpu::Image& dst, int w, int h, const procgpu::ConvArgs* conv,
                         const procgpu::SobelArgs* sobel, const procgpu::HdrFilterArgs& hdr, cudaStream_t stream);
    // src をそのまま dst へ写す（ON のパスが無いとき。ふつうは呼ぶ側が処理後を作らず処理前を使う）
    bool proc_copy(const procgpu::Image& src, const procgpu::Image& dst, int w, int h, bool rgba16, cudaStream_t stream);

    bool display_shrink(const dispgpu::ViewArgs& a, void* dst, bool rgba16, bool hdr, cudaStream_t stream);

    // ---- 処理パスの並びとバッファ（cuda_imageprocess_filters.cpp）----
    struct ProcBuf { void* ptr = nullptr; size_t pitch = 0; };
    bool proc_into(const procgpu::Image& src, const procgpu::Image& dst, int w, int h, bool rgba16, bool hdr,
                   const ProcParams& p, cudaStream_t stream);
    bool proc_ensure_buf(int i, int w, int h, bool rgba16);
    bool proc_upload_curve(const ProcParams& p, cudaStream_t stream);
    void proc_upload_gain(HdrGradeArgs& a, cudaStream_t stream);
    procgpu::Image proc_buf_image(int i) const;

    static constexpr int kProcBufs = 2;   // パスの間（0・1 を交互に）
    ProcBuf procBuf_[kProcBufs];
    int     procBufW_ = 0, procBufH_ = 0;
    bool    procBuf16_ = false;
    ProcBuf viewBuf_[2];                  // 速さ重視のフィルタの小さい画像（表示の大きさ。交互に使う）
    int     viewBufW_ = 0, viewBufH_ = 0;
    float*  procCurve_ = nullptr;         // トーンカーブの表（デバイス。256 段 × RGB）
    QString procShortage_;                // 空きが足りずに確保しなかった説明（proc_vram_shortage）
    int     procFitBufs_ = kProcBufs;     // 今の空きで持てるバッファの数（proc_vram_fit_bufs）
    bool proc_check_vram(int bufs, int missing, int w, int h, bool rgba16);
    quint64 procCurveSerial_ = ~0ull;
    LogLutPx* logLut_ = nullptr;          // .cube の表（デバイス。log_lut_table）
    int       logLutN_ = 0;               //   その 1 辺
    uint64_t  logLutSerial_ = 0;          //   入っている LUT（CubeLut::serial。0 = 無い）
    float*  procGain_ = nullptr;          // HDR の掛け算の表（デバイス。hdrGainTable）
    float   procGainKey_[3] = {};         // それを作った gain（全部 0 = まだ）
    ushort4*      peakMap_   = nullptr;   // 場面ごとの明るさ: 測る点の値（デバイス）
    size_t        peakMapBytes_ = 0;
    unsigned int* peakBins_  = nullptr;   // 場面ごとの明るさ: 数える段（デバイス。kHdrPeakBins × 2）
    HdrPeakState* peakState_ = nullptr;   //   状態（デバイス）
    float*        peakHost_  = nullptr;   //   画面に出す用の値（ピン留め。カーネルが peakHostDev_ から直接書く）
    float*        peakHostDev_ = nullptr;
    bool          peakBinsDirty_ = true;  //   段が 0 でないかもしれない
};

#endif // CUDA_IMAGEPROCESS_H
