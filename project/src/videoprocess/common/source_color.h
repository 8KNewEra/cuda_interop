#ifndef SOURCE_COLOR_H
#define SOURCE_COLOR_H

// ==============================================================
// 素材の色（docs/PLAN_HDR.md 2）
//   SourceTag  : ファイルに書いてあったまま。開くときに 1 回決める（decode_thread::set_color_info）
//   SourceColor: 変換・表示・書き出しが使う値。SourceTag に、手で選んだ素材の種類と色域を当てて作る（resolve）
//   DecodeInfo の tag と color。Qt に依存しない（単体で試せる）
// ==============================================================

#include "cuda_kernels/hdr_color.h"
#include "cuda_kernels/log_color.h"
#include "cuda_kernels/yuv_matrix.h"
#include "src/videoprocess/common/hdr_light.h"

extern "C" {
#include <libavutil/pixfmt.h>
}

// 素材の種類（AppSettings::source_kind）。素材に書いてある印を使わず、選んだものとして読む。LOG はカメラの Log 撮影（log_color.h）
enum SourceKind { SOURCE_AUTO = 0, SOURCE_SDR = 1, SOURCE_PQ = 2, SOURCE_HLG = 3, SOURCE_LOG = 4 };
// 素材の色の範囲（原色。AppSettings::source_prim）。同じく、印を使わず選んだものとして読む
enum SourcePrim { SOURCE_PRIM_AUTO = 0, SOURCE_PRIM_709 = 1, SOURCE_PRIM_P3 = 2, SOURCE_PRIM_2020 = 3 };

// Log として読むとき（SOURCE_LOG）の選択。AppSettings の log_* から作る
struct LogChoice {
    int   format = 0;                // kLogFormats の番号
    int   out    = LOG_OUT_LINEAR;   // LogOut（LUT を使わなければ LINEAR）
    float gain   = 1.0f;             // 露出（2 の段数乗）
};

struct SourceTag {
    int   matrix        = YUVMAT_BT709;          // YuvMatrixId
    bool  matrixGuessed = false;                 //   行列の印が無く、大きさから決めた（docs/DECODE_CORE.md 5.4）
    bool  fullRange     = false;
    int   primaries     = AVCOL_PRI_UNSPECIFIED; // AVColorPrimaries
    int   trc           = HDR_TRC_NONE;          // HdrTrc
    float peakNit       = kHdrDefaultPeakNit;    // PQ として読むときの最大の明るさ
    hdrlight::Light light;                       // 明るさの情報（PQ でなくても控える。後から PQ として読むことがある）
    int   dvProfile     = 0;                     // Dolby Vision のプロファイル（0 = 違う）
    bool  dvOnly        = false;                 //   普通の HDR と互換が無い（プロファイル 5 など。専用の色形式）
    bool  dvReadable    = false;                 //   dvOnly のうち、補正の情報（RPU）を読んで正しく出せるもの（HEVC のプロファイル 5 を NVDEC で読むとき）
};

struct SourceColor {
    // YUV → RGB
    int   matrix        = YUVMAT_BT709;
    bool  matrixGuessed = false;
    bool  fullRange     = false;
    // HDR（trc が HDR_TRC_NONE なら SDR）
    int   trc           = HDR_TRC_NONE;
    bool  dovi          = false;                 // Dolby Vision の専用の色形式として読む（cuda_kernels/dovi_color.h。行列・原色の印は使わない）
    int   log           = LOG_CURVE_NONE;        // LogCurve。Log として読む（log_color.h）。LUT なしなら、読んだ後は PQ・BT.2020 の素材と同じ
    int   logGamut      = 0;                     //   LogGamut
    int   logOut        = LOG_OUT_LINEAR;        //   LogOut
    float logGain       = 1.0f;                  //   露出（2 の段数乗）
    int   hdrPrim       = HDR_PRIM_BT2020;       // HdrPrim。読み込むときに BT.2020 へ直す
    float peakNit       = kHdrDefaultPeakNit;    // 最大の明るさ。PQ でなければ常に 1000
    hdrlight::Light light;                       // HDR のまま書き出すときに引き継ぐ（PQ だけ）
    // 原色。SDR の書き出しに同じ印を付ける
    int   primaries     = AVCOL_PRI_UNSPECIFIED; // AVColorPrimaries
    int   sdrPrim       = HDR_PRIM_BT709;        // SDR として出すときの原色（HdrPrim）。BT.709 でなければ、画面に出すときに直す（docs/RENDER_CORE.md 1.8）

    bool      logRestorable() const { return log != LOG_CURVE_NONE && logOut == LOG_OUT_LINEAR; }   // 元の Log に戻して書き出せる（LUT を通していない）
    HdrSource hdrSource() const { return { trc, hdrPrim }; }
    YuvCoef   yuv(int bits) const { return makeYuvCoef(matrix, fullRange, bits); }   // bits: 入力の値のビット数

    // 印が HDR でないものを PQ / HLG として読むときは、印そのものが当てにならないので、行列は BT.2020、原色は（選んでいなければ）P3 と書いてなければ BT.2020 とみなす。
    // 行列の印が無くて BT.2020 の範囲を選んだときも、行列は BT.2020 とみなす（範囲だけ BT.2020 の動画は普通無い）
    //   log: kind が SOURCE_LOG のときだけ使う
    static SourceColor resolve(const SourceTag& t, int kind, int prim, const LogChoice& log = {})
    {
        SourceColor c;
        if (kind == SOURCE_LOG) {   // 行列とレンジは素材の印のまま（カメラは普通 BT.709 と書く）
            const LogFormat& f = logFormatAt(log.format);
            const bool sdr = log.out == LOG_OUT_LUT_SDR;
            c.log = f.curve;
            c.logGamut = f.gamut;
            c.logOut = log.out;
            c.logGain = log.gain;
            c.matrix = t.matrix;
            c.matrixGuessed = t.matrixGuessed;
            c.fullRange = t.fullRange;
            c.trc = sdr ? HDR_TRC_NONE : log.out == LOG_OUT_LUT_HLG ? HDR_TRC_HLG : HDR_TRC_PQ;
            c.primaries = sdr ? AVCOL_PRI_BT709 : AVCOL_PRI_BT2020;
            c.sdrPrim = sdr ? HDR_PRIM_BT709 : HDR_PRIM_BT2020;
            if (log.out == LOG_OUT_LINEAR)
                c.peakNit = fminf(fmaxf(kLogPeakNit * powf(log.gain, 1.2f), kHdrWhiteNit), kHdrPqMaxNit);
            return c;
        }
        if (t.dvReadable && (kind == SOURCE_AUTO || kind == SOURCE_PQ)) {   // 読んだ後は BT.2020 のリニア。書き出しなどは PQ・BT.2020 の素材と同じ
            c.dovi = true;
            c.trc = HDR_TRC_PQ;
            c.primaries = AVCOL_PRI_BT2020;
            c.sdrPrim = HDR_PRIM_BT2020;
            c.matrix = YUVMAT_BT2020;
            c.fullRange = t.fullRange;
            c.peakNit = t.peakNit;
            c.light = t.light;
            return c;
        }
        c.trc = kind == SOURCE_SDR ? HDR_TRC_NONE : kind == SOURCE_PQ ? HDR_TRC_PQ : kind == SOURCE_HLG ? HDR_TRC_HLG : t.trc;
        const bool forced = c.trc != HDR_TRC_NONE && t.trc == HDR_TRC_NONE;

        const bool matrix2020 = forced || (prim == SOURCE_PRIM_2020 && t.matrixGuessed);
        c.matrix        = matrix2020 ? int(YUVMAT_BT2020) : t.matrix;
        c.matrixGuessed = !matrix2020 && t.matrixGuessed;
        c.fullRange     = t.fullRange;

        c.primaries = prim == SOURCE_PRIM_709 ? int(AVCOL_PRI_BT709) : prim == SOURCE_PRIM_P3 ? int(AVCOL_PRI_SMPTE432)
                    : prim == SOURCE_PRIM_2020 ? int(AVCOL_PRI_BT2020) : t.primaries;
        const bool p3 = c.primaries == AVCOL_PRI_SMPTE432 || c.primaries == AVCOL_PRI_SMPTE431;   // 431（劇場の白）も D65 として扱う（近似）
        c.sdrPrim = c.primaries == AVCOL_PRI_BT2020 ? HDR_PRIM_BT2020 : p3 ? HDR_PRIM_P3 : HDR_PRIM_BT709;
        if (c.trc != HDR_TRC_NONE) {
            const bool ignore709 = forced && prim == SOURCE_PRIM_AUTO;
            c.hdrPrim = p3 ? HDR_PRIM_P3 : c.primaries == AVCOL_PRI_BT709 && !ignore709 ? HDR_PRIM_BT709 : HDR_PRIM_BT2020;
        }
        if (c.trc == HDR_TRC_PQ) { c.peakNit = t.peakNit; c.light = t.light; }
        return c;
    }
};

#endif // SOURCE_COLOR_H
