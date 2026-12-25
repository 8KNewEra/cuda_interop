#ifndef PROCPARAMS_H
#define PROCPARAMS_H

// ==============================================================
// 処理パス（画像補正・色補正・トーンカーブ / ガウシアン / ソーベル / 平均化）の値
//   設定（g_AppSettings）と係数（FilterKernel）から、CUDA のカーネルの引数にそのまま渡せる値を作る
//   （CUDA_ImageProcess::proc_run が使う）。式は docs/IMG_PROCESS_CORE.md 6 節
// ==============================================================

#include "cuda_kernels/hdr_grade.h"
#include <QString>
#include <QtGlobal>
#include <vector>

struct AppSettings;

// ガウシアン / 平均化の係数（行優先 (2r+1)²、正規化済み。最大 9×9）
//   size = 0 は係数が来ていない（固定の 7×7 を使う）
struct FilterTaps
{
    int   size = 0;
    float k[81] = {};
};

struct ProcParams
{
    // ---- 画像補正・色補正・トーンカーブ（colorcorrect。1 パス）----
    bool  toneOn = false, rgbOn = false, curveOn = false;
    float brightness = 0, contrast = 1, shadows = 0, highlights = 0, gamma = 1;
    float wb[3] = {1, 1, 1}, gain[3] = {1, 1, 1}, offset[3] = {}, rgbGamma[3] = {1, 1, 1};
    float saturation = 1;
    std::vector<float> curve;          // 256 段 × RGB（RGB 全体のカーブを先に掛けた合成済み）。curveOn のときだけ
    quint64 curveSerial = 0;           // curve を作り直すたびに増える（CUDA へ送り直す目印）

    // ---- ガウシアン ----
    bool  gaussianOn = false;
    int   gaussianMode = 0;            // 0 = ぼかし、1 = シャープ化（アンシャープマスク）
    float sharpenAmount = 1;           // 0..5
    FilterTaps gaussian;

    // ---- ソーベル ----
    bool  sobelOn = false;
    int   sobelMode = 1;               // 1 = エッジのみ（輝度）、2 = ピーキング（0 は R だけで見る従来の動作）
    float peakThreshold = 0.25f;       // 0..1
    float peakColor[3] = {1, 0, 0};

    // ---- 平均化 ----
    bool  averagingOn = false;
    FilterTaps averaging;

    bool colorPass() const { return toneOn || rgbOn || curveOn; }
    bool filterPass() const { return gaussianOn || sobelOn || averagingOn; }   // 周りの画素を使うもの

    // ---- HDR 素材の補正（上と同じ設定から、hdr_grade.h の値を作る。docs/IMG_PROCESS_CORE.md 5.5）----
    HdrGradeArgs hdrGrade() const;     // curve は curve.data()（ホスト）。ON/OFF は今のもの

    // 設定と係数から全部作る（hdr: HDR 素材。トーンカーブは HDR 用のもの。設定・係数が変わったとき。トーンカーブの表は文字列が変わったときだけ作り直す）
    void update(const AppSettings& a, const FilterTaps& gauss, const FilterTaps& avg, bool hdr);
    // ON/OFF だけ読み直す（毎フレーム。処理パスの並びは設定をそのまま見る）
    void readSwitches(const AppSettings& a);

private:
    int   hdrScale_ = kHdrGradeDefault;   // HdrGradeScale
    float hdrWb_[3] = {1, 1, 1};          // 色温度・ティント（リニア）
    QString curveKey_;                 // curve を作った元の文字列（4 本をつないだもの）
};

// HDR 素材の補正の目盛り（HdrGradeScale）。設定の値。環境変数 CUDA_VIEWER_HDR_GRADE（pq / log）があればそれ（比べる用。設定は変えない）
int hdrGradeScale(const AppSettings& a);

#endif // PROCPARAMS_H
