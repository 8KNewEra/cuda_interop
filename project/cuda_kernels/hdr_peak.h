// ==============================================================
// HDR 素材の「場面ごとの明るさ」: いまのコマの最大の明るさを測り、画面に合わせて圧縮するときの基準（hdrFit の peak）にする
//   測る値: RGB の最大を PQ の目盛り（0..1）で数え、上から kHdrPeakTop の割合を除いた所（1 点だけの輝きには引っ張られない）
//   追いかけ方: 前のコマからなめらかに動かす。明るくなるのは速く、暗くなるのはゆっくり。画面全体の明るさが急に変わったら
//     （場面の切り替わり）すぐ合わせる。時間は動画の時間で数える（再生の速さ・書き出しで変わらない）
//   カーネル（hdr_peak.cu）と C++（VideoEngine・テスト）の両方から読む。流れは docs/RENDER_CORE.md 1.6
// ==============================================================
#ifndef HDR_PEAK_H
#define HDR_PEAK_H

#include "hdr_grade.h"
#include "split_image.h"
#ifdef __CUDACC__
#include <cuda_fp16.h>
#endif

constexpr int   kHdrPeakBins  = 1024;      // PQ の目盛りの段（1 段は明るさの約 1〜2%）
constexpr int   kHdrPeakMaxW  = 2048;      // 測る点の列・行の数の上限（16K なら縦横 8 画素ごとに 1 点）
constexpr float kHdrPeakTop   = 0.00005f;  // 上から除く割合（2048×1152 で約 118 点）
constexpr float kHdrPeakUpSec = 0.1f, kHdrPeakAvgSec = 0.3f;   // 追いかける速さ（時定数）。暗くなるときは設定（HdrPeakStep::downSec）
constexpr float kHdrPeakCutLo = 0.01f, kHdrPeakCutHi = 0.03f;   // 平均の明るさ（PQ）がこれだけ離れたら、すぐ合わせ始める・完全に合わせる

// デバイスに置く状態。先頭の 2 つを、圧縮するカーネルがポインタで読む（÷ 203 nit。[0] 処理後、[1] 処理前）
struct HdrPeakState
{
    float peak[2];
    float pq[2];                           // 上の 2 つの PQ の目盛り（なめらかに動かしている値）
    float avg;                             // 平均の明るさ（PQ。同じく）
    int   valid;
};

// 測る点の値（補正前のリニア。半精度の RGBA）だけを集めた小さい画像。変換のカーネル（decode_10bit.cu の *_rgba16f_*）が、
//   画素を書くついでに入れる。後から全解像度の画像を飛び飛びに読むと、16K で約 2ms かかった（docs/RENDER_CORE.md 1.6）
struct HdrPeakMap
{
    ushort4* px;                           // null = 集めない
    int shift, step, cols, rows;           // step = 1 << shift。点 (i, j) = 元の画素 (i·step + step/2, j·step + step/2)
#ifdef __CUDACC__
    __device__ __forceinline__ bool wants(int x, int y) const
    {
        return px && (x & (step - 1)) == step / 2 && (y & (step - 1)) == step / 2 && (x >> shift) < cols && (y >> shift) < rows;
    }
    __device__ __forceinline__ void put(int x, int y, HdrRgb c) const
    {
        px[size_t(y >> shift) * cols + (x >> shift)] = make_ushort4(__half_as_ushort(__float2half_rn(c.r)), __half_as_ushort(__float2half_rn(c.g)),
                                                              __half_as_ushort(__float2half_rn(c.b)), 0);
    }
#endif
};

struct HdrPeakSource
{
    SplitTex   in;                         // 入力（補正前。点で読む）。map.px が null のときだけ使う（CPU デコード・一時停止中の描き直し）
    HdrPeakMap map;
    int        gradeOn;                    // 補正がある: 読んだ値に補正をかけたものも数える
};

struct HdrPeakStep
{
    int   reset;                           // 前のコマとつながっていない（開いた・シーク・止まっている）: すぐ合わせる
    float dt;                              // 前に測ったコマからの動画の時間（秒）
    float downSec;                         // 暗くなるときの時定数（秒。AppSettings::hdr_peak_down10）
};

HDR_HD int hdrPeakBin(HdrRgb c)
{
    const float m = fmaxf(c.r, fmaxf(c.g, c.b));
    const int   b = int(linearToPq(m * (kHdrWhiteNit / kHdrPqMaxNit)) * float(kHdrPeakBins));
    return b < kHdrPeakBins ? b : kHdrPeakBins - 1;
}

HDR_HD HdrPeakMap hdrPeakMapFor(int w, int h)
{
    int k = 0;                             // 間隔は 2 のべき（変換のカーネルが全画素で見分けるので、割り算を使わない）
    while ((w >> k) > kHdrPeakMaxW || (h >> k) > kHdrPeakMaxW) k++;
    return { nullptr, k, 1 << k, (w >> k) > 0 ? w >> k : 1, (h >> k) > 0 ? h >> k : 1 };
}

// 段の数 → 上から kHdrPeakTop を除いた明るさ（PQ の目盛り）と平均
HDR_HD void hdrPeakStats(const unsigned int* bins, float& top, float& avg)
{
    unsigned int n = 0;
    unsigned long long sum = 0;
    for (int i = 0; i < kHdrPeakBins; i++) { n += bins[i]; sum += (unsigned long long)bins[i] * i; }
    top = avg = 0.0f;
    if (n == 0) return;
    avg = float(sum) / float(n) / float(kHdrPeakBins);
    float skip = float(n) * kHdrPeakTop;
    for (int i = kHdrPeakBins - 1; i >= 0; i--) {
        if (float(bins[i]) > skip) {      // この段の途中（中は均等とみなす）
            top = i > 0 ? (float(i + 1) - skip / float(bins[i])) / float(kHdrPeakBins) : 0.0f;
            return;
        }
        skip -= float(bins[i]);
    }
}

// 測った値（PQ の目盛り）で状態を進める
HDR_HD void hdrPeakAdvance(HdrPeakState& s, float proc, float orig, float avg, const HdrPeakStep& p)
{
    const float now[2] = { proc, orig };
    if (p.reset || !s.valid) {
        s.pq[0] = proc; s.pq[1] = orig; s.avg = avg; s.valid = 1;
    } else {
        const float cut = hdrSmooth(kHdrPeakCutLo, kHdrPeakCutHi, fabsf(avg - s.avg));
        const float dt  = fmaxf(p.dt, 0.0f);
        const float ka  = 1.0f - expf(-dt / kHdrPeakAvgSec);
        s.avg += (avg - s.avg) * fmaxf(ka, cut);
        for (int i = 0; i < 2; i++) {
            const float k = 1.0f - expf(-dt / (now[i] > s.pq[i] ? kHdrPeakUpSec : fmaxf(p.downSec, 0.01f)));
            s.pq[i] += (now[i] - s.pq[i]) * fmaxf(k, cut);
        }
    }
    for (int i = 0; i < 2; i++) s.peak[i] = fmaxf(1.0f, pqToLinear(s.pq[i]) * kHdrGradeTop);
}

#endif // HDR_PEAK_H
