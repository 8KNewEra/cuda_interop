// ==============================================================
// 表示用の縮小と表示ツール（display_view.cu）の引数
//   全解像度の処理後（と処理前）の画像から、画面に映す範囲だけを表示の大きさの絵にする:
//     出力 1 画素が覆う元画像の範囲に、線形補間の読み（1 回で 2×2 画素の平均）を縦横 maxTaps 個まで
//     等間隔に置いて平均する。範囲が 2×maxTaps 画素以下ならすべての画素が入る（4K 画面に 16K の全体で 4 画素）、
//     それより広い（小さい窓）ときは間引く。全画素を読む面積平均は 16K で 3ms 余りかかった（読み出しの帯域）
//     拡大は最近傍（1 画素が画面の 1.5px 以上）か線形補間
//   その上に表示ツールをかける（順番は旧 zebra.frag と同じ）:
//     比較表示 → 透明な所の市松模様 → チャンネル → ゼブラ → タイル境界の段差（VR・立体は境目の線も）
//   出力は RGBA16F（上の行が 0 行目）。起動口は CUDA_ImageProcess::display_view（cuda_imageprocess.cpp）
// ==============================================================
#ifndef DISPLAY_VIEW_H
#define DISPLAY_VIEW_H

#include <cuda_runtime.h>
#include "split_image.h"   // SplitTex（1 辺 16384 を超える画像は面に分かれる）
#include "orientation.h"   // 向き（回転・反転）
#include "hdr_color.h"     // HdrPrim
#include "hdr_grade.h"     // HdrGradeArgs
#include "vr_view.h"       // VR・立体（VrArgs）

namespace dispgpu {

struct ViewArgs
{
    // 入力（texture object。要素は RGBA8 = uchar4 / RGBA16 = ushort4 / HDR の RGBA16F = float4、点で読む・端は伸ばす。上の行が 0 行目）
    SplitTex proc;                      // 処理後
    SplitTex orig;                      // 処理前（比較表示・タイル境界）
    // 同じ画像の線形補間の texture object（0..1 の float。縮小・拡大の読み。面の継ぎ目は 4 点を読んで補間: split_image.h）
    SplitTex procLinear;
    SplitTex origLinear;
    // 処理後を 1/procSmallK に縮めた画像（リニアの RGBA16F の線形補間。HMD がオンのとき engine が作る: RENDER_CORE.md 10）。あれば縮小表示はこちらから読む
    cudaTextureObject_t procSmall = 0;
    int   procSmallK = 1;
    int   srcW = 0, srcH = 0;
    // 向き（TurnBits）と、直した後の画像の大きさ。映す範囲・比較の境目・縞・市松模様は直した後の座標、画素を読む位置とタイルの境界は元画像
    int   turn = 0;
    int   dispW = 0, dispH = 0;
    // 映す範囲（向きを直した画像の画素。左上原点。小数でよい）
    float sx = 0, sy = 0, sw = 0, sh = 0;
    // VR・立体（on のときは display_view_vr_* を使う）。見回す形式（vr_view.h）では、映す範囲・比較の境目・縞は出力の画素（頼まれた範囲が
    //   0 〜 dispW。余白の分だけ sx・sy が負になる）。元画像のどこを読むかは画素ごとに vr から決める
    VrArgs vr;
    // 出力（表示用の組のテクスチャ。RGBA16F = D3D11 の R16G16B16A16_FLOAT。outW × outH だけ書く）
    cudaSurfaceObject_t out = 0;
    int   outW = 0, outH = 0;
    int   outX = 0;                     // HMD（1 枚に両目を横に並べて描く）: この目の左端
    int   procIsLinear = 0;             // HMD: procLinear はもうリニア（SDR 素材の縮めた画像）
    int   nearest = 0;                  // 拡大を最近傍で（元の 1 画素が画面の 1.5px 以上）
    // 速さ重視のフィルタ（IMG_PROCESS_CORE.md 5.7）: 処理後を proc からではなく、縮めて（拡大表示なら見えている所を切り出して）フィルタを
    //   かけた小さい画像から読む。ptr が null なら使わない。小さい画像は元画像の向きのまま、画素 (i, j) が元画像の
    //   [x0 + i·stepX, …) × [y0 + j·stepY, …) に当たる。形式は RGBA16（SDR 素材）/ RGBA16F（HDR 素材。リニア）
    struct Small {
        const void* ptr = nullptr;
        size_t pitch = 0;
        int   w = 0, h = 0;
        float x0 = 0, y0 = 0, stepX = 1, stepY = 1;
        int   linear = 0;               // 線形補間で読む（切り出しを 1〜1.5 倍で映すとき）
    } small;
    int   maxTaps = 4;                  // 出力 1 画素あたりの線形補間の読みの数の上限（縦横それぞれ。1〜kViewMaxTaps。既定 kViewDefaultTaps）

    // 透明な所の市松模様（orig の A = アルファ。色は黒と重ねてあるので、模様 × (1 − A) を足す）
    int   checkerOn = 0;
    float checkerCell = 12.0f;          // 1 マスの大きさ（出力の画素。模様は画像の左上から並べる）

    // ---- 表示ツール（長さは元画像の画素）----
    int   compareOn = 0;
    int   compareDir = 0;               // 0 = 左右（左が補正前）、1 = 上下（上が補正前）
    float comparePos = 0.5f;            // 境目の位置 0..1（左端 / 上端から）
    float compareLineW = 2.0f;          // 境目の線の太さ（縮小表示では出力 1 画素より細くしない）
    int   channel = -1;                 // -1 = そのまま、0 = R、1 = G、2 = B、3 = 輝度
    int   zebraOn = 0, zebraHighOn = 0, zebraLowOn = 0;
    float zebraHigh = 1.0f, zebraLow = 0.0f;   // 0..1
    float zebraPeriod = 40.0f;          // 縞 1 周期の幅
    int   seamOn = 0;
    int   tileCols = 1, tileRows = 1;   // タイルの列数・行数
    int   tileW = 0, tileH = 0;         // 1 タイルの幅・高さ
    int   seamBand = 3;                 // 強調する帯の半幅
    float seamThr = 0.1f;               // 段差のしきい値（0..1）
    float seamColor[3] = {1.0f, 1.0f, 1.0f};

    // 画面のガンマ（SDR で出すときだけ）: 値を outGamma 乗する。outSrgb なら、その後 sRGB のカーブの値に直す
    //   （Windows の HDR がオンのモニターは SDR の窓を sRGB のカーブで読むので、読んだ結果がちょうど outGamma 乗になる）。0 = そのまま
    float outGamma = 0.0f;
    int   outSrgb = 0;

    // SDR 素材の原色（HdrPrim）。BT.709 でなければ、読んだ値を BT.709 に直して出す（sdrTo709）。値を見るチャンネル表示と、ゼブラ・タイル境界の判定は元の値
    int   sdrPrim = HDR_PRIM_BT709;

    // HDR 化（SDR 素材を HDR で出すとき。sdr_expand.h）。チャンネル表示と、比較表示の補正前の側にはかけない
    float expand = 0.0f;                // 強さ 0..1（0 = しない）
    float expandPeak = 1.0f;            // 白をどこまで明るくするか ÷ UI の白

    HdrLook look = {};                  // 明るい所の縮め方（HDR 素材）と、BT.709 からはみ出す色の扱い

    // ---- HDR 素材（入力が RGBA16F。display_view_rgba16f_kernel だけが使う。式は hdr_color.h）----
    float hdrPeak = 1.0f;               // 処理後の最大の明るさ ÷ 203 nit（補正していなければ素材のもの）
    int   gradeOn = 0;                  // proc は補正前（入力）。読むたびに grade をかける（全解像度の処理後を作らない: IMG_PROCESS_CORE.md 5.6）
    HdrGradeArgs grade = {};
    int   tapScale = 0;                 // 小さい画像を作るとき（display_shrink）: 読むたびに補正の目盛り（grade）に直し、目盛りの上で平均して、そのまま書く
    float hdrPeakOrig = 1.0f;           // 処理前（素材）の最大の明るさ ÷ 203 nit
    const float* hdrPeaks = nullptr;    // 場面ごとの明るさ（デバイス。[0] 処理後、[1] 処理前。hdr_peak.h）。null なら上の 2 つを使う
    float hdrOutScale = 0.0f;           // HDR で出すとき: 203 ÷ UI の白（nit）。0 = SDR に圧縮して出す。SDR 素材を HDR で出すとき（原色が BT.709 でない・HDR 化）は 1（SDR の白 = UI の白）
    float hdrOutMax = 0.0f;             // HDR で出すとき: この明るさ（÷ 203 nit）に収まるように圧縮する。0 = 圧縮しない

    // タイルの境目の線（VR・立体だけ。ほかは QML が引く）
    int   gridOn = 0;
    float gridColor[3] = {1.0f, 1.0f, 1.0f};
};

// ブロックは 32×8（出力 1 画素 1 スレッド）
constexpr int kViewBX = 32, kViewBY = 8;
// 出力 1 画素あたりの線形補間の読みの数の上限（縦横それぞれ。2 なら 4 回 = 最大 4×4 画素）。読む数は範囲の幅 / 2 の切り上げ。
//   既定は上限いっぱい（1 回だと読む位置が元の画素の中心に乗る所で間引きと同じになり、2〜4 倍の縮小で細かい模様が動くとチラつく。
//   16K 240fps では表示用 GPU の時間が増えて fps が数 % 落ちる: IMG_PROCESS_CORE.md 8）。CUDA_VIEWER_VIEW_TAPS（1〜4）で変えられる（測り比べる用）
constexpr int kViewMaxTaps = 4;
constexpr int kViewDefaultTaps = kViewMaxTaps;

} // namespace dispgpu

#endif // DISPLAY_VIEW_H
