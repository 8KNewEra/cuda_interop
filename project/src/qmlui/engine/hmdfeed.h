#ifndef HMDFEED_H
#define HMDFEED_H

// ==============================================================
// HMD に見せるコマの受け渡し（VideoEngine → HmdOutput のスレッド。docs/RENDER_CORE.md 10）
//   HMD は 90 Hz で、画面とは別の拍で同じコマを何度も描く。描く元は 2 通り:
//     縮めた画像（small）: HMD の 1 画素が元の 2 画素以上を覆うとき。engine が処理後を作るたびに 1 回縮め、画面の表示と HMD で使う
//       （16K をスクリーンに映すと、全解像度からでは描くたびに 1 GB 読む）。5 枚を順に書くので、処理中のコマが 2 つあっても
//       できあがったものが残り、HMD は出すべき時刻のコマを選べる（hmdcadence.h）。engine も HMD を待たない
//       縮めなくてよいときも、大きすぎなければ同じ大きさの写し（k = 1）を使う（時刻で選ぶため）
//     全解像度: 写さずに、engine のものをそのまま読む。engine は書き換える前に HMD が最後に積んだ描画（read）を、HMD は描く前に wrote を GPU で待つ
//   鍵は「書き換えを積み始めてから処理後ができるまで」と「両目の描画を積む間」だけ持つ（どちらも積むだけなので短い）
// ==============================================================

#include <QtGlobal>
#include <cuda_runtime.h>
#include <atomic>
#include <mutex>
#include "cuda_kernels/display_view.h"
#include "src/qmlui/engine/hmdcadence.h"
#include "src/qmlui/engine/hmdpace.h"

// 1 コマの描き方（画像・色・向き。範囲と VR は目ごとに決める）
struct HmdFrame
{
    dispgpu::ViewArgs view;
    VrSource vr;
    float  imgW = 0, imgH = 0, dispW = 0, dispH = 0;   // 向きを直した画像と、平らに映すときの大きさ
    bool   rgba16 = false, hdr = false;
    quint64 serial = 0;            // 処理後を作るたびに増える
    qint64  dueNs = 0;             // 出すべき時刻（mono_now_ns。0 = すぐ）
};

// 縮めた画像（元の 1/k。リニアの RGBA16F）
struct HmdSmall
{
    cudaArray_t array = nullptr;
    cudaSurfaceObject_t surf = 0;
    cudaTextureObject_t tex = 0;   // 線形補間
    int    w = 0, h = 0, k = 1;
    float* peaks = nullptr;        // このコマの場面の明るさの写し（デバイス。HDR 素材だけ使う）
    cudaEvent_t wrote = nullptr, read = nullptr;   // 縮め終わった・HMD が最後に読んだ
    bool   readUsed = false;
    bool   valid = false;          // 中身がある
    HmdFrame frame;

    bool create(int w, int h);
    void release();
};

struct HmdFeed
{
    std::timed_mutex lock;
    int    device = -1;
    cudaEvent_t wrote = nullptr, read = nullptr;
    bool   readUsed = false;       // read を付けたことがある
    bool   valid = false;          // frame の内容で描いてよい（書き換えの途中は false）
    bool   gone = true;            // 映すコマが無い（ファイルを閉じた）
    HmdFrame frame;
    static constexpr int kSmalls = 5;   // 処理中 2 コマ（kMaxFramesInFlight）＋ 出すのを待つ 2 コマ ＋ 今出している 1 枚
    HmdSmall pool[3][kSmalls];     // 1/2・1/4・同じ大きさ。行き来しても作り直さない（作り直すと 10〜25 ms 止まる）
    HmdSmall* small = pool[0];     // 今使っている方
    int    newest = -1;            // 縮めた画像の一番新しいもの（-1 = 使わない）
    bool   smallFresh = false;     // newest は今の処理後から作った（画面の表示が使ってよい）
    int    floorK = 1;             // メモリが足りず 1/2 を作れないとき 4（1/4 で代える）
    bool   smallFailed = false;    // 1/4 も確保できなかった（全解像度から描く）
    bool   copyFailed = false;     // 同じ大きさの写しを確保できなかった（同上）
    qint64 nextDueNs = 0;          // 次に見せるコマの出すべき時刻（1 回で使い捨て）
    HmdCadence cadence;            // HMD のスレッドだけ
    std::atomic<qint64> drawnNs{0};   // HMD の絵を最後に描いた時刻
    std::atomic<qint64> periodNs{0};  // HMD の 1 コマの長さ
    std::atomic<qint64> drawNs{0};    // 両目の描画の GPU の時間（平均）
    std::atomic<qint64> frames{0}, late{0}, fresh{0};   // 描いたコマ、間に合わなかったコマ、動画の新しいコマ（通し）
    std::atomic<int> wantK{1};     // HMD が欲しい縮め方（HMD のスレッドが決める）

    bool createEvents();
    void destroyEvents();
    void dropSmalls();             // 縮めた画像の中身を、後で使わない
    void forget();                 // 映すコマが無くなった。メモリが足りなかったことも忘れる（次の動画は小さいかもしれない）
};

// 片目。位置は正面にした所から（m。x 右・y 上・z 前）、画角は正接（左・下は負）
struct HmdEye
{
    VrAxes axes;
    float  x = 0, y = 0, z = 0;
    float  left = -1, right = 1, up = 1, down = -1;
};

struct HmdDraw
{
    cudaStream_t stream = nullptr;
    cudaSurfaceObject_t out = 0;   // 両目を横に並べた RGBA16F（リニア）
    int    eyeW = 0, eyeH = 0;
    HmdEye eye[2];
    float  screenDist = 2.0f;      // 平らな映像のスクリーン: 距離と、16:9 のときの幅（m）
    float  screenW = 2.6f;
    qint64 periodNs = 0;           // HMD の 1 コマの長さ
    qint64 tickNs = 0;             // この絵の拍の時刻（mono_now_ns。HmdTick）
    qint64 drawNs = 0;             // 測った両目の描画の GPU の時間（平均。0 = まだ）
    qint64 frames = 0, late = 0, fresh = 0;   // ここまでに描いたコマ、間に合わなかったコマ、動画の新しいコマ
    cudaEvent_t begin = nullptr;   // 計測: 書き換えを待ち終えた所に付ける（nullptr なら付けない）
};

enum class HmdDrawn { Drawn, Keep, None };   // 描いた / 今は描けない（前の絵を出し直す）/ 映すコマが無い

#endif // HMDFEED_H
