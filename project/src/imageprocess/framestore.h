#ifndef FRAMESTORE_H
#define FRAMESTORE_H

// ==============================================================
// FrameStore: 全解像度の画像の置き場（CUDA の array。自分で確保する（ensure）か、外で作った array を使う
//   （adopt。既定は D3D11 のテクスチャを CUDA に取り込んだもの: D3D11Planes。VideoEngine::framesOn_））
//   入力（in）  : デコード結果を変換した画像（処理前）。変換のカーネルが surface で書く
//   処理後（proc）: 処理パスの結果。処理パスが全部 OFF のときは作らず、入力をそのまま使う（VideoEngine::procIsInput_）
//   どちらも上の行が 0 行目。形式は 8bit 経路 RGBA8 / 10bit 経路 RGBA16 / HDR 素材 RGBA16F。
//   SDR（sdr） : HDR 素材の処理後を SDR に圧縮した RGBA16。画像保存と SDR での書き出しの間だけ持つ（ensureSdr / releaseSdr）
//   1 辺が 16384 を超えたら 1 枚の画像を 2×2 などの面に分けて持つ（cuda_kernels/split_image.h。置き場の種類によらない）。
//   カーネルへは面を束ねた SplitSurf / SplitTex で渡し、面と面の中の位置はカーネルの側で引く
//   surface（書く・処理パス）と texture object（作ったまま持つ。コマごとに作り直さない）:
//     tex      : 要素のまま点で読む（ヒストグラム・エンコード・画像保存・表示の最近傍とツール）。端は伸ばす
//     texLinear: 0..1 の float で 2×2 の線形補間（表示の縮小。1 回の読みで 4 画素の平均）。端は伸ばす
//   読み書きはすべて VideoEngine の変換のストリームで順番に積む
// ==============================================================

#include "cuda_kernels/proc_filters.h"   // procgpu::Image
#include "cuda_kernels/split_image.h"
#include <cuda_runtime.h>
#include <QtGlobal>

class FrameStore
{
public:
    FrameStore() = default;
    ~FrameStore() { release(); }
    FrameStore(const FrameStore&) = delete;
    FrameStore& operator=(const FrameStore&) = delete;

    struct Plane {
        cudaArray_t array[kSplitMaxPlanes] = {};   // 面ごと（並びは SplitGrid。分けないときは [0] だけ）
        SplitSurf   surf;
        SplitTex    tex;
        SplitTex    texLinear;
        procgpu::Image image() const { procgpu::Image im; im.surf = surf; return im; }
    };

    // w × h・形式（rgba16）の入力と処理後を用意する（同じなら何もしない）。確保できなければ false（何も持たない）。
    //   作り直すときは前のものを放す（release と同じ約束）
    //   hdr: どちらも RGBA16F にする（HDR 素材。rgba16 = true で呼ぶ。docs/PLAN_HDR.md）
    bool ensure(int w, int h, bool rgba16, bool hdr = false);
    // 外で確保した array（D3D11Planes が取り込んだものなど）を使う。面の数と並びは splitGrid(w, h) に合わせる。
    //   array を放すのは持ち主（release は object だけ消す）
    bool adopt(const cudaArray_t* in, const cudaArray_t* proc, int w, int h, bool rgba16, bool hdr = false);
    // SDR の画像を用意する（あれば何もしない）/ 放す（読み書きする仕事を終えてから）。release でも放す
    bool ensureSdr();
    void releaseSdr() { freePlane(sdr_, true); }
    bool hasSdr() const { return sdr_.array[0]; }
    // 全部放す。呼ぶ側は、これを読み書きするストリームの仕事を終えてから呼ぶ（texture object は使用中に消せない）
    void release();

    bool   valid()   const { return in_.array[0] && proc_.array[0]; }
    int    width()   const { return grid_.w; }
    int    height()  const { return grid_.h; }
    bool   rgba16()  const { return rgba16_; }
    const SplitGrid& grid() const { return grid_; }
    qint64 planeBytes() const { return 1LL * grid_.w * grid_.h * (rgba16_ ? 8 : 4); }   // 1 枚ぶん
    qint64 bytes()   const { return valid() ? 2 * planeBytes() : 0; }                    // 入力と処理後（SDR の画像は一時的なので数えない）

    const Plane& in()   const { return in_; }
    const Plane& proc() const { return proc_; }
    const Plane& sdr()  const { return sdr_; }

private:
    bool makeArrays(Plane& p, bool half);    // half: RGBA16F
    bool makeObjects(Plane& p, bool half);
    static void freePlane(Plane& p, bool owned);   // owned: array も放す

    Plane in_, proc_, sdr_;
    bool  owns_ = true;   // array を自分で確保した（adopt なら false）
    SplitGrid grid_;
    bool  rgba16_ = false;
    bool  hdr_ = false;     // 入力と処理後が RGBA16F
};

#endif // FRAMESTORE_H
