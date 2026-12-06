#ifndef FRAMESTORE_H
#define FRAMESTORE_H

// ==============================================================
// FrameStore: 全解像度の画像の置き場（CUDA の array。自分で確保する（ensure）か、外で作った array を使う
//   （adopt。既定は D3D11 のテクスチャを CUDA に取り込んだもの: D3D11Planes。VideoEngine::framesOn_））
//   入力（in）  : デコード結果を変換した画像（処理前）。変換のカーネルが surface で書く
//   処理後（proc）: 処理パスの結果。処理パスが全部 OFF のときは作らず、入力をそのまま使う（VideoEngine::procIsInput_）
//   どちらも上の行が 0 行目。形式は 8bit 経路 RGBA8 / 10bit 経路 RGBA16。
//   surface（書く・処理パス）と texture object（作ったまま持つ。コマごとに作り直さない）:
//     tex      : 要素のまま点で読む（ヒストグラム・エンコード・画像保存・表示の最近傍とツール）。端は伸ばす
//     texLinear: 0..1 の float で 2×2 の線形補間（表示の縮小。1 回の読みで 4 画素の平均）。端は伸ばす
//   読み書きはすべて VideoEngine の変換のストリームで順番に積む
// ==============================================================

#include "cuda_kernels/proc_filters.h"   // procgpu::Image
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
        cudaArray_t         array = nullptr;
        cudaSurfaceObject_t surf  = 0;
        cudaTextureObject_t tex   = 0;
        cudaTextureObject_t texLinear = 0;
        procgpu::Image image() const { procgpu::Image im; im.surf = surf; return im; }
    };

    // w × h・形式（rgba16）の入力と処理後を用意する（同じなら何もしない）。確保できなければ false（何も持たない）。
    //   作り直すときは前のものを放す（release と同じ約束）
    bool ensure(int w, int h, bool rgba16);
    // 外で確保した array（D3D11Planes が取り込んだものなど）を使う。array を放すのは持ち主（release は object だけ消す）
    bool adopt(cudaArray_t in, cudaArray_t proc, int w, int h, bool rgba16);
    // 全部放す。呼ぶ側は、これを読み書きするストリームの仕事を終えてから呼ぶ（texture object は使用中に消せない）
    void release();

    bool   valid()   const { return in_.array && proc_.array; }
    int    width()   const { return w_; }
    int    height()  const { return h_; }
    bool   rgba16()  const { return rgba16_; }
    qint64 bytes()   const { return valid() ? 2LL * w_ * h_ * (rgba16_ ? 8 : 4) : 0; }

    const Plane& in()   const { return in_; }
    const Plane& proc() const { return proc_; }

private:
    bool makePlane(Plane& p);
    bool makeObjects(Plane& p);
    void freePlane(Plane& p);

    Plane in_, proc_;
    bool  owns_ = true;   // array を自分で確保した（adopt なら false）
    int   w_ = 0, h_ = 0;
    bool  rgba16_ = false;
};

#endif // FRAMESTORE_H
