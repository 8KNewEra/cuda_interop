#ifndef GPUPROCPOOL_H
#define GPUPROCPOOL_H

// ==============================================================
// GPU ごとの処理パスの作業場所（3-3。docs/IMG_PROCESS_CORE.md 5.6）
//   CUDA_ImageProcess の処理パスの状態（パスの間のバッファ・トーンカーブの表）は確保した GPU のものなので、
//   GPU ごとに 1 つずつ持つ。バッファは処理を初めてかけたときに作る（VRAM は使うまで取らない）。
//   1 つのスレッドから使う（表示用 GPU の分は GUI スレッドの VideoEngine。別の GPU の分はそれを処理するスレッドが別に持つ）
// ==============================================================

#include "src/imageprocess/cuda_imageprocess.h"

#include <QtGlobal>
#include <map>
#include <memory>

class GpuProcPool
{
public:
    GpuProcPool() = default;
    ~GpuProcPool() { releaseAll(); }
    GpuProcPool(const GpuProcPool&) = delete;
    GpuProcPool& operator=(const GpuProcPool&) = delete;

    // dev の処理パス（無ければ作る）。呼ぶ側は dev を current にしてから使う
    CUDA_ImageProcess& at(int dev);
    // パスの間のバッファのバイト数（dev < 0 は全 GPU の合計）
    qint64 bufBytes(int dev = -1) const;
    // 全 GPU のバッファ・トーンカーブの表を放す（その GPU を current にして放し、元の GPU に戻す）。
    //   呼ぶ側は各 GPU でそれらを使う仕事を終えておく
    void releaseAll();

private:
    std::map<int, std::unique_ptr<CUDA_ImageProcess>> procs_;
};

#endif // GPUPROCPOOL_H
