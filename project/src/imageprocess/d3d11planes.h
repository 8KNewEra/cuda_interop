#ifndef D3D11PLANES_H
#define D3D11PLANES_H

// ==============================================================
// D3D11Planes: 全解像度の画像（入力・処理後の 2 枚）を D3D11 のテクスチャとして作り、CUDA に取り込む
//   （external memory。D3D11 からは触らないのでフェンスは要らない）。取り込んだ array は FrameStore::adopt に渡す。
//   グラフィックスの API で作ったテクスチャは、cudaMallocArray の array より CUDA の書き込みが速い
//   （GL のテクスチャで 16K 8bit の変換 2.02 → 1.36ms。ドライバがメモリを圧縮して持つためと見ている）。
//   D3D11 でも同じ速さ（16K 8bit で 1.30ms）。ただし BindFlags に RENDER_TARGET が要る（UNORDERED_ACCESS だと 1.76ms）。
//   デバイスは CUDA のデバイスと同じアダプタ（LUID で探す）に自前で作る（表示の swapchain とは別。共有しない）
//   1 辺が 16384（D3D11 のテクスチャの上限）を超える画像は、splitGrid の分け方で 1 枚あたり 2×2 などの面に分けて作る
//   （cuda_kernels/split_image.h。FrameStore::adopt が同じ分け方で束ねる）
// ==============================================================

#include "cuda_kernels/split_image.h"
#include <cuda_runtime.h>
#include <QString>
#include <QtGlobal>

struct ID3D11Device;
struct ID3D11Texture2D;

class D3D11Planes
{
public:
    D3D11Planes() = default;
    ~D3D11Planes() { release(); destroyDevice(); }
    D3D11Planes(const D3D11Planes&) = delete;
    D3D11Planes& operator=(const D3D11Planes&) = delete;

    // w × h・形式（rgba16 = R16G16B16A16_UNORM、そうでなければ R8G8B8A8_UNORM）の 2 枚（それぞれ splitGrid の面の数）を作って取り込む。
    //   bindUav: UNORDERED_ACCESS を付ける（付けないときは RENDER_TARGET。圧縮のかかり方が変わるかを測る用）
    //   hdrIn: 入力だけ R16G16B16A16_FLOAT（HDR 素材。rgba16 = true で呼ぶ）
    //   失敗したら false（理由は error）。何も持たない
    bool create(int cudaDevice, int w, int h, bool rgba16, bool bindUav, QString* error, bool hdrIn = false);
    // 取り込みとテクスチャを放す（呼ぶ側は使っている CUDA の仕事を終え、FrameStore を先に放しておく）。
    //   D3D11 の遅延破棄を進めるため、放したら immediate context を Flush する
    void release();

    // 画像 img（0 = 入力、1 = 処理後）の面ごとの array（並びは splitGrid）
    const cudaArray_t* arrays(int img) const { return arrays_[img]; }

private:
    bool ensureDevice(int cudaDevice, QString* error);
    void destroyDevice();

    struct Plane {
        ID3D11Texture2D*           tex = nullptr;
        cudaExternalMemory_t       mem = nullptr;
        cudaMipmappedArray_t       mip = nullptr;
        cudaArray_t                array = nullptr;   // mip の 0 段目（mip を放せば消える）
    };
    ID3D11Device* dev_ = nullptr;
    int devFor_ = -1;   // dev_ を作った CUDA のデバイス
    Plane planes_[2][kSplitMaxPlanes];
    cudaArray_t arrays_[2][kSplitMaxPlanes] = {};
};

#endif // D3D11PLANES_H
