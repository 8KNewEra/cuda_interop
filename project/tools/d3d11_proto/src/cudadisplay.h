#pragma once
// CUDA 側: 全解像度の元画像と、CUDA が書いて Qt Quick が読む画面用テクスチャ 3 枚の輪
//
//   1 コマ: 元画像に模様を描く（--static なら最初だけ）→ 画面の大きさへ縮小して slot のテクスチャへ書く
//           → Qt Quick がそのテクスチャを描く。slot は frame % 3（3 コマ前に描いたものを書き直す）
//
//   CUDA と D3D11 の順番の取り方（--mode）
//     map  : テクスチャを cudaGraphicsD3D11RegisterResource で登録し、毎コマ map → 書く → unmap
//            map は前の D3D11 の読みが終わってから、unmap 後の D3D11 は CUDA の書き込みの後、をドライバが守る
//     fence: テクスチャを NT ハンドルで共有して cudaImportExternalMemory で読み込む（map / unmap しない）
//            順番は共有フェンス 2 本で取る
//              d3dRead_  : D3D11 がコマを描き終えたら Signal。CUDA は slot を書く前に、その slot を最後に読んだ値を待つ
//              cudaWrote_: CUDA が slot を書き終えたら Signal。D3D11 は描く前に、その slot を書いた値を待つ

#include "protooptions.h"
#include "proto_kernels.h"

#include <QSize>
#include <QString>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d11_4.h>
#include <wrl/client.h>
#include <cuda_runtime.h>

class CudaDisplay
{
public:
    static constexpr int kSlots = 3;

    struct Timing
    {
        qint64 frame = -1;
        double genMs = -1;    // 元画像を描く GPU 時間（--static では 0）
        double downMs = -1;   // 縮小して書く GPU 時間
    };

    ~CudaDisplay();
    bool init(ID3D11Device* dev, IDXGIAdapter* adapter, ID3D11Device5* dev5, const ProtoOptions& o, QString* error);
    // 画面用テクスチャを作り直す。呼ぶ前に D3D11 がこれまでのテクスチャを使い終えていること
    bool resize(const QSize& dispPx, QString* error);
    // CUDA の仕事を出す（slot へ書く）。cpuMs = この関数の CPU 時間（map / unmap で待つ時間を含む）
    bool write(qint64 frame, int slot, double* cpuMs);
    // fence のときだけ D3D11 に命令を入れる（map では何もしない）
    void d3dWaitWritten(ID3D11DeviceContext4* ctx, int slot);
    void d3dSignalRead(ID3D11DeviceContext4* ctx, int slot);
    bool takeTiming(Timing& t);   // 終わった分を古い順に 1 つ
    void synchronize();           // CUDA の仕事が全部終わるまで待つ

    ID3D11Texture2D* texture(int slot) const { return slots_[slot].tex.Get(); }
    DXGI_FORMAT      dxgiFormat() const      { return dispFmt_ == proto::DispFormat::RGBA8 ? DXGI_FORMAT_R8G8B8A8_UNORM : DXGI_FORMAT_R16G16B16A16_FLOAT; }
    bool             half() const            { return dispFmt_ == proto::DispFormat::RGBA16F; }
    QSize            size() const            { return size_; }
    int              generation() const      { return generation_; }
    QString          deviceName() const      { return deviceName_; }

private:
    struct Slot
    {
        Microsoft::WRL::ComPtr<ID3D11Texture2D> tex;
        cudaGraphicsResource_t res = nullptr;      // map
        cudaArray_t            mappedArr = nullptr;   // map: 前の map で得た配列（同じならサーフェスを使い回す）
        cudaExternalMemory_t   mem = nullptr;      // fence
        cudaMipmappedArray_t   mip = nullptr;      // fence
        cudaSurfaceObject_t    surf = 0;
        quint64 readValue = 0;      // fence: この slot を最後に読んだコマの d3dRead_ の値
        quint64 writtenValue = 0;   // fence: この slot を書いたときの cudaWrote_ の値
    };
    struct Ev
    {
        cudaEvent_t a = nullptr, b = nullptr, c = nullptr;
        qint64 frame = -1;
        bool   pending = false;
    };

    void releaseSlots();
    bool createSlot(Slot& s, QString* error);
    bool importFence(ID3D11Device5* dev5, Microsoft::WRL::ComPtr<ID3D11Fence>& fence,
                     cudaExternalSemaphore_t& sem, QString* error);
    cudaSurfaceObject_t surfaceFor(cudaArray_t arr);

    ProtoOptions          opt_;
    Microsoft::WRL::ComPtr<ID3D11Device> dev_;
    int                   cudaDev_ = -1;
    QString               deviceName_;
    cudaStream_t          stream_ = nullptr;
    void*                 src_ = nullptr;
    size_t                srcPitch_ = 0;
    proto::SrcFormat      srcFmt_ = proto::SrcFormat::RGBA8;
    proto::DispFormat     dispFmt_ = proto::DispFormat::RGBA8;
    bool                  srcDrawn_ = false;
    Slot                  slots_[kSlots];
    QSize                 size_;
    int                   generation_ = 0;
    static constexpr int  kEv = 6;
    Ev                    ev_[kEv];

    // fence
    Microsoft::WRL::ComPtr<ID3D11Fence> d3dRead_, cudaWrote_;
    cudaExternalSemaphore_t d3dReadSem_ = nullptr, cudaWroteSem_ = nullptr;
    quint64 d3dReadValue_ = 0, cudaWroteValue_ = 0;
};
