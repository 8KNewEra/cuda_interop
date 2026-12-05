#ifndef DISPLAYTEXTURE_H
#define DISPLAYTEXTURE_H

// ==============================================================
// DisplayTexture（Windows のみ）: 表示の組の 1 枚。swapchain と同じ D3D11 のデバイスに作ったテクスチャ
//   （R16G16B16A16_FLOAT。Qt Quick が読む）を CUDA に取り込み（external memory）、書く surface を作ったまま持つ。
//   値として持ち回す（VideoEngine の Slot）。作る・消すは明示（create / release）。
//   書く・読むの順番は D3D11FrameSync の 2 本のフェンス（engine が書き終えた・描画が読み終えた）で決める
// ==============================================================

#include <cuda_runtime.h>
#include <QSize>
#include <QString>

struct ID3D11Device;
struct ID3D11Texture2D;

struct DisplayTexture
{
    ID3D11Texture2D*     tex  = nullptr;   // 参照を 1 つ持つ（Qt Quick が包むときは SRV が別に参照を持つ）
    cudaExternalMemory_t mem  = nullptr;
    cudaMipmappedArray_t mip  = nullptr;
    cudaSurfaceObject_t  surf = 0;         // CUDA が書く（表示用の縮小と表示ツール。display_view.cu）
    QSize                size;
    quint64              id = 0;           // 作るたびに違う番号（消して作り直した組が同じアドレスでも、包み直しが要ると分かる）

    bool valid() const { return tex != nullptr; }
    // dev に size の大きさで作って取り込む（表示用 GPU の CUDA がカレントで）。失敗したら何も持たず false と理由
    bool create(ID3D11Device* dev, const QSize& size, QString* why);
    // 放す。呼ぶ側は、このテクスチャを書いている CUDA の仕事を終えておく（描画が読んでいる途中でも、
    //   D3D11 は GPU が使い終えるまで実体を残す）
    void release();

    static qint64 bytes(const QSize& s) { return qint64(s.width()) * s.height() * 8; }   // RGBA16F
};

#endif // DISPLAYTEXTURE_H
