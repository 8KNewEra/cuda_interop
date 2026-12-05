#pragma once
// QML の映像: CUDA が書いた D3D11 のテクスチャをそのまま（1:1、真ん中に）描く
//   ・テクスチャ 3 枚それぞれを QRhiTexture（createFrom = 作らずに包むだけ）にして QSGTexture で持つ
//     （QSGD3D11Texture::fromNative は RGBA8 としてしか包めないので、RGBA16F も扱えるよう自分で包む）
//   ・毎コマ setSlot で描く 1 枚を選ぶ。テクスチャを作り直したら setTextures で世代ごと差し替える

#include <QQuickItem>
#include <QSize>
#include <QVector>

class QSGTexture;

class VideoTex : public QQuickItem
{
    Q_OBJECT
public:
    explicit VideoTex(QQuickItem* parent = nullptr);
    ~VideoTex() override;

    // D3D11 のテクスチャ（ID3D11Texture2D*）。half = RGBA16F（違えば RGBA8）
    void setTextures(const QVector<void*>& textures, const QSize& px, bool half, int generation);
    void setSlot(int slot);

protected:
    QSGNode* updatePaintNode(QSGNode* old, UpdatePaintNodeData*) override;

private:
    void dropWrapped();

    QVector<void*>       textures_;
    QSize                px_;
    bool                 half_ = false;
    int                  generation_ = 0;
    int                  builtGeneration_ = -1;
    int                  slot_ = -1;
    QVector<QSGTexture*> wrapped_;
};
