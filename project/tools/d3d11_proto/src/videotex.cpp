#include "videotex.h"

#include <QQuickWindow>
#include <QSGSimpleTextureNode>
#include <QSGTexture>
#include <QDebug>
#include <rhi/qrhi.h>
#include <cmath>

namespace {
// D3D11 のテクスチャを包んだ QRhiTexture を、そのまま QSGTexture として見せる（中身は CUDA が書く）
class WrappedTexture : public QSGTexture
{
public:
    explicit WrappedTexture(QRhiTexture* t) : t_(t) {}
    ~WrappedTexture() override { t_->deleteLater(); }   // 包みだけ消える（D3D11 のテクスチャは持ち主が消す）

    qint64       comparisonKey() const override   { return qint64(t_); }
    QRhiTexture* rhiTexture() const override      { return t_; }
    QSize        textureSize() const override     { return t_->pixelSize(); }
    bool         hasAlphaChannel() const override { return false; }
    bool         hasMipmaps() const override      { return false; }

private:
    QRhiTexture* t_;
};
} // namespace

VideoTex::VideoTex(QQuickItem* parent) : QQuickItem(parent)
{
    setFlag(ItemHasContents, true);
}

VideoTex::~VideoTex()
{
    dropWrapped();   // 試作は 1 スレッドで描くので、ここ（GUI スレッド）で消してよい
}

void VideoTex::dropWrapped()
{
    qDeleteAll(wrapped_);
    wrapped_.clear();
}

void VideoTex::setTextures(const QVector<void*>& textures, const QSize& px, bool half, int generation)
{
    textures_ = textures;
    px_ = px;
    half_ = half;
    generation_ = generation;
    update();
}

void VideoTex::setSlot(int slot)
{
    slot_ = slot;
    update();
}

QSGNode* VideoTex::updatePaintNode(QSGNode* old, UpdatePaintNodeData*)
{
    auto* node = static_cast<QSGSimpleTextureNode*>(old);
    if (textures_.isEmpty() || slot_ < 0 || slot_ >= textures_.size() || !window() || !window()->rhi()) {
        delete node;
        return nullptr;
    }

    // テクスチャを作り直したとき: 新しい包みを先に作り、ノードを新しい方へ付け替えてから古い包みを消す
    //   （QSGSimpleTextureNode::setTexture は null を受け付けない。null を渡すと大きさを読みに行って落ちる）
    QVector<QSGTexture*> retired;
    if (builtGeneration_ != generation_) {
        QRhi* rhi = window()->rhi();
        const QRhiTexture::Format fmt = half_ ? QRhiTexture::RGBA16F : QRhiTexture::RGBA8;
        QVector<QSGTexture*> fresh;
        for (void* t : std::as_const(textures_)) {
            QRhiTexture* rt = rhi->newTexture(fmt, px_, 1, {});
            if (!rt->createFrom({ quint64(t), 0 })) {
                qWarning() << "[VideoTex] QRhiTexture::createFrom failed";
                delete rt;
                qDeleteAll(fresh);
                delete node;      // ノードを先に消す（古い包みを指したまま残さない）
                dropWrapped();
                builtGeneration_ = generation_;
                return nullptr;
            }
            fresh.push_back(new WrappedTexture(rt));
        }
        retired.swap(wrapped_);
        wrapped_ = fresh;
        builtGeneration_ = generation_;
    }

    if (slot_ >= wrapped_.size()) {   // 前に包むのに失敗したまま
        delete node;
        qDeleteAll(retired);
        return nullptr;
    }
    if (!node) {
        node = new QSGSimpleTextureNode;
        node->setOwnsTexture(false);
        node->setFiltering(QSGTexture::Nearest);   // 1:1 で出すので補間しない
    }
    node->setTexture(wrapped_[slot_]);
    qDeleteAll(retired);   // ノードはもう新しい包みを指している
    // テクスチャは画面のピクセルの大きさ。置く位置を整数ピクセルにそろえてから論理座標へ直す（1:1 がずれない）
    const qreal dpr = window()->effectiveDevicePixelRatio();
    const QRectF b = boundingRect();
    const qreal ox = std::floor((b.width() * dpr - px_.width()) / 2) / dpr;
    const qreal oy = std::floor((b.height() * dpr - px_.height()) / 2) / dpr;
    node->setRect(QRectF(b.x() + ox, b.y() + oy, px_.width() / dpr, px_.height() / dpr));
    node->markDirty(QSGNode::DirtyMaterial);
    return node;
}
