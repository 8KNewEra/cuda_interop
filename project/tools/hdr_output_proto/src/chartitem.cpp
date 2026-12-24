#include "chartitem.h"

#include <QDebug>
#include <QQuickWindow>
#include <QSGSimpleTextureNode>
#include <QSGTexture>
#include <rhi/qrhi.h>

namespace {
class WrappedTexture : public QSGTexture
{
public:
    explicit WrappedTexture(QRhiTexture* t) : t_(t) {}
    ~WrappedTexture() override { t_->deleteLater(); }   // 包みだけ消える
    qint64       comparisonKey() const override   { return qint64(t_); }
    QRhiTexture* rhiTexture() const override      { return t_; }
    QSize        textureSize() const override     { return t_->pixelSize(); }
    bool         hasAlphaChannel() const override { return false; }
    bool         hasMipmaps() const override      { return false; }

private:
    QRhiTexture* t_;
};
} // namespace

ChartItem::ChartItem(QQuickItem* parent) : QQuickItem(parent)
{
    setFlag(ItemHasContents, true);
}

void ChartItem::setTexture(ID3D11Texture2D* t, const QSize& px)
{
    tex_ = t;
    px_ = px;
    update();
}

QSGNode* ChartItem::updatePaintNode(QSGNode* old, UpdatePaintNodeData*)
{
    auto* node = static_cast<QSGSimpleTextureNode*>(old);
    if (!node) {
        if (!tex_ || !window() || !window()->rhi()) return nullptr;
        QRhiTexture* rt = window()->rhi()->newTexture(QRhiTexture::RGBA16F, px_, 1, {});
        if (!rt->createFrom({ quint64(tex_), 0 })) {
            qWarning() << "[ChartItem] QRhiTexture::createFrom failed";
            delete rt;
            return nullptr;
        }
        node = new QSGSimpleTextureNode;
        node->setOwnsTexture(true);
        node->setFiltering(QSGTexture::Nearest);   // 色見本の境目で混ぜない
        node->setTexture(new WrappedTexture(rt));
    }
    node->setRect(boundingRect());
    return node;
}
