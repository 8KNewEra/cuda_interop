#include "src/qmlui/engine/waveformitem.h"
#include "src/qmlui/engine/videoengine.h"

#include <QQuickWindow>
#include <QSGSimpleTextureNode>
#include <QTimer>

WaveformItem::WaveformItem(QQuickItem* parent)
    : QQuickItem(parent)
{
    setFlag(ItemHasContents, true);
    if (VideoEngine* eng = VideoEngine::instance()) {
        // 描き直すきっかけは HistogramItem と同じ（表のコマが入れ替わったら）
        connect(eng, &VideoEngine::frameReady,       this, [this, eng] { if (!eng->waitingRelease()) update(); });
        connect(eng, &VideoEngine::presentRequested, this, [this] { update(); });
        connect(eng, &VideoEngine::backFreed, this, [this, eng] {
            if (eng->frontWaveSeq() != 0 && eng->frontWaveSeq() != key_) update();
        }, Qt::QueuedConnection);
    }
}

void WaveformItem::geometryChange(const QRectF& newGeometry, const QRectF& oldGeometry)
{
    QQuickItem::geometryChange(newGeometry, oldGeometry);
    update();
}

void WaveformItem::itemChange(ItemChange change, const ItemChangeData& value)
{
    QQuickItem::itemChange(change, value);
    if (change == ItemVisibleHasChanged && value.boolValue) update();
}

QSGNode* WaveformItem::updatePaintNode(QSGNode* oldNode, UpdatePaintNodeData*)
{
    VideoEngine* eng = VideoEngine::instance();
    auto* node = static_cast<QSGSimpleTextureNode*>(oldNode);
    quint64 key = 0;
    const bool have = eng && window() && width() > 0 && height() > 0 && eng->frontWaveform(img_, key);
    // 表のコマはまだ読み出し中: 少し後に見直す（新しいコマが来なくても追いつく）
    if (eng && eng->frontWavePending()) QTimer::singleShot(2, this, [this] { update(); });
    if (!have || img_.isNull()) {
        if (eng && eng->frontWavePending()) return oldNode;
        delete oldNode;
        key_ = 0;
        return nullptr;
    }
    if (!node || key != key_) {
        QSGTexture* t = window()->createTextureFromImage(img_, QQuickWindow::TextureHasAlphaChannel);
        if (!t) return oldNode;
        if (!node) {
            node = new QSGSimpleTextureNode;
            node->setOwnsTexture(true);
            node->setFiltering(QSGTexture::Linear);
        }
        node->setTexture(t);   // 前のテクスチャは node が消す
        node->markDirty(QSGNode::DirtyMaterial);
        key_ = key;
    }
    node->setRect(0, 0, width(), height());
    return node;
}
