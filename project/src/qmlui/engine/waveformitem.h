#ifndef WAVEFORMITEM_H
#define WAVEFORMITEM_H

// ==============================================================
// WaveformItem（波形モニターの線。qml/panels/WaveformPanel.qml の中身）
//   表のコマの線の画像（VideoEngine::frontWaveform）を貼るだけ。目盛りと文字は QML
// ==============================================================

#include <QImage>
#include <QQuickItem>

class WaveformItem : public QQuickItem
{
    Q_OBJECT

public:
    explicit WaveformItem(QQuickItem* parent = nullptr);

protected:
    QSGNode* updatePaintNode(QSGNode* oldNode, UpdatePaintNodeData*) override;
    void geometryChange(const QRectF& newGeometry, const QRectF& oldGeometry) override;
    void itemChange(ItemChange change, const ItemChangeData& value) override;

private:
    QImage  img_;        // 描いた画像（テクスチャの元。窓が変わったら作り直す）
    quint64 key_ = 0;    // 描いたコマ（frontWaveform の key）
};

#endif // WAVEFORMITEM_H
