#ifndef CHARTITEM_H
#define CHARTITEM_H

#include <QQuickItem>

struct ID3D11Texture2D;

// D3D11 の RGBA16F テクスチャを、値を変えずに QML の中へ描く（本体の VideoItem と同じやり方）
class ChartItem : public QQuickItem
{
    Q_OBJECT
public:
    explicit ChartItem(QQuickItem* parent = nullptr);
    void setTexture(ID3D11Texture2D* t, const QSize& px);   // 1 回だけ呼ぶ。中身の書き換えは持ち主が行う

protected:
    QSGNode* updatePaintNode(QSGNode* old, UpdatePaintNodeData*) override;

private:
    ID3D11Texture2D* tex_ = nullptr;
    QSize px_;
};

#endif // CHARTITEM_H
