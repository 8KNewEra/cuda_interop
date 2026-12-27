#ifndef VIDEOITEM_H
#define VIDEOITEM_H

// ==============================================================
// VideoItem / HistogramItem: engine の「表」の組をシーングラフへ載せる。updatePaintNode の最初に syncFront で表を入れ替える。
//   VideoItem: 組のテクスチャ（D3D11 の RGBA16F。表示の大きさ。engine が映す範囲だけを縮小・拡大して作ってある）を
//     QRhiTexture で包んで貼る（QSGD3D11Texture::fromNative は RGBA8 としてしか包めない）。
//     映す範囲（ズーム／パン）は setView で engine に伝え、次に描くコマから使われる。それまでは表のコマが映している
//     範囲から読み替えて貼る（重なる所だけ）。ズーム／パン: ドラッグ = 移動、ホイール = 拡大縮小、ダブルクリック = 等倍
//     見回す形式の素材（sphere）は item 全体に映し、ドラッグ = 見る向き、ホイール = 画角、ダブルクリック = 正面に戻す
//   HistogramItem: 表のコマのヒストグラム（全解像度から集計した度数）からグリッドと RGB の線を描く（シーングラフの三角形）。
//     表を入れ替えるのは VideoItem だけ（入れ替えたのに映像の item が包み直さないと、空きに回った組を貼り続ける）
// ==============================================================

#include <QQuickItem>
#include <QRectF>
#include <QSize>
#include <QPointF>
#include "cuda_kernels/vr_view.h"   // VrLook

class QSGImageNode;

class VideoItem : public QQuickItem
{
    Q_OBJECT
    Q_PROPERTY(bool   hasVideo    READ hasVideo    NOTIFY frameChanged)
    Q_PROPERTY(QSize  sourceSize  READ sourceSize  NOTIFY frameChanged)
    Q_PROPERTY(double zoom        READ zoom        NOTIFY viewChanged)
    Q_PROPERTY(QRectF videoRect   READ videoRect   NOTIFY viewChanged)  // 表示枠（item 座標。端は画面の物理画素の格子の上）
    Q_PROPERTY(QRectF viewRect    READ viewRect    NOTIFY viewChanged)  // 表示中の範囲（元画像に対する 0..1）
    Q_PROPERTY(bool   interactive READ interactive WRITE setInteractive NOTIFY interactiveChanged)

public:
    explicit VideoItem(QQuickItem* parent = nullptr);

    bool   hasVideo() const;
    QSize  sourceSize() const;
    double zoom() const { return zoomFactor; }
    QRectF videoRect() const;
    QRectF viewRect() const;
    bool   interactive() const { return interactive_; }
    void   setInteractive(bool on);

    void resetZoom();

signals:
    void frameChanged();
    void viewChanged();
    void interactiveChanged();

protected:
    QSGNode* updatePaintNode(QSGNode* oldNode, UpdatePaintNodeData*) override;
    void geometryChange(const QRectF& newGeometry, const QRectF& oldGeometry) override;
    void itemChange(ItemChange change, const ItemChangeData& value) override;

    void wheelEvent(QWheelEvent* event) override;
    void mousePressEvent(QMouseEvent* event) override;
    void mouseMoveEvent(QMouseEvent* event) override;
    void mouseReleaseEvent(QMouseEvent* event) override;
    void mouseDoubleClickEvent(QMouseEvent* event) override;

private:
    void onFrameReady();
    bool   sphere() const;             // 見回す形式（360° / 180°・魚眼など）として映している
    void   onVrChanged(bool keepLook);
    void   lookChanged();              // look_ を変えた後: engine へ渡して描き直す
    QRectF wholeRect() const;          // item 全体（物理画素に合わせたもの）
    void   paintSphere(QSGImageNode* node, bool fresh);   // 見回す形式の絵を貼る（見る向きが変わった分をかけ直す）
    void onTurnChanged(int from);      // 向きが変わった: 見ていた所を真ん中に保つ
    QRectF fitRect(const QSize& s) const;   // s の映像を収める表示枠（videoRect）
    double zoomMax() const;
    void   clampView();
    void   visibleSrcRect(double& sx, double& sy, double& sw, double& sh) const;
    QPointF itemToDisplayUV(const QPointF& pos) const;
    void   pushView();             // 映す範囲と画面の画素数を engine へ（setView）
    QRectF snapToPixels(const QRectF& r) const;   // 左上と大きさを画面の物理画素の整数に丸める（item 座標のまま返す）

    // ズーム（viewCx/viewCy は元画像座標の表示中心、左上原点）
    double zoomFactor = 1.0;
    double viewCx = 0.0;
    double viewCy = 0.0;
    VrLook look_;               // 見回す形式で見ている向きと画角
    bool   panning = false;
    Qt::MouseButton panButton = Qt::NoButton;
    QPointF panLastPos;
    bool interactive_ = true;

    QSize  lastSize_;           // 解像度が変わったらズームを戻す

    // レンダースレッド側（PresentHost が GUI スレッドで描く）。包んだ組のテクスチャ（DisplayTexture::id。0 = 無し）
    quint64      texId_ = 0;
};

class HistogramItem : public QQuickItem
{
    Q_OBJECT
    Q_PROPERTY(bool valid READ valid NOTIFY changed)

public:
    explicit HistogramItem(QQuickItem* parent = nullptr);
    bool valid() const;

signals:
    void changed();

protected:
    QSGNode* updatePaintNode(QSGNode* oldNode, UpdatePaintNodeData*) override;
    void geometryChange(const QRectF& newGeometry, const QRectF& oldGeometry) override;
    void itemChange(ItemChange change, const ItemChangeData& value) override;

private:
    quint64 key_ = 0;            // 描いたコマ（VideoEngine::frontHistogram の key）
    QSizeF  drawnSize_;          // 描いたときの大きさ・倍率（変わったら描き直す）
    qreal   drawnDpr_ = 0;
};

#endif // VIDEOITEM_H
