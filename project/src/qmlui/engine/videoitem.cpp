#include "src/qmlui/engine/videoitem.h"
#include "src/qmlui/engine/videoengine.h"

#include <QQuickWindow>
#include <QSGImageNode>
#include <QSGTexture>
#include <QSGGeometryNode>
#include <QSGVertexColorMaterial>
#include <QSGTextureMaterial>
#include <QTimer>
#include <QDebug>
#include <rhi/qrhi.h>
#include <QWheelEvent>
#include <QMouseEvent>
#include <algorithm>
#include <cmath>
#include <vector>

namespace {
// 組のテクスチャ（D3D11 の RGBA16F）を包んだ QRhiTexture を、そのまま QSGTexture として見せる（中身は engine の CUDA が書く）
class WrappedTexture : public QSGTexture
{
public:
    explicit WrappedTexture(QRhiTexture* t) : t_(t) {}
    ~WrappedTexture() override { t_->deleteLater(); }   // 包みだけ消える（D3D11 のテクスチャは engine が消す）

    qint64       comparisonKey() const override   { return qint64(t_); }
    QRhiTexture* rhiTexture() const override      { return t_; }
    QSize        textureSize() const override     { return t_->pixelSize(); }
    bool         hasAlphaChannel() const override { return false; }
    bool         hasMipmaps() const override      { return false; }

private:
    QRhiTexture* t_;
};

// D3D11 のテクスチャを包む（作らずに包むだけ）。失敗したら nullptr
QSGTexture* wrapD3D11(QQuickWindow* w, void* tex, const QSize& size)
{
    QRhi* rhi = w ? w->rhi() : nullptr;
    if (!rhi || !tex) return nullptr;
    QRhiTexture* rt = rhi->newTexture(QRhiTexture::RGBA16F, size, 1, {});
    if (!rt->createFrom({ quint64(reinterpret_cast<quintptr>(tex)), 0 })) {
        qWarning() << "[VideoItem] 組のテクスチャを包めない（QRhiTexture::createFrom）";
        delete rt;
        return nullptr;
    }
    return new WrappedTexture(rt);
}
} // namespace

// ==============================================================
// VideoItem
// ==============================================================
VideoItem::VideoItem(QQuickItem* parent)
    : QQuickItem(parent)
{
    setFlag(ItemHasContents, true);
    setAcceptedMouseButtons(Qt::LeftButton | Qt::MiddleButton);

    if (VideoEngine* eng = VideoEngine::instance()) {
        connect(eng, &VideoEngine::frameReady, this, &VideoItem::onFrameReady);
        connect(eng, &VideoEngine::turnChanged, this, &VideoItem::onTurnChanged);
        connect(eng, &VideoEngine::vrChanged, this, &VideoItem::onVrChanged);
        // 出してよい時刻を待つコマ（表示のペース）: sync で syncFront を呼ばせるため、描き直し対象にする
        connect(eng, &VideoEngine::presentRequested, this, [this] { update(); });
    }
}

bool VideoItem::hasVideo() const
{
    VideoEngine* eng = VideoEngine::instance();
    return eng && eng->hasFrame();
}

QSize VideoItem::sourceSize() const
{
    VideoEngine* eng = VideoEngine::instance();
    return eng ? eng->displaySize() : QSize();
}

void VideoItem::setInteractive(bool on)
{
    if (interactive_ == on) return;
    interactive_ = on;
    if (!on && panning) {
        panning = false;
        panButton = Qt::NoButton;
        unsetCursor();
    }
    emit interactiveChanged();
}

void VideoItem::onFrameReady()
{
    const QSize s = sourceSize();
    if (s != lastSize_) {
        lastSize_ = s;
        resetZoom();            // 解像度が変わったら等倍へ
    }
    emit frameChanged();
    // 出してよい時刻を待つコマ（表示のペース）は今は描き直さない（sync しても入れ替えない。余分な描画と Present が増えるだけ）。
    //   時刻になったら engine が presentRequested で描き直させる
    VideoEngine* eng = VideoEngine::instance();
    if (!eng || !eng->waitingRelease()) update();
}

bool VideoItem::sphere() const
{
    VideoEngine* eng = VideoEngine::instance();
    return eng && eng->vr().sphere();
}

void VideoItem::onVrChanged(bool keepLook)
{
    lastSize_ = sourceSize();
    if (!keepLook) {
        resetZoom();
    } else {
        pushView();
        update();
    }
    emit frameChanged();    // sourceSize
    emit viewChanged();
}

void VideoItem::onTurnChanged(int from)
{
    VideoEngine* eng = VideoEngine::instance();
    const QSize src = eng ? eng->sourceSize() : QSize();
    lastSize_ = sourceSize();
    if (src.isEmpty()) return;
    // 見ていた所: 前の向きの位置 → 元画像 → 今の向きの位置
    const int to = eng->turn();
    float sx, sy;
    turnToSource(from, float(src.width()), float(src.height()), float(viewCx), float(viewCy), sx, sy);
    if (to & kTurnFlipX) sx = float(src.width())  - sx;
    if (to & kTurnFlipY) sy = float(src.height()) - sy;
    viewCx = (to & kTurnSwap) ? sy : sx;
    viewCy = (to & kTurnSwap) ? sx : sy;
    clampView();
    emit frameChanged();    // sourceSize
    emit viewChanged();
    pushView();
    update();
}

// 表示枠（アスペクト比を保って中央寄せ）。端は画面の物理画素の格子に合わせる（snapToPixels）
QRectF VideoItem::videoRect() const
{
    if (sphere() && width() > 0 && height() > 0 && !sourceSize().isEmpty()) return snapToPixels(QRectF(0, 0, width(), height()));
    return fitRect(sourceSize());
}

QRectF VideoItem::fitRect(const QSize& s) const
{
    if (s.width() <= 0 || s.height() <= 0 || width() <= 0 || height() <= 0)
        return QRectF();

    const double srcAspect = double(s.width()) / s.height();
    const double dstAspect = width() / height();
    if (srcAspect > dstAspect) {
        const double h = width() / srcAspect;
        return snapToPixels(QRectF(0, (height() - h) * 0.5, width(), h));
    }
    const double w = height() * srcAspect;
    return snapToPixels(QRectF((width() - w) * 0.5, 0, w, height()));
}

// 左上と大きさを、ウィンドウの物理画素の整数に丸める（item の位置の小数も含めて。返すのは item 座標）。
//   engine は表示枠の物理画素の大きさで組のテクスチャを書き、updatePaintNode はそれを Nearest で 1:1 に貼る。
//   端が物理画素の途中だと、画面の画素の中心がテクスチャの画素の境目にかかり、同じ列（行）を 2 回拾う所が縦（横）の
//   線になる（画像処理のパネルを開くと左端が 0.5px の位置に来て出た）。大きさが 0.5px ずれると Linear になり全体が
//   半画素ぼける（パネルを閉じたとき）。丸めればどちらも起きない（アスペクト比の誤差は 0.5px 以内）
QRectF VideoItem::snapToPixels(const QRectF& r) const
{
    const qreal dpr = window() ? window()->effectiveDevicePixelRatio() : 0.0;
    if (dpr <= 0 || r.isEmpty()) return r;
    const QPointF o = mapToScene(QPointF(0, 0)) * dpr;   // item の左上（物理画素。小数のこともある: 論理 13 × 1.5 = 19.5）
    const double x = std::round(o.x() + r.x() * dpr) - o.x();
    const double y = std::round(o.y() + r.y() * dpr) - o.y();
    const double w = std::max(1.0, std::round(r.width()  * dpr));
    const double h = std::max(1.0, std::round(r.height() * dpr));
    return QRectF(x / dpr, y / dpr, w / dpr, h / dpr);
}

QRectF VideoItem::viewRect() const
{
    const QSize s = sourceSize();
    if (s.width() <= 0 || s.height() <= 0) return QRectF(0, 0, 1, 1);
    double sx, sy, sw, sh;
    visibleSrcRect(sx, sy, sw, sh);
    return QRectF(sx / s.width(), sy / s.height(), sw / s.width(), sh / s.height());
}

double VideoItem::zoomMax() const
{
    const QSize s = sourceSize();
    if (s.width() <= 0 || s.height() <= 0) return 1.0;
    // 最大倍率: 1 画素が画面上で 32px になるまで（スポイトで画素を狙えるように）
    const QRectF vr = videoRect();
    const double fit = vr.width() > 0 ? vr.width() / s.width() : 1.0;   // 等倍表示での 1 画素の大きさ
    const double byPixel = 32.0 / std::max(1e-6, fit);
    const double legacy  = std::min(s.width() / 320.0, s.height() / 240.0);
    return std::max(1.0, std::max(byPixel, legacy));
}

void VideoItem::resetZoom()
{
    const QSize s = sourceSize();
    zoomFactor = 1.0;
    look_ = VrLook();
    viewCx = s.width()  * 0.5;
    viewCy = s.height() * 0.5;
    panning = false;
    panButton = Qt::NoButton;
    unsetCursor();
    emit viewChanged();
    pushView();
    update();
}

void VideoItem::clampView()
{
    const QSize s = sourceSize();
    zoomFactor = std::clamp(zoomFactor, 1.0, zoomMax());
    const double sw = s.width()  / zoomFactor;
    const double sh = s.height() / zoomFactor;
    viewCx = std::clamp(viewCx, sw * 0.5, s.width()  - sw * 0.5);
    viewCy = std::clamp(viewCy, sh * 0.5, s.height() - sh * 0.5);
}

void VideoItem::visibleSrcRect(double& sx, double& sy, double& sw, double& sh) const
{
    const QSize s = sourceSize();
    if (zoomFactor <= 1.0 || s.width() <= 0 || s.height() <= 0) {
        sx = 0; sy = 0; sw = s.width(); sh = s.height();
        return;
    }
    sw = s.width()  / zoomFactor;
    sh = s.height() / zoomFactor;
    sx = viewCx - sw * 0.5;
    sy = viewCy - sh * 0.5;
}

QPointF VideoItem::itemToDisplayUV(const QPointF& pos) const
{
    const QRectF r = videoRect();
    if (r.width() <= 0 || r.height() <= 0) return QPointF(0.5, 0.5);
    return QPointF(std::clamp((pos.x() - r.left()) / r.width(),  0.0, 1.0),
                   std::clamp((pos.y() - r.top())  / r.height(), 0.0, 1.0));
}

// 映す範囲（元画像の画素）と、それを出す画面の画素数を engine へ。engine は次に描くコマからこの範囲・大きさで作る
//   （新しいコマが来なければ今のコマを描き直す）。何回呼んでもよい（同じなら何もしない）
void VideoItem::pushView()
{
    VideoEngine* eng = VideoEngine::instance();
    const QRectF dst = videoRect();
    if (!eng || !window() || dst.isEmpty() || sourceSize().isEmpty()) return;
    const qreal dpr = window()->effectiveDevicePixelRatio();
    double sx, sy, sw, sh;
    visibleSrcRect(sx, sy, sw, sh);
    eng->setView(QRectF(sx, sy, sw, sh), QSize(std::max(1, qRound(dst.width() * dpr)), std::max(1, qRound(dst.height() * dpr))), look_);
}

// 表示枠は窓の倍率と item の画面上の位置でも変わる（物理画素に合わせるため）。QML の重ね物（タイルの線など）も描き直させる
void VideoItem::itemChange(ItemChange change, const ItemChangeData& value)
{
    QQuickItem::itemChange(change, value);
    if (change == ItemDevicePixelRatioHasChanged || change == ItemSceneChange) {
        emit viewChanged();
        update();
    }
}

void VideoItem::geometryChange(const QRectF& newGeometry, const QRectF& oldGeometry)
{
    QQuickItem::geometryChange(newGeometry, oldGeometry);
    emit viewChanged();
    pushView();
    update();
}

void VideoItem::wheelEvent(QWheelEvent* event)
{
    if (!interactive_ || !hasVideo()) { event->ignore(); return; }

    const int delta = event->angleDelta().y();
    if (delta == 0) { event->accept(); return; }

    if (sphere()) {   // 画角（3 ノッチで √2 倍）
        look_.fov = std::clamp(float(look_.fov * std::pow(2.0, -delta / 720.0)), kVrFovMin, kVrFovMax);
        event->accept();
        pushView();
        VideoEngine::instance()->requestLookDraw();
        update();
        return;
    }

    // カーソル下の画像位置を固定して拡大縮小
    const QPointF uv = itemToDisplayUV(event->position());
    double sx, sy, sw, sh;
    visibleSrcRect(sx, sy, sw, sh);
    const double imgX = sx + uv.x() * sw;
    const double imgY = sy + uv.y() * sh;

    const QSize s = sourceSize();
    zoomFactor = std::clamp(zoomFactor * std::pow(2.0, delta / 360.0), 1.0, zoomMax()); // 3ノッチで2倍
    const double nsw = s.width()  / zoomFactor;
    const double nsh = s.height() / zoomFactor;
    viewCx = imgX + (0.5 - uv.x()) * nsw;
    viewCy = imgY + (0.5 - uv.y()) * nsh;
    clampView();

    event->accept();
    emit viewChanged();
    pushView();
    update();
}

void VideoItem::mousePressEvent(QMouseEvent* event)
{
    const bool panBtn = (event->button() == Qt::LeftButton || event->button() == Qt::MiddleButton);
    if (interactive_ && panBtn && !panning && hasVideo() && (zoomFactor > 1.0001 || sphere())) {
        panning = true;
        panButton = event->button();
        panLastPos = event->position();
        setCursor(Qt::ClosedHandCursor);
        event->accept();
        return;
    }
    // ダブルクリックを受けるため左ボタンも受け取る
    event->setAccepted(event->button() == Qt::LeftButton);
}

void VideoItem::mouseMoveEvent(QMouseEvent* event)
{
    if (!panning) { event->ignore(); return; }

    const QRectF r = videoRect();
    const QPointF d = event->position() - panLastPos;
    if (r.width() > 0 && r.height() > 0 && sphere()) {
        // 画面の真ん中の絵がカーソルに付いてくる角度（1px = 1 / 焦点距離 ラジアン）
        const VideoEngine* eng = VideoEngine::instance();
        const double rad = 3.14159265358979 / 180.0, perPx = std::tan(look_.fov * 0.5 * rad) / (r.height() * 0.5) / rad;
        look_.yaw   -= float(d.x() * perPx);
        look_.pitch  = std::clamp(float(look_.pitch + d.y() * perPx), -90.0f, 90.0f);
        if (eng->vr().lonSpan < 2.0f * kVrPi - 1e-3f) {   // 一周していない素材: 絵の端まで
            const float left = eng->vr().lonLeft / float(rad), right = left + eng->vr().lonSpan / float(rad);
            look_.yaw = std::clamp(look_.yaw, left, right);
        } else {
            look_.yaw = std::remainder(look_.yaw, 360.0f);
        }
        pushView();
        VideoEngine::instance()->requestLookDraw();
        update();
    } else if (r.width() > 0 && r.height() > 0) {
        double sx, sy, sw, sh;
        visibleSrcRect(sx, sy, sw, sh);
        viewCx -= d.x() * (sw / r.width());
        viewCy -= d.y() * (sh / r.height());
        clampView();
        emit viewChanged();
        pushView();
        update();
    }
    panLastPos = event->position();
    event->accept();
}

void VideoItem::mouseReleaseEvent(QMouseEvent* event)
{
    if (panning && event->button() == panButton) {
        panning = false;
        panButton = Qt::NoButton;
        unsetCursor();
        event->accept();
        return;
    }
    event->ignore();
}

void VideoItem::mouseDoubleClickEvent(QMouseEvent* event)
{
    if (event->button() == Qt::LeftButton && (zoomFactor > 1.0001 || (sphere() && !(look_ == VrLook())))) {
        resetZoom();
        event->accept();
        return;
    }
    event->ignore();
}

namespace {
// かけ直した絵を貼る格子（画像のノードの子。かけ直している間だけ持つ）
constexpr int kWarpCols = 64, kWarpRows = 36;
QSGGeometryNode* warpNode(QSGImageNode* image)
{
    if (image->firstChild()) return static_cast<QSGGeometryNode*>(image->firstChild());
    auto* n = new QSGGeometryNode;
    auto* g = new QSGGeometry(QSGGeometry::defaultAttributes_TexturedPoint2D(), 0, 0);
    g->setDrawingMode(QSGGeometry::DrawTriangles);
    n->setGeometry(g);
    auto* m = new QSGOpaqueTextureMaterial;
    m->setFiltering(QSGTexture::Linear);
    n->setMaterial(m);
    n->setFlags(QSGNode::OwnsGeometry | QSGNode::OwnsMaterial);
    image->appendChildNode(n);
    return n;
}
void clearWarp(QSGImageNode* image)
{
    // 残しておくと、組を包み直したとき消えたテクスチャを指したままになるので、ノードごと消す
    while (QSGNode* n = image->firstChild()) {
        image->removeChildNode(n);
        delete n;
    }
}
} // namespace

// 360° / 180° の絵: 描いたときと同じ向きなら真ん中を 1:1 で貼る。再生中に見る向き・画角を変えたときは、新しい向きのコマが
//   来るまで、描いてある絵（まわりに余白がある）を今の向きにかけ直して出す（コマの間も動く。requestLookDraw）。
//   平らな絵どうしの向きの違いなので、ずれは出ない（vrReproject。格子の点の間は線形）
void VideoItem::paintSphere(QSGImageNode* node, bool fresh)
{
    const VideoEngine* eng = VideoEngine::instance();
    const QRectF dst = snapToPixels(QRectF(0, 0, width(), height()));
    const QSize  U = eng->frontUsed(), in = eng->frontInner(), T = eng->frontTexSize();
    const qreal  dpr = window()->effectiveDevicePixelRatio();
    const float  W = float(dst.width() * dpr), H = float(dst.height() * dpr);
    const VrLook from = eng->frontLook();
    const float  focal = vrFocal(from.fov, float(in.height()));
    const bool   sized = std::abs(W - in.width()) < 0.5f && std::abs(H - in.height()) < 0.5f;
    VrLook to = look_;
    if (fresh && eng->frontWarp() && !(sized && to == from)
        && vrWarpLook(to, W, H, from, focal, float(U.width() - 1), float(U.height() - 1))) {
        QSGGeometryNode* n = warpNode(node);
        auto* m = static_cast<QSGOpaqueTextureMaterial*>(n->material());
        if (m->texture() != node->texture()) m->setTexture(node->texture());
        QSGGeometry* g = n->geometry();
        constexpr int verts = (kWarpCols + 1) * (kWarpRows + 1), idx = kWarpCols * kWarpRows * 6;
        if (g->vertexCount() != verts) {
            g->allocate(verts, idx);
            quint16* q = g->indexDataAsUShort();
            for (int j = 0; j < kWarpRows; ++j)
                for (int i = 0; i < kWarpCols; ++i) {
                    const quint16 a = quint16(j * (kWarpCols + 1) + i), b = quint16(a + 1), c = quint16(a + kWarpCols + 1), d = quint16(c + 1);
                    for (quint16 k : { a, c, b, b, c, d }) *q++ = k;
                }
        }
        const float toFocal = vrFocal(to.fov, H);
        QSGGeometry::TexturedPoint2D* p = g->vertexDataAsTexturedPoint2D();
        for (int j = 0; j <= kWarpRows; ++j)
            for (int i = 0; i <= kWarpCols; ++i) {
                const float fx = float(i) / kWarpCols, fy = float(j) / kWarpRows;
                float u = 0, v = 0;
                vrReproject(to, toFocal, from, focal, (fx - 0.5f) * W, (fy - 0.5f) * H, u, v);   // 四隅が収まっているので必ず求まる
                (p++)->set(float(dst.x() + fx * dst.width()), float(dst.y() + fy * dst.height()),
                           (U.width() * 0.5f + u) / T.width(), (U.height() * 0.5f + v) / T.height());
            }
        n->markDirty(QSGNode::DirtyGeometry | QSGNode::DirtyMaterial);
        node->setRect(QRectF());
        node->markDirty(QSGNode::DirtyGeometry);
        return;
    }
    clearWarp(node);
    node->setSourceRect(QRectF((U.width() - in.width()) / 2, (U.height() - in.height()) / 2, in.width(), in.height()));
    node->setRect(dst);
    node->setFiltering(sized ? QSGTexture::Nearest : QSGTexture::Linear);
    node->markDirty(QSGNode::DirtyGeometry | QSGNode::DirtyMaterial);
}

QSGNode* VideoItem::updatePaintNode(QSGNode* oldNode, UpdatePaintNodeData*)
{
    // 描画の sync（PresentHost が GUI スレッドで呼ぶ。engine の処理とは重ならない）。裏に出してよいコマがあれば表と入れ替える
    VideoEngine* eng = VideoEngine::instance();
    if (eng) eng->syncFront();
    QRectF dst = videoRect();
    if (!eng || !eng->frontValid() || !window() || dst.isEmpty() || !eng->frontTexture() || eng->frontUsed().isEmpty()) {
        delete oldNode;
        texId_ = 0;
        return nullptr;
    }
    pushView();   // 窓の倍率が変わったときなど、ここでしか気づかない変化も engine へ

    // engine がテクスチャを書き終えるのを描画が GPU で待つ（CPU は止めない）
    eng->waitFrontWritten();

    auto* node = static_cast<QSGImageNode*>(oldNode);
    const quint64 id = eng->frontTexId();
    if (!node || id != texId_) {
        // 組が変わったら包み直す（組のテクスチャは上の行が 0 行目なので反転しない）。古い包みはノードが消す
        QSGTexture* t = wrapD3D11(window(), eng->frontTexture(), eng->frontTexSize());
        if (!t) {
            delete oldNode;
            texId_ = 0;
            return nullptr;
        }
        if (!node) {
            node = window()->createImageNode();
            node->setOwnsTexture(true);
        }
        node->setTexture(t);
        texId_ = id;
    }

    const bool fresh = eng->frontVrGen() == eng->vrGen();   // false = VR・立体の形式を変えた直後の、前の形式の絵
    if (!eng->frontInner().isEmpty()) {
        paintSphere(node, fresh);
        return node;
    }
    clearWarp(node);
    // 今の映す範囲 S を、表のコマが映している範囲 V（組のテクスチャの左上 U の範囲）へ読み替える。
    //   ふつうは S = V で、テクスチャの U をそのまま表示枠に 1:1 で貼る。ズーム／パンの直後（新しい範囲のコマが
    //   来るまで）は、重なる所だけを引き伸ばして貼る
    double sx, sy, sw, sh;
    visibleSrcRect(sx, sy, sw, sh);
    QRectF S(sx, sy, sw, sh);
    const QRectF V = eng->frontView();
    if (eng->frontTurn() != eng->turn()) {   // 向きを変えた直後で、まだ前の向きの絵: 新しい絵が来るまで、そのままの形で出す
        S = V;
        dst = fitRect(eng->displaySizeFor(eng->frontTurn()));
    }
    if (!fresh) {   // 新しい形式の絵が来るまで、前の形のまま出す
        S = V;
        dst = fitRect(eng->frontDisp());
    }
    const QSize  U = eng->frontUsed();
    const QRectF I = S.intersected(V);
    if (I.isEmpty() || V.width() <= 0 || V.height() <= 0 || S.width() <= 0 || S.height() <= 0) {
        node->setRect(QRectF());
        node->markDirty(QSGNode::DirtyGeometry);
        return node;
    }
    const double ux = U.width() / V.width(), uy = U.height() / V.height();
    const QRectF texRect((I.x() - V.x()) * ux, (I.y() - V.y()) * uy, I.width() * ux, I.height() * uy);
    const double dx = dst.width() / S.width(), dy = dst.height() / S.height();
    const QRectF target(dst.x() + (I.x() - S.x()) * dx, dst.y() + (I.y() - S.y()) * dy, I.width() * dx, I.height() * dy);
    node->setSourceRect(texRect);
    node->setRect(target);
    // 画面の画素とテクスチャの画素が 1:1 なら Nearest（engine が表示の大きさで作ってあるのでぼかさない）。
    //   読み替え中（大きさが合わない）は Linear
    const qreal dpr = window()->effectiveDevicePixelRatio();
    const bool oneToOne = std::abs(target.width() * dpr - texRect.width()) < 0.5 && std::abs(target.height() * dpr - texRect.height()) < 0.5;
    node->setFiltering(oneToOne ? QSGTexture::Nearest : QSGTexture::Linear);
    node->markDirty(QSGNode::DirtyMaterial);
    return node;
}

// ==============================================================
// HistogramItem
// ==============================================================
HistogramItem::HistogramItem(QQuickItem* parent)
    : QQuickItem(parent)
{
    setFlag(ItemHasContents, true);
    if (VideoEngine* eng = VideoEngine::instance()) {
        connect(eng, &VideoEngine::histogramChanged, this, [this] {
            emit changed();
            update();
        });
        // 表のコマが入れ替わったら、そのコマのヒストグラムで描き直す。入れ替えるのは VideoItem なので、同じ sync で
        //   こちらが先に描いたときは前のコマのまま: 入れ替えの知らせ（backFreed）で、描いたものが表のものでなければ描き直す
        connect(eng, &VideoEngine::frameReady,       this, [this, eng] { if (!eng->waitingRelease()) update(); });
        connect(eng, &VideoEngine::presentRequested, this, [this] { update(); });
        connect(eng, &VideoEngine::backFreed, this, [this, eng] {
            if (eng->frontHistSeq() != 0 && eng->frontHistSeq() != key_) update();
        }, Qt::QueuedConnection);
    }
}

void HistogramItem::geometryChange(const QRectF& newGeometry, const QRectF& oldGeometry)
{
    QQuickItem::geometryChange(newGeometry, oldGeometry);
    update();
}

void HistogramItem::itemChange(ItemChange change, const ItemChangeData& value)
{
    QQuickItem::itemChange(change, value);
    if (change == ItemSceneChange || change == ItemDevicePixelRatioHasChanged)
        update();
}

bool HistogramItem::valid() const
{
    VideoEngine* eng = VideoEngine::instance();
    return eng && eng->histValid();
}

namespace {
// 太さのある折れ線を三角形で（シーングラフの線は太さを持てないため）。線分ごとに 1 枚の帯（その線分の法線で幅を取る）
//   にし、両端を半幅だけ延ばしてつなぎ目の隙間を埋める（ヒストグラムは急な上り下りが続くので、点ごとに法線を
//   平均すると帯がねじれて途切れる）。帯は外縁・芯・芯・外縁の 4 列で、外縁は画面の 1 画素で透明へ落とす
//   （以前の GL_LINE_SMOOTH 相当）。芯の幅は width − 縁（縁を含めた見た目の太さが width になる）
struct LineBuilder
{
    std::vector<QSGGeometry::ColoredPoint2D> v;
    std::vector<quint16> idx;

    void polyline(const std::vector<QPointF>& p, float width, float fringe, const QColor& c)
    {
        const int n = int(p.size());
        if (n < 2) return;
        const float a = float(c.alphaF());
        const uchar r = uchar(c.redF() * a * 255.0f + 0.5f), g = uchar(c.greenF() * a * 255.0f + 0.5f),
                    b = uchar(c.blueF() * a * 255.0f + 0.5f), al = uchar(a * 255.0f + 0.5f);
        const double h = std::max(0.0, (double(width) - fringe) * 0.5);
        const double offs[4] = { -(h + fringe), -h, h, h + fringe };
        for (int k = 0; k < n - 1; ++k) {
            const QPointF p0 = p[size_t(k)], p1 = p[size_t(k + 1)];
            const double dx = p1.x() - p0.x(), dy = p1.y() - p0.y();
            const double len = std::hypot(dx, dy);
            if (len < 1e-9) continue;
            const double ux = dx / len, uy = dy / len;   // 向き
            const double nx = -uy, ny = ux;              // 法線
            const double ext = h;                        // 両端の延長（つなぎ目を埋める）
            const QPointF e0(p0.x() - ux * ext, p0.y() - uy * ext), e1(p1.x() + ux * ext, p1.y() + uy * ext);
            const int base = int(v.size());
            for (const QPointF& q : { e0, e1 }) {
                for (int j = 0; j < 4; ++j) {
                    QSGGeometry::ColoredPoint2D pt;
                    const float x = float(q.x() + nx * offs[j]), y = float(q.y() + ny * offs[j]);
                    if (j == 1 || j == 2) pt.set(x, y, r, g, b, al);
                    else                  pt.set(x, y, 0, 0, 0, 0);
                    v.push_back(pt);
                }
            }
            for (int j = 0; j < 3; ++j) {   // 外縁〜芯・芯・芯〜外縁の 3 本
                const quint16 a0 = quint16(base + j), a1 = quint16(base + j + 1), b0 = quint16(base + 4 + j), b1 = quint16(base + 4 + j + 1);
                idx.insert(idx.end(), { a0, b0, a1, a1, b0, b1 });
            }
        }
    }
};
} // namespace

// 表のコマのヒストグラムからグリッドと RGB の線を作る（背景・目盛りは QML）。縦軸はこのコマの最大の度数
QSGNode* HistogramItem::updatePaintNode(QSGNode* oldNode, UpdatePaintNodeData*)
{
    VideoEngine* eng = VideoEngine::instance();
    const unsigned int* bins = nullptr;
    int nb = 0;
    quint64 key = 0;
    if (!eng || !window() || width() <= 0 || height() <= 0) {
        delete oldNode;
        key_ = 0;
        return nullptr;
    }
    if (!eng->frontHistogram(bins, nb, key)) {
        if (eng->frontHistPending()) {   // 最初のコマを読み出し中: 少し後に見直す
            QTimer::singleShot(2, this, [this] { update(); });
            return oldNode;
        }
        delete oldNode;   // 表のコマにヒストグラムが無い（OFF・コマが無い）
        key_ = 0;
        return nullptr;
    }
    // 表のコマはまだ読み出し中（前のコマのものを描く）: 少し後に見直す（新しいコマが来なくても追いつく）
    if (eng->frontHistPending()) QTimer::singleShot(2, this, [this] { update(); });
    const qreal dpr = window()->effectiveDevicePixelRatio();
    if (oldNode && key == key_ && drawnSize_ == size() && drawnDpr_ == dpr) return oldNode;

    // 縦軸の最大と目盛り（QML の目盛りと同じ: VideoEngine::histStats）
    unsigned int peak = 0;
    for (int i = 0; i < nb * 3; ++i) peak = std::max(peak, bins[i]);
    const std::vector<int> labels = VideoEngine::make_nice_y_labels(int(peak));
    if (peak == 0 || nb < 2) {
        delete oldNode;
        key_ = 0;
        return nullptr;
    }

    const float W = float(width()), H = float(height());
    // 線の太さは表示サイズに比例（論理幅 300px で 0.8、600px 以上で 1.6）。縁は画面の 1 画素
    const float lineScale = std::clamp(W / 375.0f, 0.8f, 1.6f);
    const float fringe = float(1.0 / std::max<qreal>(1.0, dpr));
    LineBuilder lb;
    // --- グリッド ---
    const QColor gridColor = QColor::fromRgbF(1.0f, 1.0f, 1.0f, 0.14f);
    for (float x : { 0.25f, 0.5f, 0.75f }) lb.polyline({ QPointF(x * W, 0), QPointF(x * W, H) }, 0.6f * lineScale, fringe, gridColor);
    for (size_t i = 0; i < labels.size() && i < 3; ++i) {
        const float y = float(labels[i]) / float(peak);
        if (y <= 1.0f) lb.polyline({ QPointF(0, (1.0f - y) * H), QPointF(W, (1.0f - y) * H) }, 0.6f * lineScale, fringe, gridColor);
    }
    // --- RGB ---
    static const QColor kColors[3] = { QColor::fromRgbF(1.00f, 0.48f, 0.48f, 0.95f), QColor::fromRgbF(0.43f, 0.91f, 0.63f, 0.95f),
                                       QColor::fromRgbF(0.48f, 0.72f, 1.00f, 0.95f) };
    std::vector<QPointF> pts(static_cast<size_t>(nb));   // size_t(nb) だと関数の宣言と読まれる
    for (int ch = 0; ch < 3; ++ch) {
        const unsigned int* hc = bins + size_t(ch) * nb;
        for (int b = 0; b < nb; ++b)
            pts[size_t(b)] = QPointF(double(b) / (nb - 1) * W, (1.0 - double(hc[b]) / peak) * H);
        lb.polyline(pts, lineScale, fringe, kColors[ch]);
    }

    auto* node = static_cast<QSGGeometryNode*>(oldNode);
    if (!node) {
        node = new QSGGeometryNode;
        node->setMaterial(new QSGVertexColorMaterial);
        node->setFlag(QSGNode::OwnsMaterial);
        node->setFlag(QSGNode::OwnsGeometry);
        node->setGeometry(new QSGGeometry(QSGGeometry::defaultAttributes_ColoredPoint2D(), 0, 0));
    }
    QSGGeometry* g = node->geometry();
    g->setDrawingMode(QSGGeometry::DrawTriangles);
    g->allocate(int(lb.v.size()), int(lb.idx.size()));
    std::copy(lb.v.begin(), lb.v.end(), g->vertexDataAsColoredPoint2D());
    std::copy(lb.idx.begin(), lb.idx.end(), g->indexDataAsUShort());
    node->markDirty(QSGNode::DirtyGeometry);
    key_ = key;
    drawnSize_ = size();
    drawnDpr_ = dpr;
    return node;
}
