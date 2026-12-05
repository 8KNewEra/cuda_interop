#include "quickscene.h"
#include "videotex.h"

#include <QAnimationDriver>
#include <QQmlComponent>
#include <QQmlEngine>
#include <QQuickGraphicsDevice>
#include <QQuickItem>
#include <QQuickRenderControl>
#include <QQuickRenderTarget>
#include <QQuickWindow>
#include <QDebug>

// アニメーションの時計: こちらが 1 コマ描くたびに進める（既定の時計はタイマーで進み、描くコマとずれる）
class FrameAnimationDriver : public QAnimationDriver
{
public:
    void step(qint64 ms)
    {
        ms_ = ms;
        advanceAnimation();
    }
    qint64 elapsed() const override { return ms_; }

private:
    qint64 ms_ = 0;
};

namespace {
// 大きさと DPR を実際の窓から取らせる
class HostRenderControl : public QQuickRenderControl
{
public:
    explicit HostRenderControl(QWindow* host) : host_(host) {}
    QWindow* renderWindow(QPoint* offset) override
    {
        if (offset) *offset = QPoint(0, 0);
        return host_;
    }

private:
    QWindow* host_;
};
} // namespace

QuickScene::QuickScene() = default;

QuickScene::~QuickScene()
{
    // QML の物（映像の包みのテクスチャを含む）→ QML → 窓 → RHI（render control）の順に消す
    root_.reset();
    component_.reset();
    engine_.reset();
    window_.reset();
    control_.reset();
    if (anim_) anim_->uninstall();
}

bool QuickScene::init(QWindow* host, ID3D11Device* dev, ID3D11DeviceContext* ctx, QString* error)
{
    auto fail = [error](const QString& m) { if (error) *error = m; return false; };

    anim_ = std::make_unique<FrameAnimationDriver>();
    anim_->install();

    control_ = std::make_unique<HostRenderControl>(host);
    window_ = std::make_unique<QQuickWindow>(control_.get());
    window_->setColor(Qt::black);
    window_->setGraphicsDevice(QQuickGraphicsDevice::fromDeviceAndContext(dev, ctx));
    if (!control_->initialize()) return fail("QQuickRenderControl::initialize failed (D3D11)");

    engine_ = std::make_unique<QQmlEngine>();
    component_ = std::make_unique<QQmlComponent>(engine_.get(), QUrl(QStringLiteral("qrc:/qml/main.qml")));
    if (component_->isError()) return fail(component_->errorString());
    QObject* obj = component_->create();
    root_.reset(qobject_cast<QQuickItem*>(obj));
    if (!root_) {
        delete obj;
        return fail("main.qml: root is not an Item. " + component_->errorString());
    }
    root_->setParentItem(window_->contentItem());
    video_ = root_->findChild<VideoTex*>(QStringLiteral("video"));
    if (!video_) return fail("main.qml: VideoTex (objectName: video) not found");
    return true;
}

void QuickScene::setTarget(ID3D11Texture2D* canvas, DXGI_FORMAT fmt, const QSize& px, const QSize& logical, qreal dpr)
{
    window_->setGeometry(0, 0, logical.width(), logical.height());
    root_->setSize(logical);
    QQuickRenderTarget rt = QQuickRenderTarget::fromD3D11Texture(canvas, uint(fmt), px);
    rt.setDevicePixelRatio(dpr);   // 既定は 1.0。高 DPI の画面で論理の大きさ × dpr = px に描かせる
    window_->setRenderTarget(rt);
}

void QuickScene::render(qint64 nowMs)
{
    anim_->step(nowMs);
    control_->polishItems();
    control_->beginFrame();
    control_->sync();
    control_->render();
    control_->endFrame();
}

void QuickScene::setStatsText(const QString& s)
{
    if (root_) root_->setProperty("statsText", s);
}
