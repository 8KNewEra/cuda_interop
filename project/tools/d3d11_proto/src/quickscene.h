#pragma once
// Qt Quick を D3D11 の RHI で、こちらのデバイスとテクスチャへ描かせる（QQuickRenderControl）
//   ・QQuickGraphicsDevice::fromDeviceAndContext でこちらの D3D11 デバイスを使わせる
//   ・描画先は D3dSwapChain の canvas（QQuickRenderTarget::fromD3D11Texture）
//   ・描くのは GUI スレッドで、こちらが呼んだときだけ（render）。アニメーションの時計も 1 コマずつ進める

#include <QSize>
#include <QString>
#include <memory>

#include <d3d11.h>

class QWindow;
class QQuickWindow;
class QQuickItem;
class QQmlEngine;
class QQmlComponent;
class QQuickRenderControl;
class VideoTex;
class FrameAnimationDriver;

class QuickScene
{
public:
    QuickScene();
    ~QuickScene();

    // host: 実際の窓（大きさと DPR を Qt Quick に教える）
    bool init(QWindow* host, ID3D11Device* dev, ID3D11DeviceContext* ctx, QString* error);
    // 描画先を差し替える（初回と窓の大きさが変わったとき）。px = canvas のピクセル、logical = 窓の論理の大きさ
    void setTarget(ID3D11Texture2D* canvas, DXGI_FORMAT fmt, const QSize& px, const QSize& logical, qreal dpr);
    // 1 コマ描く（polish → beginFrame → sync → render → endFrame）。nowMs = アニメーションの時刻
    void render(qint64 nowMs);

    VideoTex* video() const { return video_; }
    void setStatsText(const QString& s);

private:
    std::unique_ptr<QQuickRenderControl>  control_;
    std::unique_ptr<QQuickWindow>         window_;
    std::unique_ptr<QQmlEngine>           engine_;
    std::unique_ptr<QQmlComponent>        component_;
    std::unique_ptr<QQuickItem>           root_;
    std::unique_ptr<FrameAnimationDriver> anim_;
    VideoTex* video_ = nullptr;
};
