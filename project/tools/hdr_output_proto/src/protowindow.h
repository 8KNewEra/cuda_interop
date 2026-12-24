#ifndef PROTOWINDOW_H
#define PROTOWINDOW_H

#include "hdrswap.h"
#include "chart.h"

#include <QTimer>
#include <QVariantList>
#include <QWindow>
#include <memory>

class QQmlComponent;
class QQmlEngine;
class QQuickItem;
class QQuickRenderControl;
class QQuickWindow;
class QWinEventNotifier;

// 試作の窓: 自前のスワップチェーン（HdrSwap）へ Qt Quick を描く。本体の PresentHost と同じ形
class ProtoWindow : public QWindow
{
    Q_OBJECT
    Q_PROPERTY(QString infoText READ infoText NOTIFY changed)
    Q_PROPERTY(QString resultText READ resultText NOTIFY changed)
    Q_PROPERTY(bool hdrOutput READ hdrOutput NOTIFY changed)
    Q_PROPERTY(bool animating READ animating NOTIFY changed)
    Q_PROPERTY(QVariantList patches READ patches CONSTANT)   // { label, x, y, w, h }（0..1）
    Q_PROPERTY(QVariantList ticks READ ticks CONSTANT)       // { label, x }（0..1）
public:
    ProtoWindow();
    ~ProtoWindow() override;
    bool start(QString* error);      // show の後に呼ぶ

    QString infoText() const;
    QString resultText() const { return result_; }
    bool hdrOutput() const { return swap_.hdr(); }
    bool animating() const { return animating_; }
    QVariantList patches() const;
    QVariantList ticks() const;

    Q_INVOKABLE void toggleHdr();
    Q_INVOKABLE void setUiWhite(double nit);   // 0 = Windows の「SDR コンテンツの明るさ」に合わせる
    Q_INVOKABLE void runCheck();

signals:
    void changed();

protected:
    void exposeEvent(QExposeEvent*) override;
    void resizeEvent(QResizeEvent*) override;
    void keyPressEvent(QKeyEvent* e) override;
    void mousePressEvent(QMouseEvent* e) override;
    void mouseReleaseEvent(QMouseEvent* e) override;

private:
    struct Probe { QString name; Px at; Rgb want; };   // want = 画面へ出るはずの 10bit の値

    float  uiWhite() const;
    void   applyOutput();            // HDR / SDR を今の状態から決める
    void   updateChart();
    void   updateTarget();           // 窓の大きさに合わせる
    void   pollDisplay();
    void   renderScene();
    void   frame();
    QSize  clientPx() const;
    Rgb    wantCode(Rgb nit2020) const;
    std::vector<Probe> probes() const;

    HdrSwap          swap_;
    ID3D11Texture2D* chart_ = nullptr;
    float            chartWhite_ = -1;
    DisplayInfo      info_;
    std::unique_ptr<QQuickRenderControl> control_;
    std::unique_ptr<QQuickWindow>        quick_;
    std::unique_ptr<QQmlEngine>          engine_;
    std::unique_ptr<QQmlComponent>       component_;
    std::unique_ptr<QQuickItem>          root_;
    std::unique_ptr<QWinEventNotifier>   ready_;
    QTimer  poll_;
    QString result_;
    float   uiWhiteSet_ = 0;         // 0 = Windows に合わせる
    bool    wantHdr_ = true;
    bool    animating_ = true;
    bool    token_ = false;          // 待機ハンドルの合図を受けたが、まだ描いていない
    bool    started_ = false;
};

#endif // PROTOWINDOW_H
