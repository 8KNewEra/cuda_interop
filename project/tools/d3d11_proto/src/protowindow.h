#pragma once
// 試作の窓と 1 コマの流れ
//
//   待機ハンドル（前の絵が画面に出て、次を受け付けられる）で起きる
//   → CUDA: 元画像 → 縮小 → slot のテクスチャ（CudaDisplay::write）
//   → D3D11: （fence なら CUDA の書き込みを待つ）→ Qt Quick が canvas へ描く → 読み終わりを合図
//   → canvas をバックバッファへ写して Present(1)
//   毎 vblank 1 コマ出す。間に合わなければ表示の統計に vblank の取りこぼしとして出る

#include "protooptions.h"
#include "d3dswapchain.h"
#include "cudadisplay.h"
#include "gputimer.h"
#include "quickscene.h"
#include "framelog.h"

#include <QWindow>
#include <memory>

class QWinEventNotifier;

class ProtoWindow : public QWindow
{
    Q_OBJECT
public:
    explicit ProtoWindow(const ProtoOptions& o);
    ~ProtoWindow() override;

    bool start(QString* error);   // show() の後に呼ぶ

protected:
    void resizeEvent(QResizeEvent*) override;
    void keyPressEvent(QKeyEvent*) override;
    bool event(QEvent*) override;

private:
    void onReady();               // 待機ハンドルが合図した = 1 コマ
    bool applySize(QString* error);
    QSize displaySizeFor(const QSize& px) const;   // 元画像の縦横比を保って画面に収まる大きさ
    void collectTimings();
    void finish();
    QString statsText() const;

    ProtoOptions opt_;
    D3dSwapChain swap_;
    CudaDisplay  cuda_;
    GpuTimer     gpuTimer_;
    std::unique_ptr<QuickScene> scene_;
    QWinEventNotifier* notifier_ = nullptr;
    FrameLog     log_;

    bool    started_ = false;
    bool    finished_ = false;
    bool    sizeDirty_ = false;
    qint64  frame_ = 0;
    qint64  startNs_ = 0;
    qint64  prevBeginNs_ = 0;
    D3dSwapChain::Stats prevStats_;
    int     statDebt_ = 0;            // 表示の統計で vblank が present より少なく読めた分（直後の多く読めた分と相殺する）
    qint64  statDebtFrame_ = -100;    // statDebt_ を最後に増やしたコマ
    int     missedTotal_ = 0;
    // 窓の右上に出す直近の値
    double  lastCudaCpu_ = 0, lastDown_ = 0, lastGen_ = 0, lastRenderCpu_ = 0, lastRenderGpu_ = 0, lastFrameCpu_ = 0;
    double  avgInterval_ = 0;
};
