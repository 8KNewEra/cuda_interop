#ifndef D3D11FRAMESYNC_H
#define D3D11FRAMESYNC_H

// ==============================================================
// D3D11FrameSync（Windows のみ。PresentHost が持ち、VideoEngine に渡す）
//   表示の D3D11（Qt Quick の描画と swapchain のデバイス・immediate context）と engine の CUDA の間の順番を
//   2 本の共有フェンスで GPU の上で決める（CPU は待たない）。docs/RENDER_CORE.md 1.3
//     wrote（CUDA → D3D11）: engine が組のテクスチャを書き終えたら CUDA が値を進め、描画はその値を GPU で待ってから貼る
//     drawn（D3D11 → CUDA）: 描画のたびに値を進め、engine の CUDA は次のコマの仕事・表から外した組への書き込みの前に GPU で待つ
//   CPU からは完了した値を読むだけ（wroteDone / drawnDone。出してよいコマの判定など）。
//   計測: 描画ごとの GPU の時間（D3D11 の timestamp クエリ）と、描画が終わった時刻（専用のスレッドがフェンスの完了を待って記録）
//   フェンスは ID3D11Device5::CreateFence（SHARED）で作り、CUDA に読み込む（表示用の GPU の CUDA がカレントで create）
// ==============================================================

#include <cuda_runtime.h>
#include <QtGlobal>
#include <QString>
#include <atomic>
#include <thread>

struct ID3D11Device;
struct ID3D11Device5;
struct ID3D11DeviceContext;
struct ID3D11DeviceContext4;
struct ID3D11Fence;
struct ID3D11Query;

class D3D11FrameSync
{
public:
    D3D11FrameSync() = default;
    ~D3D11FrameSync() { destroy(); }
    D3D11FrameSync(const D3D11FrameSync&) = delete;
    D3D11FrameSync& operator=(const D3D11FrameSync&) = delete;

    // dev / ctx は swapchain のもの（参照を持つ）。失敗したら false と理由（表示できない）
    bool create(ID3D11Device* dev, ID3D11DeviceContext* ctx, QString* why);
    // CUDA の仕事が終わってから呼ぶ（読み込んだフェンスを外す）
    void destroy();

    ID3D11Device*         device() const  { return dev_; }
    ID3D11DeviceContext4* context() const { return ctx_; }

    // ---- wrote（CUDA → D3D11）----
    // stream の今までの仕事の後に値を進める（積むだけ）。進めた値（0 = 失敗）
    quint64 cudaSignalWrote(cudaStream_t s);
    // 描画（immediate context）がこの値を GPU で待つ。0 は待たない
    void    d3dWaitWrote(quint64 v);
    bool    wroteDone(quint64 v) const;

    // ---- drawn（D3D11 → CUDA）----
    // 描画のコマンドを出す直前・直後（QQuickRenderControl::endFrame の前後。PresentHost）。endDraw は進めた値を返す
    void    beginDraw();
    quint64 endDraw();
    quint64 lastDrawn() const { return drawnValue_.load(); }
    // stream のこの後の仕事を、描画 v が GPU で終わるまで待たせる。0 は待たない
    bool    cudaWaitDrawn(quint64 v, cudaStream_t s);
    bool    drawnDone(quint64 v) const;
    // 計測: 描画 v の GPU の時間（ms）と終わった時刻（mono_now_ns）。まだ分からなければ false（待たない）
    bool    drawTimes(quint64 v, double& gpuMs, qint64& doneNs);

private:
    bool makeFence(ID3D11Fence** fence, cudaExternalSemaphore_t* sem, QString* why);
    void watchLoop();

    ID3D11Device*         dev_ = nullptr;   // 参照を持つ
    ID3D11Device5*        dev5_ = nullptr;
    ID3D11DeviceContext4* ctx_ = nullptr;
    ID3D11Fence*          wrote_ = nullptr;
    ID3D11Fence*          drawn_ = nullptr;
    cudaExternalSemaphore_t wroteSem_ = nullptr;
    cudaExternalSemaphore_t drawnSem_ = nullptr;
    std::atomic<quint64>  wroteValue_{0};
    std::atomic<quint64>  drawnValue_{0};

    // 描画の計測（値 v は kRing の枠 v % kRing。古いものは上書き）
    static constexpr int kRing = 16;
    struct DrawRec {
        ID3D11Query* disjoint = nullptr;
        ID3D11Query* t0 = nullptr;
        ID3D11Query* t1 = nullptr;
        quint64 value = 0;                 // この枠の描画（0 = 無し）
        double  gpuMs = -1;                // 読めたら >= 0
        bool    queried = false;           // クエリを積んだ（まだ読んでいない）
        std::atomic<quint64> doneValue{0}; // 終わった時刻を記録した描画
        std::atomic<qint64>  doneNs{0};
    };
    DrawRec rec_[kRing];
    int     curRec_ = -1;

    // 描画の終わりを待つスレッド（drawn の完了ごとに時刻を記録）
    std::thread       watcher_;
    void*             watchEvent_ = nullptr;   // SetEventOnCompletion の合図
    void*             kickEvent_ = nullptr;    // 新しい描画を積んだ（endDraw）
    void*             stopEvent_ = nullptr;
    std::atomic<bool> stop_{false};
};

#endif // D3D11FRAMESYNC_H
