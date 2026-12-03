#ifndef DRAWORDERFENCE_H
#define DRAWORDERFENCE_H

// ==============================================================
// DrawOrderFence（Windows のみ。PresentHost が持つ）
//   描画（PresentHost の GL）と次のコマの処理（engine の CUDA）の順番を GPU で決める: 描画の直後に共有フェンスの値を進め
//   （glSignalSemaphoreEXT）、engine は次のコマの CUDA の仕事の前にその値を GPU で待つ。CPU は描画の終わりを待たない。
//   フェンスは D3D12 の共有フェンス（GL と同じ GPU で作る）。使えなければ valid() が false（docs/RENDER_CORE.md 1.3）
// ==============================================================

#include <QtGlobal>
#include <QString>
#include <atomic>

class QOpenGLContext;
struct ID3D12Device;
struct ID3D12Fence;

class DrawOrderFence
{
public:
    DrawOrderFence() = default;
    ~DrawOrderFence();
    DrawOrderFence(const DrawOrderFence&) = delete;
    DrawOrderFence& operator=(const DrawOrderFence&) = delete;

    // ctx がカレントであること。adapterLuid = GL の GPU（GlDxInterop::glAdapterLuid）。失敗したら false と理由
    bool create(QOpenGLContext* ctx, quint64 adapterLuid, QString* why);
    // ctx がカレントであること（GL のセマフォを消す）。engine が読み込んだ分は先に外してもらう（VideoEngine::detachDrawOrder）
    void destroy(QOpenGLContext* ctx);

    bool  valid() const { return sem_ != 0; }
    void* sharedHandle() const { return handle_; }   // CUDA が読み込む（所有はこちら）

    // PresentHost の GL の文脈がカレントで、描画のコマンドを積んだ後に呼ぶ。進めた値を返す（呼ぶ側が glFlush する）
    quint64 signalAfterDraw();
    // 最後に積んだ合図の値（GUI スレッド。engine がこの値を待つ = その描画の後に動く）
    quint64 lastSignaled() const { return last_.load(std::memory_order_acquire); }

private:
    using PfnGenSemaphores   = void (__stdcall*)(int, unsigned*);
    using PfnDelSemaphores   = void (__stdcall*)(int, const unsigned*);
    using PfnImportWin32     = void (__stdcall*)(unsigned, unsigned, void*);
    using PfnSemParamUi64v   = void (__stdcall*)(unsigned, unsigned, const quint64*);
    using PfnSignalSemaphore = void (__stdcall*)(unsigned, unsigned, const unsigned*, unsigned, const unsigned*, const unsigned*);

    ID3D12Device*      dev_ = nullptr;
    ID3D12Fence*       fence_ = nullptr;
    void*              handle_ = nullptr;
    unsigned           sem_ = 0;
    quint64            next_ = 0;
    std::atomic<quint64> last_{0};
    PfnDelSemaphores   delSemaphores_ = nullptr;
    PfnSemParamUi64v   semParam_ = nullptr;
    PfnSignalSemaphore signal_ = nullptr;
};

#endif // DRAWORDERFENCE_H
