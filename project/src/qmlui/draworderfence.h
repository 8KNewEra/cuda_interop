#ifndef DRAWORDERFENCE_H
#define DRAWORDERFENCE_H

// ==============================================================
// DrawOrderFence（Windows のみ。PresentHost が持つ）
//
//   責任: 表示の描画（PresentHost の GL）と次のコマの処理（engine の CUDA）の順番を、GPU の上で決めること。
//     描画を積んだ直後に、同じ GL の文脈でフェンスの値を進める合図（glSignalSemaphoreEXT）を積む。
//     engine は次のコマの CUDA の仕事の前に、その値を GPU で待つ（cudaWaitExternalSemaphoresAsync。VideoEngine::upload）。
//     CPU は描画の終わりを待たずに次のコマを積める。順番は GPU が守るので、知らせの遅れ・ドライバの文脈の切り替え方に左右されない。
//
//   以前は CPU が描画の終わりのフェンスを待ってから次のコマを積んでいた（DrawDoneWaiter。それより前は 1ms ごとのタイマー）。
//   別々の文脈の仕事を GPU がどの順に動かすかはドライバ任せで、CPU が順番を守るには描画の終わりまで待つしかなく、
//   その待ちと知らせの遅れが upload を遅らせていた（docs/IMG_PROCESS_CORE.md）。
//
//   フェンスは D3D12 のフェンス（共有）。GL（GL_EXT_semaphore_win32）と CUDA（外部セマフォ）が同じものを読み込める。
//   D3D12 のデバイスはフェンスを作るためだけに、GL と同じ GPU（LUID）で作る。
//   使えない環境（拡張が無い等）では valid() が false になり、engine は CPU で待つ（理由はログに出る）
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
