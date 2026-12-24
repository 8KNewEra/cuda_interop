#include "src/qmlui/present/d3d11framesync.h"
#include "src/main/__global__.h"   // mono_now_ns

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d11_4.h>
#include <algorithm>

namespace {
QString hrText(const char* what, HRESULT hr)
{
    return QString("%1 失敗 (hr=0x%2)").arg(QString::fromLatin1(what)).arg(quint32(hr), 8, 16, QChar('0'));
}
template <typename T> void releaseCom(T*& p) { if (p) { p->Release(); p = nullptr; } }
}

bool D3D11FrameSync::create(ID3D11Device* dev, ID3D11DeviceContext* ctx, QString* why)
{
    destroy();
    auto fail = [&](const QString& m) { if (why) *why = m; destroy(); return false; };
    if (!dev || !ctx) return fail("D3D11 のデバイスが無い");
    dev_ = dev;
    dev_->AddRef();
    HRESULT hr = dev->QueryInterface(__uuidof(ID3D11Device5), reinterpret_cast<void**>(&dev5_));
    if (FAILED(hr)) return fail(hrText("ID3D11Device5（共有フェンス。Windows 10 1703 以降）", hr));
    hr = ctx->QueryInterface(__uuidof(ID3D11DeviceContext4), reinterpret_cast<void**>(&ctx_));
    if (FAILED(hr)) return fail(hrText("ID3D11DeviceContext4", hr));
    if (!makeFence(&wrote_, &wroteSem_, why) || !makeFence(&drawn_, &drawnSem_, why)) { destroy(); return false; }

    D3D11_QUERY_DESC dj{ D3D11_QUERY_TIMESTAMP_DISJOINT, 0 };
    D3D11_QUERY_DESC ts{ D3D11_QUERY_TIMESTAMP, 0 };
    for (DrawRec& r : rec_) {
        if (FAILED(dev->CreateQuery(&dj, &r.disjoint)) || FAILED(dev->CreateQuery(&ts, &r.t0)) || FAILED(dev->CreateQuery(&ts, &r.t1)))
            return fail("D3D11 の timestamp クエリを作れない");
    }

    watchEvent_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    kickEvent_  = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    stopEvent_  = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!watchEvent_ || !kickEvent_ || !stopEvent_) return fail("イベントを作れない");
    stop_ = false;
    watcher_ = std::thread([this] { watchLoop(); });
    return true;
}

bool D3D11FrameSync::makeFence(ID3D11Fence** fence, cudaExternalSemaphore_t* sem, QString* why)
{
    HRESULT hr = dev5_->CreateFence(0, D3D11_FENCE_FLAG_SHARED, __uuidof(ID3D11Fence), reinterpret_cast<void**>(fence));
    if (FAILED(hr)) { if (why) *why = hrText("ID3D11Device5::CreateFence", hr); return false; }
    HANDLE h = nullptr;
    hr = (*fence)->CreateSharedHandle(nullptr, GENERIC_ALL, nullptr, &h);
    if (FAILED(hr)) { if (why) *why = hrText("ID3D11Fence::CreateSharedHandle", hr); return false; }
    cudaExternalSemaphoreHandleDesc d{};
    d.type = cudaExternalSemaphoreHandleTypeD3D11Fence;
    d.handle.win32.handle = h;
    const cudaError_t e = cudaImportExternalSemaphore(sem, &d);
    CloseHandle(h);
    if (e != cudaSuccess) {
        *sem = nullptr;
        cudaGetLastError();
        if (why) *why = QString("cudaImportExternalSemaphore (D3D11Fence) 失敗 (%1)").arg(cudaGetErrorString(e));
        return false;
    }
    return true;
}

void D3D11FrameSync::destroy()
{
    if (watcher_.joinable()) {
        stop_ = true;
        SetEvent(stopEvent_);
        watcher_.join();
    }
    for (void** e : { &watchEvent_, &kickEvent_, &stopEvent_ })
        if (*e) { CloseHandle(*e); *e = nullptr; }
    if (wroteSem_) { cudaDestroyExternalSemaphore(wroteSem_); wroteSem_ = nullptr; }
    if (drawnSem_) { cudaDestroyExternalSemaphore(drawnSem_); drawnSem_ = nullptr; }
    for (DrawRec& r : rec_) {
        releaseCom(r.disjoint); releaseCom(r.t0); releaseCom(r.t1);
        r.value = 0; r.gpuMs = -1; r.queried = false; r.doneValue = 0; r.doneNs = 0;
    }
    curRec_ = -1;
    releaseCom(wrote_);
    releaseCom(drawn_);
    releaseCom(ctx_);
    releaseCom(dev5_);
    releaseCom(dev_);
    wroteValue_ = 0;
    drawnValue_ = 0;
}

// ---- wrote ----

quint64 D3D11FrameSync::cudaSignalWrote(cudaStream_t s)
{
    if (!wroteSem_) return 0;
    const quint64 v = wroteValue_.load() + 1;
    cudaExternalSemaphoreSignalParams p{};
    p.params.fence.value = v;
    if (cudaSignalExternalSemaphoresAsync(&wroteSem_, &p, 1, s) != cudaSuccess) { cudaGetLastError(); return 0; }
    wroteValue_ = v;
    // WDDM は CUDA の命令をためてから GPU へ出すことがある。描画が待つ合図をすぐ GPU へ出させる
    cudaStreamQuery(s);
    return v;
}

void D3D11FrameSync::d3dWaitWrote(quint64 v)
{
    if (v && ctx_ && wrote_) ctx_->Wait(wrote_, v);
}

bool D3D11FrameSync::wroteDone(quint64 v) const
{
    return !v || (wrote_ && wrote_->GetCompletedValue() >= v);
}

// ---- drawn ----

void D3D11FrameSync::beginDraw()
{
    if (!ctx_) return;
    curRec_ = int((drawnValue_.load() + 1) % kRing);
    DrawRec& r = rec_[curRec_];
    r.value = 0;          // endDraw で付ける
    r.gpuMs = -1;
    r.queried = false;
    ctx_->Begin(r.disjoint);
    ctx_->End(r.t0);
}

quint64 D3D11FrameSync::endDraw()
{
    if (!ctx_ || !drawn_) return 0;
    const quint64 v = drawnValue_.load() + 1;
    if (curRec_ >= 0 && curRec_ == int(v % kRing)) {
        DrawRec& r = rec_[curRec_];
        ctx_->End(r.t1);
        ctx_->End(r.disjoint);
        r.value = v;
        r.queried = true;
    }
    curRec_ = -1;
    ctx_->Signal(drawn_, v);
    ctx_->Flush();   // 合図を GPU へ出す（CUDA と終わりを待つスレッドが待つ）
    drawnValue_ = v;
    if (kickEvent_) SetEvent(kickEvent_);
    return v;
}

bool D3D11FrameSync::cudaWaitDrawn(quint64 v, cudaStream_t s)
{
    if (!v || !drawnSem_) return true;
    cudaExternalSemaphoreWaitParams p{};
    p.params.fence.value = v;
    if (cudaWaitExternalSemaphoresAsync(&drawnSem_, &p, 1, s) != cudaSuccess) { cudaGetLastError(); return false; }
    return true;
}

bool D3D11FrameSync::drawnDone(quint64 v) const
{
    return !v || (drawn_ && drawn_->GetCompletedValue() >= v);
}

bool D3D11FrameSync::drawTimes(quint64 v, double& gpuMs, qint64& doneNs)
{
    if (!v || !ctx_) return false;
    DrawRec& r = rec_[v % kRing];
    if (r.value != v || r.doneValue.load() != v) return false;   // 上書きされた・まだ終わっていない
    if (r.queried) {
        D3D11_QUERY_DATA_TIMESTAMP_DISJOINT dj{};
        UINT64 t0 = 0, t1 = 0;
        const UINT noFlush = D3D11_ASYNC_GETDATA_DONOTFLUSH;
        if (ctx_->GetData(r.disjoint, &dj, sizeof(dj), noFlush) != S_OK || ctx_->GetData(r.t0, &t0, sizeof(t0), noFlush) != S_OK
            || ctx_->GetData(r.t1, &t1, sizeof(t1), noFlush) != S_OK)
            return false;
        r.queried = false;
        r.gpuMs = (dj.Disjoint || dj.Frequency == 0 || t1 < t0) ? -1.0 : double(t1 - t0) * 1000.0 / double(dj.Frequency);
    }
    gpuMs = r.gpuMs;
    doneNs = r.doneNs.load();
    return true;
}

// 描画の終わりを待つスレッド: 積まれた描画の値を 1 つずつ待ち、終わった時刻を記録する（GUI スレッドは待たない）
void D3D11FrameSync::watchLoop()
{
    quint64 done = 0;
    while (!stop_.load()) {
        const quint64 target = drawnValue_.load();
        if (done >= target) {   // 待つ描画が無い: 次に積まれるまで
            HANDLE hs[2] = { stopEvent_, kickEvent_ };
            WaitForMultipleObjects(2, hs, FALSE, INFINITE);
            continue;
        }
        if (FAILED(drawn_->SetEventOnCompletion(done + 1, watchEvent_))) { Sleep(1); continue; }
        HANDLE hs[2] = { stopEvent_, watchEvent_ };
        if (WaitForMultipleObjects(2, hs, FALSE, INFINITE) == WAIT_OBJECT_0) break;
        const qint64 now = mono_now_ns();
        const quint64 completed = drawn_->GetCompletedValue();
        for (quint64 v = done + 1; v <= completed && v <= target; ++v) {
            DrawRec& r = rec_[v % kRing];
            r.doneNs = now;
            r.doneValue = v;
        }
        done = std::max(done + 1, std::min(completed, target));
    }
}
