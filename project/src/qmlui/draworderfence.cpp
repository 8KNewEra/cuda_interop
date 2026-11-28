#include "src/qmlui/draworderfence.h"

#include <QOpenGLContext>
#include <QOpenGLFunctions>
#include <QDebug>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dxgi1_4.h>
#include <d3d12.h>

namespace {
constexpr unsigned kGL_HANDLE_TYPE_D3D12_FENCE_EXT = 0x9594;
constexpr unsigned kGL_D3D12_FENCE_VALUE_EXT       = 0x9595;
}

DrawOrderFence::~DrawOrderFence()
{
    // GL のセマフォは destroy（文脈がカレントのとき）で消す。ここでは D3D12 の側だけ
    if (handle_) { CloseHandle(handle_); handle_ = nullptr; }
    if (fence_)  { fence_->Release(); fence_ = nullptr; }
    if (dev_)    { dev_->Release(); dev_ = nullptr; }
}

bool DrawOrderFence::create(QOpenGLContext* ctx, quint64 adapterLuid, QString* why)
{
    auto fail = [&](const QString& s) { if (why) *why = s; return false; };
    if (!ctx) return fail("GL の文脈が無い");
    if (!ctx->hasExtension("GL_EXT_semaphore") || !ctx->hasExtension("GL_EXT_semaphore_win32"))
        return fail("GL_EXT_semaphore_win32 が無い");
    if (adapterLuid == 0) return fail("GL の GPU（LUID）が分からない");

    auto gen     = reinterpret_cast<PfnGenSemaphores>(ctx->getProcAddress("glGenSemaphoresEXT"));
    auto import  = reinterpret_cast<PfnImportWin32>(ctx->getProcAddress("glImportSemaphoreWin32HandleEXT"));
    delSemaphores_ = reinterpret_cast<PfnDelSemaphores>(ctx->getProcAddress("glDeleteSemaphoresEXT"));
    semParam_      = reinterpret_cast<PfnSemParamUi64v>(ctx->getProcAddress("glSemaphoreParameterui64vEXT"));
    signal_        = reinterpret_cast<PfnSignalSemaphore>(ctx->getProcAddress("glSignalSemaphoreEXT"));
    if (!gen || !import || !delSemaphores_ || !semParam_ || !signal_) return fail("GL のセマフォの関数が取れない");

    // GL と同じ GPU の D3D12 デバイス（フェンスを作るためだけ）
    IDXGIFactory4* factory = nullptr;
    if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory4), reinterpret_cast<void**>(&factory))))
        return fail("DXGI のファクトリを作れない");
    LUID luid;
    luid.LowPart  = DWORD(adapterLuid & 0xffffffffu);
    luid.HighPart = LONG(adapterLuid >> 32);
    IDXGIAdapter1* adapter = nullptr;
    HRESULT hr = factory->EnumAdapterByLuid(luid, __uuidof(IDXGIAdapter1), reinterpret_cast<void**>(&adapter));
    factory->Release();
    if (FAILED(hr)) return fail("GL の GPU を DXGI で見つけられない");
    hr = D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_11_0, __uuidof(ID3D12Device), reinterpret_cast<void**>(&dev_));
    adapter->Release();
    if (FAILED(hr)) return fail(QString("D3D12 のデバイスを作れない（0x%1）").arg(quint32(hr), 8, 16, QChar('0')));
    hr = dev_->CreateFence(0, D3D12_FENCE_FLAG_SHARED, __uuidof(ID3D12Fence), reinterpret_cast<void**>(&fence_));
    if (FAILED(hr)) return fail("共有のフェンスを作れない");
    HANDLE h = nullptr;
    hr = dev_->CreateSharedHandle(fence_, nullptr, GENERIC_ALL, nullptr, &h);
    if (FAILED(hr) || !h) return fail("フェンスの共有ハンドルを作れない");
    handle_ = h;

    // GL に読み込む（ハンドルの所有はこちらのまま）
    QOpenGLFunctions* gl = ctx->functions();
    while (gl->glGetError() != 0) {}   // 前の誤りを読み捨てる（下の読み込みの成否だけを見る）
    unsigned sem = 0;
    gen(1, &sem);
    if (!sem) return fail("GL のセマフォを作れない");
    import(sem, kGL_HANDLE_TYPE_D3D12_FENCE_EXT, handle_);
    if (gl->glGetError() != 0) {
        delSemaphores_(1, &sem);
        return fail("GL にフェンスを読み込めない（glImportSemaphoreWin32HandleEXT）");
    }
    sem_ = sem;
    next_ = 0;
    last_.store(0);
    return true;
}

void DrawOrderFence::destroy(QOpenGLContext* ctx)
{
    if (sem_ && ctx && delSemaphores_) delSemaphores_(1, &sem_);
    sem_ = 0;
}

quint64 DrawOrderFence::signalAfterDraw()
{
    if (!sem_) return 0;
    const quint64 v = ++next_;
    semParam_(sem_, kGL_D3D12_FENCE_VALUE_EXT, &v);
    signal_(sem_, 0, nullptr, 0, nullptr, nullptr);
    last_.store(v, std::memory_order_release);
    return v;
}
