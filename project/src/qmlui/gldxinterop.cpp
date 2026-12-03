#include "src/qmlui/gldxinterop.h"

#include <QOpenGLContext>
#include <QOpenGLFunctions>
#include <QDebug>
#include <cstring>

namespace {
constexpr unsigned kGL_TEXTURE_2D = 0x0DE1;
constexpr unsigned kWGL_ACCESS_WRITE_DISCARD_NV = 0x0002;   // GL は書くだけ（前の中身は捨ててよい）
constexpr unsigned kGL_DEVICE_LUID_EXT = 0x9599;
using PfnGetUnsignedBytev = void (QOPENGLF_APIENTRYP)(unsigned, unsigned char*);
}

quint64 GlDxInterop::glAdapterLuid(QOpenGLContext* ctx)
{
    if (!ctx || !ctx->hasExtension("GL_EXT_memory_object_win32")) return 0;
    auto f = reinterpret_cast<PfnGetUnsignedBytev>(ctx->getProcAddress("glGetUnsignedBytevEXT"));
    if (!f) return 0;
    unsigned char b[8] = {};
    f(kGL_DEVICE_LUID_EXT, b);
    quint64 luid = 0;
    std::memcpy(&luid, b, sizeof(luid));
    return luid;
}

GlDxInterop::~GlDxInterop()
{
    close();
}

bool GlDxInterop::loadFunctions(QOpenGLContext* ctx)
{
    openDevice_       = reinterpret_cast<PfnOpenDevice>(ctx->getProcAddress("wglDXOpenDeviceNV"));
    closeDevice_      = reinterpret_cast<PfnCloseDevice>(ctx->getProcAddress("wglDXCloseDeviceNV"));
    registerObject_   = reinterpret_cast<PfnRegisterObject>(ctx->getProcAddress("wglDXRegisterObjectNV"));
    unregisterObject_ = reinterpret_cast<PfnUnregisterObject>(ctx->getProcAddress("wglDXUnregisterObjectNV"));
    lockObjects_      = reinterpret_cast<PfnLockObjects>(ctx->getProcAddress("wglDXLockObjectsNV"));
    unlockObjects_    = reinterpret_cast<PfnLockObjects>(ctx->getProcAddress("wglDXUnlockObjectsNV"));
    return openDevice_ && closeDevice_ && registerObject_ && unregisterObject_ && lockObjects_ && unlockObjects_;
}

bool GlDxInterop::open(QOpenGLContext* ctx, ID3D11Device* device, QString* error)
{
    auto fail = [error](const QString& m) { if (error) *error = m; return false; };
    ctx_ = ctx;
    if (!loadFunctions(ctx)) return fail("WGL_NV_DX_interop2 が無い");
    device_ = openDevice_(device);
    if (!device_) return fail("wglDXOpenDeviceNV に失敗（GL と D3D11 の GPU が違うと失敗する）");
    return true;
}

void GlDxInterop::close()
{
    detach();
    if (glTex_ && ctx_ && QOpenGLContext::currentContext()) {
        QOpenGLContext::currentContext()->functions()->glDeleteTextures(1, &glTex_);
        glTex_ = 0;
    }
    if (device_) { closeDevice_(device_); device_ = nullptr; }
}

bool GlDxInterop::attach(ID3D11Texture2D* texture)
{
    detach();
    if (!device_ || !texture) return false;
    if (!glTex_) QOpenGLContext::currentContext()->functions()->glGenTextures(1, &glTex_);
    object_ = registerObject_(device_, texture, glTex_, kGL_TEXTURE_2D, kWGL_ACCESS_WRITE_DISCARD_NV);
    if (!object_) qWarning() << "[present] wglDXRegisterObjectNV に失敗";
    return object_ != nullptr;
}

void GlDxInterop::detach()
{
    if (object_) { unregisterObject_(device_, object_); object_ = nullptr; }
}

bool GlDxInterop::lock()
{
    if (!object_) return false;
    if (!lockObjects_(device_, 1, &object_)) {
        qWarning() << "[present] wglDXLockObjectsNV に失敗";
        return false;
    }
    return true;
}

bool GlDxInterop::unlock()
{
    if (!object_) return false;
    if (!unlockObjects_(device_, 1, &object_)) {
        qWarning() << "[present] wglDXUnlockObjectsNV に失敗";
        return false;
    }
    return true;
}
