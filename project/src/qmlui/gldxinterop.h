#ifndef GLDXINTEROP_H
#define GLDXINTEROP_H

// ==============================================================
// GlDxInterop（Windows のみ。WGL_NV_DX_interop2）
//
//   責任: D3D11 のテクスチャを GL のテクスチャとして使えるようにすること。
//     ・open: D3D11 デバイスを GL に開く（GL と D3D11 が同じ GPU でないと失敗する）
//     ・attach: D3D11 のテクスチャを GL のテクスチャ（glTexture）として登録する（前の登録は外す）
//     ・lock / unlock: GL が書く間だけ lock する。unlock で D3D11 側に戻る（GPU の同期はドライバが取る）
//   どの関数も、open に渡した GL の文脈（か、それと共有している文脈）がカレントのときに呼ぶこと
// ==============================================================

#include <QtGlobal>
#include <QString>

class QOpenGLContext;
struct ID3D11Device;
struct ID3D11Texture2D;

class GlDxInterop
{
public:
    // GL が動いている GPU の LUID（GL_EXT_memory_object_win32）。分からなければ 0。D3D11 を同じ GPU で作るため
    static quint64 glAdapterLuid(QOpenGLContext* ctx);

    GlDxInterop() = default;
    ~GlDxInterop();
    GlDxInterop(const GlDxInterop&) = delete;
    GlDxInterop& operator=(const GlDxInterop&) = delete;

    bool open(QOpenGLContext* ctx, ID3D11Device* device, QString* error);
    void close();

    bool attach(ID3D11Texture2D* texture);
    void detach();
    unsigned glTexture() const { return glTex_; }

    bool lock();
    bool unlock();   // false = D3D11 側に戻せなかった（その描画は出さない）

private:
    bool loadFunctions(QOpenGLContext* ctx);

    QOpenGLContext* ctx_ = nullptr;
    void*    device_ = nullptr;     // wglDXOpenDeviceNV のハンドル
    void*    object_ = nullptr;     // wglDXRegisterObjectNV のハンドル
    unsigned glTex_ = 0;

    // WGL_NV_DX_interop2 の関数（wglGetProcAddress）
    using PfnOpenDevice       = void* (__stdcall*)(void*);
    using PfnCloseDevice      = int   (__stdcall*)(void*);
    using PfnRegisterObject   = void* (__stdcall*)(void*, void*, unsigned, unsigned, unsigned);
    using PfnUnregisterObject = int   (__stdcall*)(void*, void*);
    using PfnLockObjects      = int   (__stdcall*)(void*, int, void**);
    PfnOpenDevice       openDevice_ = nullptr;
    PfnCloseDevice      closeDevice_ = nullptr;
    PfnRegisterObject   registerObject_ = nullptr;
    PfnUnregisterObject unregisterObject_ = nullptr;
    PfnLockObjects      lockObjects_ = nullptr;
    PfnLockObjects      unlockObjects_ = nullptr;
};

#endif // GLDXINTEROP_H
