#ifndef GLREFERENCEPROC_H
#define GLREFERENCEPROC_H

// ==============================================================
// GlReferenceProc: 処理パスの GL 版（シェーダ。CUDA 版と比べるためだけに残している。docs/IMG_PROCESS_CORE.md 5.5）
//   CUDA_VIEWER_PROC = gl     : 処理後の画像を GL 版で作る（結果を全解像度の処理後へ写す）
//                    = compare: CUDA 版で作り、GL 版の結果との差をログへ（[proc-compare]）
//   既定（cuda）では作らない。表示・ヒストグラムなどは処理後の画像（CUDA の array）から作るので、GL 版でも同じ流れ。
//   1 コマの流れ（engine の GL コンテキストで。CUDA は変換のストリーム）:
//     upload : 処理前（FrameStore の入力）→ GL の入力テクスチャへ写す（map → array のコピー → unmap）
//     process: シェーダで入力テクスチャ → fbo（fbo / tempfbo を交互に。最後のパスが fbo に着地する）
//     mapResult / unmapResult: fbo を CUDA で読む（GL の向き = 画像の上の行が一番下。Image::flipY = 1）
//   順番は map / unmap の約束で決まる（unmap の後の GL はそれまでの CUDA の後、map の後の CUDA はそれまでの GL の後）
//   いずれ（処理まわりで問題が出なければ）消す
// ==============================================================

#include "src/imageprocess/procparams.h"
#include "cuda_kernels/proc_filters.h"   // procgpu::Image
#include "src/main/glwidget.h"           // CudaObjRetireRing

#include <QOpenGLFunctions_4_5_Core>
#include <QOpenGLShaderProgram>
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>

class PerfMeter;

class GlReferenceProc : protected QOpenGLFunctions_4_5_Core
{
public:
    GlReferenceProc() = default;
    ~GlReferenceProc();   // 呼ぶ側が engine の GL コンテキストを current にしておく（できなければ GL の名前は残る）

    // シェーダ・頂点（engine の GL コンテキストが current で）。失敗したら false（GL 版は使えない）
    bool init();
    // 処理パスの値（ON/OFF・係数・トーンカーブ）を uniform へ。値が変わったときに呼ぶ
    void setParams(const ProcParams& p);
    // 処理前（全解像度の入力の array）を GL の入力テクスチャへ写す。大きさ・形式が変わればテクスチャを作り直す
    bool upload(cudaArray_t in, int w, int h, bool rgba16, cudaStream_t s);
    // シェーダで入力テクスチャ → fbo（perf は FilterBegin / FilterEnd の GL タイムスタンプ）
    void process(const ProcParams& p, PerfMeter& perf);
    // fbo を CUDA で読めるようにする（out は surface、flipY = 1）。読み終えたら unmapResult
    bool mapResult(cudaStream_t s, procgpu::Image& out);
    void unmapResult(cudaStream_t s);
    // テクスチャを放す（ファイルの後始末。シェーダは残す）
    void releaseTextures();
    qint64 bytes() const { return w_ > 0 ? 3LL * w_ * h_ * (rgba16_ ? 8 : 4) : 0; }

private:
    bool ensureTextures(int w, int h, bool rgba16);
    void setTexelSize();

    bool ready_ = false;
    int  w_ = 0, h_ = 0;
    bool rgba16_ = false;

    GLuint inTex_ = 0;                        // 入力テクスチャ
    GLuint fbo_ = 0, fboTex_ = 0;             // 最後のパスが書く
    GLuint tempFbo_ = 0, tempTex_ = 0;        // パスの間
    GLuint curveTex_ = 0;                     // トーンカーブの対応表（1D、256×RGB）
    GLuint vao_ = 0, vbo_ = 0, ebo_ = 0;      // 1 パス目（上下反転: CUDA の向き → GL の向き）
    GLuint vaoNoFlip_ = 0, vboNoFlip_ = 0;    // 2 パス目以降

    cudaGraphicsResource* inRes_  = nullptr;  // 入力テクスチャ（CUDA が書く）
    cudaGraphicsResource* outRes_ = nullptr;  // fbo のテクスチャ（CUDA が surface で読む）
    CudaObjRetireRing outSurfRetire_;         // mapResult で作った surface（ストリームが使い終えてから消す）
    int  outSurfSlot_ = -1;

    struct Shader {
        GLuint progId = 0;
        GLint loc_tex = -1, loc_texelSize = -1, loc_filterEnabled = -1, loc_radius = -1, loc_kernel = -1;
    };
    QOpenGLShaderProgram colorProg_, gaussianProg_, sobelProg_, averagingProg_;
    Shader color_, gaussian_, sobel_, averaging_;
    struct ColorLocs { GLint toneOn = -1, brightness = -1, contrast = -1, shadows = -1, highlights = -1, gamma = -1,
                       rgbOn = -1, wb = -1, gain = -1, curveOn = -1, curveTex = -1, offset = -1, rgbGamma = -1, saturation = -1; } cl_;
    GLint gMode_ = -1, gAmount_ = -1;                       // ガウシアン：ぼかし / シャープ化
    GLint sobelMode_ = -1, sobelThreshold_ = -1, sobelColor_ = -1;
};

#endif // GLREFERENCEPROC_H
