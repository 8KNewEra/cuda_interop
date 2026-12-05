#include "src/qmlui/glreferenceproc.h"
#include "src/qmlui/perfmeter.h"
#include "src/main/apicheck.h"

#include <QDebug>
#include <QOpenGLContext>
#include <algorithm>

GlReferenceProc::~GlReferenceProc()
{
    releaseTextures();
    outSurfRetire_.destroy();
    if (!ready_ || !QOpenGLContext::currentContext()) return;
    if (curveTex_)  glDeleteTextures(1, &curveTex_);
    if (vbo_)       glDeleteBuffers(1, &vbo_);
    if (ebo_)       glDeleteBuffers(1, &ebo_);
    if (vao_)       glDeleteVertexArrays(1, &vao_);
    if (vboNoFlip_) glDeleteBuffers(1, &vboNoFlip_);
    if (vaoNoFlip_) glDeleteVertexArrays(1, &vaoNoFlip_);
}

bool GlReferenceProc::init()
{
    if (ready_) return true;
    if (!initializeOpenGLFunctions()) {
        qWarning() << "[GlReferenceProc] OpenGL 4.5 の関数を取得できません";
        return false;
    }

    // 1 パス目用（テクスチャ座標を上下反転: CUDA の向き → GL の向き）と 2 パス目以降用（反転しない）。インデックスは共用
    static const float vertices[] = {
        -1.0f, -1.0f, 0.0f, 1.0f,
         1.0f, -1.0f, 1.0f, 1.0f,
         1.0f,  1.0f, 1.0f, 0.0f,
        -1.0f,  1.0f, 0.0f, 0.0f
    };
    static const float verticesNoFlip[] = {
        -1.0f, -1.0f, 0.0f, 0.0f,
         1.0f, -1.0f, 1.0f, 0.0f,
         1.0f,  1.0f, 1.0f, 1.0f,
        -1.0f,  1.0f, 0.0f, 1.0f
    };
    static const GLuint indices[] = { 0, 1, 2, 2, 3, 0 };
    glGenBuffers(1, &ebo_);
    auto makeQuad = [this](GLuint& vao, GLuint& vbo, const float* v, size_t bytes) {
        glGenVertexArrays(1, &vao);
        glBindVertexArray(vao);
        glGenBuffers(1, &vbo);
        glBindBuffer(GL_ARRAY_BUFFER, vbo);
        glBufferData(GL_ARRAY_BUFFER, GLsizeiptr(bytes), v, GL_STATIC_DRAW);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo_);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void*)0);
        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void*)(2 * sizeof(float)));
        glBindVertexArray(0);
        glBindBuffer(GL_ARRAY_BUFFER, 0);
    };
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo_);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof(indices), indices, GL_STATIC_DRAW);
    makeQuad(vao_, vbo_, vertices, sizeof(vertices));
    makeQuad(vaoNoFlip_, vboNoFlip_, verticesNoFlip, sizeof(verticesNoFlip));

    // シェーダ（パスは GLWidget と同じ。作業ディレクトリ基準）
    auto build = [](QOpenGLShaderProgram& p, const char* vert, const char* frag) {
        p.addShaderFromSourceFile(QOpenGLShader::Vertex,   QString("../../project/shaders/") + vert);
        p.addShaderFromSourceFile(QOpenGLShader::Fragment, QString("../../project/shaders/") + frag);
        if (!p.link()) { qWarning() << "[GlReferenceProc] Shader link failed:" << frag << p.log(); return false; }
        return true;
    };
    if (!build(sobelProg_, "sobel.vert", "sobel.frag") || !build(gaussianProg_, "gaussian.vert", "gaussian.frag")
        || !build(averagingProg_, "averaging.vert", "averaging.frag") || !build(colorProg_, "averaging.vert", "colorcorrect.frag"))
        return false;

    auto setup = [this](Shader& s, QOpenGLShaderProgram& p) {
        s.progId            = p.programId();
        s.loc_tex           = glGetUniformLocation(s.progId, "tex");
        s.loc_texelSize     = glGetUniformLocation(s.progId, "texelSize");
        s.loc_filterEnabled = glGetUniformLocation(s.progId, "u_filterEnabled");
        s.loc_radius        = glGetUniformLocation(s.progId, "u_radius");
        s.loc_kernel        = glGetUniformLocation(s.progId, "u_kernel");
    };
    setup(sobel_, sobelProg_);
    setup(gaussian_, gaussianProg_);
    setup(averaging_, averagingProg_);
    setup(color_, colorProg_);
    cl_.brightness = glGetUniformLocation(color_.progId, "u_brightness");
    cl_.contrast   = glGetUniformLocation(color_.progId, "u_contrast");
    cl_.shadows    = glGetUniformLocation(color_.progId, "u_shadows");
    cl_.highlights = glGetUniformLocation(color_.progId, "u_highlights");
    cl_.gamma      = glGetUniformLocation(color_.progId, "u_gamma");
    cl_.saturation = glGetUniformLocation(color_.progId, "u_saturation");
    cl_.toneOn     = glGetUniformLocation(color_.progId, "u_toneOn");
    cl_.rgbOn      = glGetUniformLocation(color_.progId, "u_rgbOn");
    cl_.gain       = glGetUniformLocation(color_.progId, "u_gain");
    cl_.wb         = glGetUniformLocation(color_.progId, "u_wb");
    cl_.curveOn    = glGetUniformLocation(color_.progId, "u_curveOn");
    cl_.curveTex   = glGetUniformLocation(color_.progId, "u_curve");
    cl_.offset     = glGetUniformLocation(color_.progId, "u_offset");
    cl_.rgbGamma   = glGetUniformLocation(color_.progId, "u_rgbGamma");
    gMode_          = glGetUniformLocation(gaussian_.progId, "u_mode");
    gAmount_        = glGetUniformLocation(gaussian_.progId, "u_amount");
    sobelMode_      = glGetUniformLocation(sobel_.progId, "u_mode");
    sobelThreshold_ = glGetUniformLocation(sobel_.progId, "u_threshold");
    sobelColor_     = glGetUniformLocation(sobel_.progId, "u_peakColor");

    outSurfRetire_.init(CudaObjRetireRing::SURFACE);
    ready_ = true;
    return true;
}

// 値は ProcParams（作り方は procparams.cpp。CUDA 版と同じ値を使う）
void GlReferenceProc::setParams(const ProcParams& p)
{
    if (!ready_) return;
    glUseProgram(gaussian_.progId);
    glUniform1i(gaussian_.loc_filterEnabled, p.gaussianOn);
    if (gMode_ >= 0)   glUniform1i(gMode_, p.gaussianMode);
    if (gAmount_ >= 0) glUniform1f(gAmount_, p.sharpenAmount);
    glUseProgram(sobel_.progId);
    glUniform1i(sobel_.loc_filterEnabled, p.sobelOn);
    if (sobelMode_ >= 0)      glUniform1i(sobelMode_, p.sobelMode);
    if (sobelThreshold_ >= 0) glUniform1f(sobelThreshold_, p.peakThreshold);
    if (sobelColor_ >= 0)     glUniform3fv(sobelColor_, 1, p.peakColor);
    glUseProgram(averaging_.progId);
    glUniform1i(averaging_.loc_filterEnabled, p.averagingOn);

    glUseProgram(color_.progId);
    glUniform1i(color_.loc_filterEnabled, 1);
    glUniform1f(cl_.brightness, p.brightness);
    glUniform1f(cl_.contrast,   p.contrast);
    glUniform1f(cl_.shadows,    p.shadows);
    glUniform1f(cl_.highlights, p.highlights);
    glUniform1f(cl_.gamma,      p.gamma);
    glUniform1f(cl_.saturation, p.saturation);
    glUniform1i(cl_.toneOn, p.toneOn);
    glUniform1i(cl_.rgbOn,  p.rgbOn);
    glUniform3fv(cl_.gain, 1, p.gain);
    glUniform3fv(cl_.wb, 1, p.wb);
    glUniform3fv(cl_.offset, 1, p.offset);
    glUniform3fv(cl_.rgbGamma, 1, p.rgbGamma);
    // トーンカーブ：合成済みの 256 段の表（RGB 全体 → 各チャンネル）を 1D テクスチャ（ユニット 2）へ
    glUniform1i(cl_.curveOn, p.curveOn);
    glUniform1i(cl_.curveTex, 2);
    if (p.curveOn && p.curve.size() == 256 * 3) {
        if (!curveTex_) {
            glGenTextures(1, &curveTex_);
            glBindTexture(GL_TEXTURE_1D, curveTex_);
            glTexParameteri(GL_TEXTURE_1D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_1D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_1D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            glTexImage1D(GL_TEXTURE_1D, 0, GL_RGB32F, 256, 0, GL_RGB, GL_FLOAT, nullptr);
        }
        glBindTexture(GL_TEXTURE_1D, curveTex_);
        glTexSubImage1D(GL_TEXTURE_1D, 0, 0, 256, GL_RGB, GL_FLOAT, p.curve.data());
        glBindTexture(GL_TEXTURE_1D, 0);
    }

    // ガウシアン / 平均化の係数（未設定ならシェーダの固定カーネルのまま）
    auto put = [this](const Shader& s, const FilterTaps& d) {
        if (s.loc_radius < 0 || d.size <= 0) return;
        glUseProgram(s.progId);
        glUniform1i(s.loc_radius, d.size / 2);
        if (s.loc_kernel >= 0) glUniform1fv(s.loc_kernel, 81, d.k);
    };
    put(gaussian_, p.gaussian);
    put(averaging_, p.averaging);
    glUseProgram(0);
}

void GlReferenceProc::setTexelSize()
{
    const Shader* all[] = { &gaussian_, &sobel_, &averaging_, &color_ };
    for (const Shader* s : all) {
        glUseProgram(s->progId);
        glUniform1i(s->loc_tex, 0);
        glUniform2f(s->loc_texelSize, 1.0f / w_, 1.0f / h_);
    }
    glUseProgram(0);
}

bool GlReferenceProc::ensureTextures(int w, int h, bool rgba16)
{
    if (inTex_ && w == w_ && h == h_ && rgba16 == rgba16_) return true;
    releaseTextures();
    w_ = w; h_ = h; rgba16_ = rgba16;
    auto makeTex = [this](GLuint& t) {
        glGenTextures(1, &t);
        glBindTexture(GL_TEXTURE_2D, t);
        glTexImage2D(GL_TEXTURE_2D, 0, rgba16_ ? GL_RGBA16 : GL_RGBA8, w_, h_, 0, GL_RGBA,
                     rgba16_ ? GL_UNSIGNED_SHORT : GL_UNSIGNED_BYTE, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        // 端の外は端の画素を伸ばす（畳み込みが反対側の端を混ぜない。CUDA 版と同じ扱い）
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glBindTexture(GL_TEXTURE_2D, 0);
    };
    auto makeFbo = [this](GLuint& f, GLuint t) {
        glGenFramebuffers(1, &f);
        glBindFramebuffer(GL_FRAMEBUFFER, f);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t, 0);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
    };
    while (glGetError() != GL_NO_ERROR) {}
    makeTex(inTex_);
    makeTex(fboTex_);  makeFbo(fbo_, fboTex_);
    makeTex(tempTex_); makeFbo(tempFbo_, tempTex_);
    if (glGetError() == GL_OUT_OF_MEMORY) {
        qWarning() << "[GlReferenceProc] GL 版のテクスチャを作れない（表示用 GPU のメモリ不足）";
        releaseTextures();
        return false;
    }
    if (!CUDA_OK(cudaGraphicsGLRegisterImage(&inRes_, inTex_, GL_TEXTURE_2D, cudaGraphicsRegisterFlagsWriteDiscard))
        || !CUDA_OK(cudaGraphicsGLRegisterImage(&outRes_, fboTex_, GL_TEXTURE_2D, cudaGraphicsRegisterFlagsSurfaceLoadStore))) {
        releaseTextures();
        return false;
    }
    setTexelSize();
    return true;
}

void GlReferenceProc::releaseTextures()
{
    outSurfRetire_.drain();
    if (inRes_)  { CUDA_OK(cudaGraphicsUnregisterResource(inRes_));  inRes_ = nullptr; }
    if (outRes_) { CUDA_OK(cudaGraphicsUnregisterResource(outRes_)); outRes_ = nullptr; }
    if (QOpenGLContext::currentContext()) {
        const GLuint tex[] = { inTex_, fboTex_, tempTex_ };
        for (GLuint t : tex) if (t) glDeleteTextures(1, &t);
        const GLuint fbs[] = { fbo_, tempFbo_ };
        for (GLuint f : fbs) if (f) glDeleteFramebuffers(1, &f);
    }
    inTex_ = fboTex_ = tempTex_ = fbo_ = tempFbo_ = 0;
    w_ = h_ = 0;
}

bool GlReferenceProc::upload(cudaArray_t in, int w, int h, bool rgba16, cudaStream_t s)
{
    if (!ready_ || !in || !ensureTextures(w, h, rgba16)) return false;
    if (!CUDA_OK(cudaGraphicsMapResources(1, &inRes_, s))) return false;
    cudaArray_t dst = nullptr;
    bool ok = CUDA_OK(cudaGraphicsSubResourceGetMappedArray(&dst, inRes_, 0, 0));
    if (ok) {
        // array どうしのコピーをストリームに積む（cudaMemcpy2DArrayToArray はストリームを取れない）。大きさは要素の数
        cudaMemcpy3DParms cp = {};
        cp.srcArray = in;
        cp.dstArray = dst;
        cp.extent   = make_cudaExtent(size_t(w), size_t(h), 1);
        cp.kind     = cudaMemcpyDeviceToDevice;
        ok = CUDA_OK(cudaMemcpy3DAsync(&cp, s));
    }
    ok = CUDA_OK(cudaGraphicsUnmapResources(1, &inRes_, s)) && ok;
    return ok;
}

// シェーダで入力テクスチャ → fbo（fbo / tempfbo を交互に使い、最後のパスが fbo に着地する）
void GlReferenceProc::process(const ProcParams& p, PerfMeter& perf)
{
    if (!ready_ || !inTex_) return;
    const Shader* passes[4];
    int nPass = 0;
    // 処理パスの順: colorcorrect → gaussian → sobel → averaging（ON のものだけ。補正後の画でエッジ・ぼかしを見る）
    if (p.colorPass())   passes[nPass++] = &color_;
    if (p.gaussianOn)    passes[nPass++] = &gaussian_;
    if (p.sobelOn)       passes[nPass++] = &sobel_;
    if (p.averagingOn)   passes[nPass++] = &averaging_;
    // 全部 OFF のときは素通し 1 パス（u_filterEnabled=0）
    if (nPass == 0) passes[nPass++] = &averaging_;

    // トーンカーブの表はユニット 2 に置いておく（色補正のパスが読む）
    if (curveTex_) {
        glActiveTexture(GL_TEXTURE2);
        glBindTexture(GL_TEXTURE_1D, curveTex_);
    }
    GLuint srcTex = inTex_;
    bool   toFbo  = ((nPass % 2) == 1);   // 最終パスが fbo に着地するように開始側を決める
    perf.glMark(this, PerfMeter::FilterBegin);
    for (int i = 0; i < nPass; i++) {
        glBindFramebuffer(GL_FRAMEBUFFER, toFbo ? fbo_ : tempFbo_);
        glViewport(0, 0, w_, h_);
        glClear(GL_COLOR_BUFFER_BIT);
        glUseProgram(passes[i]->progId);
        // 上下反転は 1 パス目（CUDA の向き → GL の向き）だけ。texelSize.y の符号も合わせる
        glBindVertexArray(i == 0 ? vao_ : vaoNoFlip_);
        glUniform2f(passes[i]->loc_texelSize, 1.0f / w_, (i == 0 ? 1.0f : -1.0f) / h_);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, srcTex);
        glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_INT, nullptr);
        srcTex = toFbo ? fboTex_ : tempTex_;
        toFbo  = !toFbo;
    }
    perf.glMark(this, PerfMeter::FilterEnd);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glBindVertexArray(0);
    glUseProgram(0);
    glBindTexture(GL_TEXTURE_2D, 0);
    if (curveTex_) {
        glActiveTexture(GL_TEXTURE2);
        glBindTexture(GL_TEXTURE_1D, 0);
        glActiveTexture(GL_TEXTURE0);
    }
}

bool GlReferenceProc::mapResult(cudaStream_t s, procgpu::Image& out)
{
    out = procgpu::Image{};
    if (!outRes_ || !CUDA_OK(cudaGraphicsMapResources(1, &outRes_, s))) return false;
    cudaArray_t a = nullptr;
    cudaSurfaceObject_t surf = 0;
    if (CUDA_OK(cudaGraphicsSubResourceGetMappedArray(&a, outRes_, 0, 0))) {
        cudaResourceDesc rd = {};
        rd.resType = cudaResourceTypeArray;
        rd.res.array.array = a;
        if (!CUDA_OK(cudaCreateSurfaceObject(&surf, &rd))) surf = 0;
    }
    if (!surf) {
        CUDA_OK(cudaGraphicsUnmapResources(1, &outRes_, s));
        return false;
    }
    // surface は「この map で得た array」から毎回作り、ストリームが使い終えてから消す
    outSurfSlot_ = outSurfRetire_.acquire();
    outSurfRetire_.store(outSurfSlot_, surf);
    out.surf  = surf;
    out.flipY = 1;   // fbo は GL の向き（画像の上の行が一番下）
    return true;
}

void GlReferenceProc::unmapResult(cudaStream_t s)
{
    if (outSurfSlot_ >= 0) outSurfRetire_.retire(outSurfSlot_, s);
    outSurfSlot_ = -1;
    if (outRes_) CUDA_OK(cudaGraphicsUnmapResources(1, &outRes_, s));
}
