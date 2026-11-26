#include "src/qmlui/videoengine.h"
#include "src/qmlui/tonecurve.h"

#include <QDebug>
#include <QDir>
#include <QFileInfo>
#include <QFile>
#include <QTextStream>
#include <QQuickWindow>
#include <QCoreApplication>
#include <QEvent>
#include "src/qmlui/vblankclock.h"
#include "src/qmlui/presenttimeline.h"
#ifdef Q_OS_WIN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dwmapi.h>      // DwmGetCompositionTimingInfo（表示の計測。実際の vblank）
#endif
#include <QThread>
#include <QThreadPool>
#include <QRunnable>
#include <QOpenGLExtraFunctions>
#include <QVariantList>
#include <stdexcept>
#include <cmath>
#include <algorithm>
#include <utility>
#include <thread>
#include <gpuimg/gpuimg.hpp>
#include <QLoggingCategory>
#include <QKeyEvent>

// 診断: 拍・入れ替えの記録（QT_LOGGING_RULES="cuda.pacing=true"。qt.scenegraph.renderloop と並べて読む）
Q_LOGGING_CATEGORY(lcPacing, "cuda.pacing", QtWarningMsg)

// 診断: engine（GUI スレッド）と Qt の描画スレッドの GL の処理を交互にする（CUDA_VIEWER_GL_SERIALIZE）
//   0 = しない（既定）、1 = 描画スレッドの描画（beforeRendering〜afterRendering）と engine の処理を交互に、
//   2 = swap も含めて交互に（beforeRendering〜frameSwapped。basic と同じ並び。fps は落ちる）
//   10bit のウィンドウのちらつき（threaded にしてから出る。main ブランチの basic では出ない）の切り分け用
static QMutex s_glSerialMutex;
static int glSerializeMode()
{
    static const int mode = [] {
        bool ok = false;
        const int v = qEnvironmentVariable("CUDA_VIEWER_GL_SERIALIZE").trimmed().toInt(&ok);
        const int m = ok ? std::clamp(v, 0, 2) : 0;
        if (m) qDebug().noquote() << QString("[VideoEngine] GL の処理を交互にする: %1（CUDA_VIEWER_GL_SERIALIZE。診断用）")
                                     .arg(m == 1 ? "描画と engine" : "描画・swap と engine");
        return m;
    }();
    return mode;
}
namespace {
struct EngineGlSerialLock {   // engine（GUI スレッド）の GL の処理の間
    bool held = false;
    explicit EngineGlSerialLock() { if (glSerializeMode() > 0) { s_glSerialMutex.lock(); held = true; } }
    ~EngineGlSerialLock() {
        if (!held) return;
        if (QOpenGLContext* cur = QOpenGLContext::currentContext()) cur->functions()->glFlush();   // 持っている間に GPU へ出す
        s_glSerialMutex.unlock();
    }
};
}

// swap の排他: 描画スレッドの swap（afterRendering の終わり〜frameSwapped）と、engine（GUI スレッド）の GL の処理を重ねない。
//   threaded の描画で、描画スレッドが swap（NVIDIA の OpenGL を DXGI のスワップチェーン経由で出す経路）している最中に engine が
//   GL を呼ぶと、重い処理（16K のガウシアン 9x9）のときに UI の上に映像が重なる絵が出ていた（ちらつき）。
//   切り分け: basic（1 スレッド）と CUDA_VIEWER_GL_SERIALIZE=2（swap も含めて交互）で消え、=1（描画だけ交互）では消えない。
//   GPU の負荷・GL を積む順番（帯に分ける・upload を遅らせる）・ドライバの待ち行列（glFinish）では変わらなかった。
//   また swap 中の engine の GL は vblank まで（約 16ms）止められていた（CSV の up_fbo_ms の 16ms）。
//   GUI スレッドは swap の最中に upload を始めない（PlayerController::tryPresent が swapReturned まで見送る）ので、
//   錠で待つのは描画スレッドが engine の upload（約 0.5ms）を待つ側だけ。vsync オンだけ。CUDA_VIEWER_SWAP_EXCLUSIVE=0 で切る（診断）
static QRecursiveMutex s_swapMutex;
static std::atomic<bool> s_presentOnGuiThread{false};

void VideoEngine::setPresentOnGuiThread(bool on)
{
    s_presentOnGuiThread.store(on);
}

bool VideoEngine::swapExclusive()
{
    // 自前の表示（描画も GUI スレッド）では描画スレッドが無いので排他は要らない。使うと、拍（kickPresent）がその場で描いて
    //   swap 中の印が立ったまま swapReturned → tryPresent が来て、次のコマを毎回見送り映像が止まっていた
    if (s_presentOnGuiThread.load()) return false;
    static const bool on = [] {
        bool ok = false;
        const int v = qEnvironmentVariableIntValue("CUDA_VIEWER_SWAP_EXCLUSIVE", &ok);
        const bool r = !(ok && v == 0);
        if (!r) qDebug() << "[VideoEngine] swap の排他を使わない（CUDA_VIEWER_SWAP_EXCLUSIVE=0。診断用）";
        return r;
    }();
    // 診断の GL_SERIALIZE（描画と engine を別の錠で交互にする）とは一緒に使わない（錠を 2 つ逆の順に取り合って固まった）
    return on && g_vsync_paced && glSerializeMode() == 0;
}
namespace {
struct EngineSwapLock {   // engine（GUI スレッド）の GL の処理の間。描画スレッドの swap が終わるまで待つ（普通は待たない）
    bool held = false;
    EngineSwapLock() {
        if (!VideoEngine::swapExclusive()) return;
        held = s_swapMutex.tryLock(100);   // 描画スレッドが止まっていても固まらない
        if (!held) {
            static int warned = 0;
            if (warned++ < 3) qWarning() << "[VideoEngine] swap の排他: 100ms 待っても swap が終わらないので進める";
        }
    }
    ~EngineSwapLock() { if (held) s_swapMutex.unlock(); }
    EngineSwapLock(const EngineSwapLock&) = delete;
    EngineSwapLock& operator=(const EngineSwapLock&) = delete;
};
}

VideoEngine* VideoEngine::s_instance = nullptr;

// 画像保存の形式（GLWidget の同名関数と同じ）
static gpuimg::EncodeParams makeScreenshotParams(QString& ext)
{
    gpuimg_compression level = GPUIMG_COMPRESSION_FAST;
    if (g_AppSettings.screenshot_mode == "normal")    level = GPUIMG_COMPRESSION_NORMAL;
    else if (g_AppSettings.screenshot_mode == "high") level = GPUIMG_COMPRESSION_HIGH;

    if (g_AppSettings.screenshot_format == "tiff") {
        ext = "tif";
        gpuimg::EncodeParams p(GPUIMG_FORMAT_TIFF);
        if (g_AppSettings.screenshot_tiff_compression == "none") p.tiffUncompressed();
        else                                                       p.tiffDeflate().compressionLevel(level);
        return p;
    }
    if (g_AppSettings.screenshot_format == "bmp") {
        ext = "bmp";
        return gpuimg::EncodeParams(GPUIMG_FORMAT_BMP);
    }
    if (g_AppSettings.screenshot_format == "jpg") {
        ext = "jpg";
        return gpuimg::EncodeParams(GPUIMG_FORMAT_JPEG)
            .jpegQuality(g_AppSettings.screenshot_jpeg_quality)
            .jpegSubsampling(g_AppSettings.screenshot_jpeg_subsampling.toInt());
    }
    ext = "png";
    gpuimg::EncodeParams p(GPUIMG_FORMAT_PNG);
    p.compressionLevel(level);
    return p;
}

VideoEngine::VideoEngine(QObject* parent)
    : QObject(parent)
{
    s_instance = this;
    CUDA_IMG_Proc = new CUDA_ImageProcess();
}

VideoEngine::~VideoEngine()
{
    waitScreenshotSaved();
    screenshotEncoder.reset();

    if (save_encoder) {
        delete save_encoder;
        save_encoder = nullptr;
    }

    const bool current = makeCurrent();
    perf_.destroy(current ? this : nullptr);   // GL のクエリと CUDA のイベント

    // surface / texture object は unregister より先に破棄する
    inputSurfRetire.destroy();
    fboTexRetire.destroy();

    if (cudaResource1)           { cudaGraphicsUnregisterResource(cudaResource1);           cudaResource1 = nullptr; }
    if (cudaResource2)           { cudaGraphicsUnregisterResource(cudaResource2);           cudaResource2 = nullptr; }
    if (cudaResource_screenshot) { cudaGraphicsUnregisterResource(cudaResource_screenshot); cudaResource_screenshot = nullptr; }
    // 表の組（描画スレッドはもう止まっている。QML を先に破棄している）
    if (front_.res)              { cudaGraphicsUnregisterResource(front_.res);              front_.res = nullptr; }
    if (front_.resShot)          { cudaGraphicsUnregisterResource(front_.resShot);          front_.resShot = nullptr; }

    if (interop_stream) { cudaStreamSynchronize(interop_stream); cudaStreamDestroy(interop_stream); interop_stream = nullptr; }
    if (pickEvent_) { cudaEventDestroy(pickEvent_); pickEvent_ = nullptr; }
    if (h_pick_)    { cudaFreeHost(h_pick_);        h_pick_ = nullptr; }
    if (encode_gl_event) { cudaEventDestroy(encode_gl_event); encode_gl_event = nullptr; }
    for (int i = 0; i < kMaxFramesInFlight; i++) {
        if (frameDone[i]) { cudaEventDestroy(frameDone[i]); frameDone[i] = nullptr; }
        frameDoneValid[i] = false;
    }
    if (screenshotStream) { cudaStreamSynchronize(screenshotStream); cudaStreamDestroy(screenshotStream); screenshotStream = nullptr; }

    if (d_cudaScreenshot) { cudaFree(d_cudaScreenshot); d_cudaScreenshot = nullptr; }

    if (current) {
        {
            QMutexLocker lock(&fenceMutex_);
            if (frameFence_)       { glDeleteSync(frameFence_);       frameFence_ = nullptr; }
            if (displayDoneFence_) { glDeleteSync(displayDoneFence_); displayDoneFence_ = nullptr; }
            if (backFreeFence_)    { glDeleteSync(backFreeFence_);    backFreeFence_ = nullptr; }
        }
        for (const RetiredGl& r : retiredGl_) if (r.tex) glDeleteTextures(1, &r.tex);
        retiredGl_.clear();
        if (front_.fboTex)  glDeleteTextures(1, &front_.fboTex);
        if (front_.tempTex) glDeleteTextures(1, &front_.tempTex);
        if (front_.histTex) glDeleteTextures(1, &front_.histTex);
        if (front_.fbo)     glDeleteFramebuffers(1, &front_.fbo);
        if (front_.tempfbo) glDeleteFramebuffers(1, &front_.tempfbo);
        if (front_.histFbo) glDeleteFramebuffers(1, &front_.histFbo);
        if (inputTextureID) glDeleteTextures(1, &inputTextureID);
        if (fboTextureID)   glDeleteTextures(1, &fboTextureID);
        if (tempTextureID)  glDeleteTextures(1, &tempTextureID);
        if (histTextureID)  glDeleteTextures(1, &histTextureID);
        if (fbo)            glDeleteFramebuffers(1, &fbo);
        if (tempfbo)        glDeleteFramebuffers(1, &tempfbo);
        if (histFbo)        glDeleteFramebuffers(1, &histFbo);
        if (curveTexID)     glDeleteTextures(1, &curveTexID);
        if (vbo_hist)       glDeleteBuffers(1, &vbo_hist);
        if (histSsbo_)      glDeleteBuffers(1, &histSsbo_);
        for (int i = 0; i < kHistReadSlots; i++) {
            if (histReadFence_[i]) { glDeleteSync(histReadFence_[i]); histReadFence_[i] = nullptr; }
            if (histReadBuf_[i])   { glDeleteBuffers(1, &histReadBuf_[i]); histReadBuf_[i] = 0; }
        }
        if (curHistQs_) glDeleteQueries(1, &curHistQs_);
        if (curHistQe_) glDeleteQueries(1, &curHistQe_);
        for (const GpuQ& q : gpuQs_) deleteGpuQ(q);
        gpuQs_.clear();
        if (vbo)            glDeleteBuffers(1, &vbo);
        if (ebo)            glDeleteBuffers(1, &ebo);
        if (vao)            glDeleteVertexArrays(1, &vao);
        if (vboNoFlip)      glDeleteBuffers(1, &vboNoFlip);
        if (vaoNoFlip)      glDeleteVertexArrays(1, &vaoNoFlip);
        Sobel_program.removeAllShaders();
        Gaussian_program.removeAllShaders();
        Averaging_program.removeAllShaders();
        Color_program.removeAllShaders();
        Zebra_program.removeAllShaders();
        doneCurrent();
    }

    delete CUDA_IMG_Proc;
    CUDA_IMG_Proc = nullptr;

    if (s_instance == this) s_instance = nullptr;
    qDebug() << "VideoEngine: Destructor called";
}

bool VideoEngine::makeCurrent()
{
    if (!ctx_ || !surface_) return false;
    if (QOpenGLContext::currentContext() == ctx_) return true;
    return ctx_->makeCurrent(surface_);
}

void VideoEngine::doneCurrent()
{
    if (ctx_ && QOpenGLContext::currentContext() == ctx_)
        ctx_->doneCurrent();
}

// ==============================================================
// 初期化（GLWidget::initializeGL 相当）
// ==============================================================
bool VideoEngine::initialize()
{
    if (initialize_completed_flag) return true;

    // Qt Quick 側と同じフォーマット（main で既定フォーマットを設定済み）で作り、
    //   グローバル共有コンテキストと共有する（FBO テクスチャをシーングラフから直接参照するため）
    ctx_ = new QOpenGLContext(this);
    ctx_->setFormat(QSurfaceFormat::defaultFormat());
    ctx_->setShareContext(QOpenGLContext::globalShareContext());
    if (!ctx_->create()) {
        qWarning() << "[VideoEngine] QOpenGLContext::create failed";
        return false;
    }
    if (!QOpenGLContext::globalShareContext() ||
        !QOpenGLContext::areSharing(ctx_, QOpenGLContext::globalShareContext())) {
        qWarning() << "[VideoEngine] グローバル共有コンテキストと共有できていません"
                      "（AA_ShareOpenGLContexts を QApplication より前に設定すること）";
    }

    surface_ = new QOffscreenSurface(nullptr, this);
    surface_->setFormat(ctx_->format());
    surface_->create();

    if (!makeCurrent()) {
        qWarning() << "[VideoEngine] makeCurrent failed";
        return false;
    }
    if (!initializeOpenGLFunctions()) {
        qWarning() << "[VideoEngine] OpenGL 4.5 の関数を取得できません。format ="
                   << ctx_->format();
        return false;
    }
    qDebug() << "[VideoEngine] GL context:" << ctx_->format();

    // === 頂点データ（GLWidget と同じ）===
    static const float vertices[] = {
        -1.0f, -1.0f, 0.0f, 1.0f,
         1.0f, -1.0f, 1.0f, 1.0f,
         1.0f,  1.0f, 1.0f, 0.0f,
        -1.0f,  1.0f, 0.0f, 0.0f
    };
    static const GLuint indices[] = { 0, 1, 2, 2, 3, 0 };

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glGenBuffers(1, &ebo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof(vertices), vertices, GL_STATIC_DRAW);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof(indices), indices, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void*)0);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void*)(2 * sizeof(float)));
    glBindVertexArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, 0);

    // 2 パス目以降用：テクスチャ座標を反転しない quad（インデックスは共用）
    static const float verticesNoFlip[] = {
        -1.0f, -1.0f, 0.0f, 0.0f,
         1.0f, -1.0f, 1.0f, 0.0f,
         1.0f,  1.0f, 1.0f, 1.0f,
        -1.0f,  1.0f, 0.0f, 1.0f
    };
    glGenVertexArrays(1, &vaoNoFlip);
    glBindVertexArray(vaoNoFlip);
    glGenBuffers(1, &vboNoFlip);
    glBindBuffer(GL_ARRAY_BUFFER, vboNoFlip);
    glBufferData(GL_ARRAY_BUFFER, sizeof(verticesNoFlip), verticesNoFlip, GL_STATIC_DRAW);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void*)0);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void*)(2 * sizeof(float)));
    glBindVertexArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, 0);

    // === シェーダ（パスは GLWidget と同じ。作業ディレクトリ基準）===
    Sobel_program.addShaderFromSourceFile(QOpenGLShader::Vertex,   "../../project/shaders/sobel.vert");
    Sobel_program.addShaderFromSourceFile(QOpenGLShader::Fragment, "../../project/shaders/sobel.frag");
    Gaussian_program.addShaderFromSourceFile(QOpenGLShader::Vertex,   "../../project/shaders/gaussian.vert");
    Gaussian_program.addShaderFromSourceFile(QOpenGLShader::Fragment, "../../project/shaders/gaussian.frag");
    Averaging_program.addShaderFromSourceFile(QOpenGLShader::Vertex,   "../../project/shaders/averaging.vert");
    Averaging_program.addShaderFromSourceFile(QOpenGLShader::Fragment, "../../project/shaders/averaging.frag");

    if (!Sobel_program.link())     { qWarning() << "Shader link failed:" << Sobel_program.log();     return false; }
    if (!Gaussian_program.link())  { qWarning() << "Shader link failed:" << Gaussian_program.log();  return false; }
    if (!Averaging_program.link()) { qWarning() << "Shader link failed:" << Averaging_program.log(); return false; }
    // 表示専用の最終パス（zebra.frag: 比較・チャンネル・ゼブラ・タイル境界）
    //   読めなくても再生は続ける（表示ツールだけ無効）
    Zebra_program.addShaderFromSourceFile(QOpenGLShader::Vertex,   "../../project/shaders/averaging.vert");
    Zebra_program.addShaderFromSourceFile(QOpenGLShader::Fragment, "../../project/shaders/zebra.frag");
    if (Zebra_program.link()) zebraProg_ = Zebra_program.programId();
    else qWarning() << "Zebra shader link failed:" << Zebra_program.log();

    auto setupShader = [this](shader& s, QOpenGLShaderProgram& p) {
        s.progId            = p.programId();
        s.loc_tex           = glGetUniformLocation(s.progId, "tex");
        s.loc_texelSize     = glGetUniformLocation(s.progId, "texelSize");
        s.loc_filterEnabled = glGetUniformLocation(s.progId, "u_filterEnabled");
        s.loc_radius        = glGetUniformLocation(s.progId, "u_radius");
        s.loc_kernel        = glGetUniformLocation(s.progId, "u_kernel");
    };
    setupShader(Sobel_shader, Sobel_program);
    setupShader(Gaussian_shader, Gaussian_program);
    setupShader(Averaging_shader, Averaging_program);

    // 画像補正・色補正・トーンカーブ（読めなくても再生は続ける。これらだけ無効）
    Color_program.addShaderFromSourceFile(QOpenGLShader::Vertex,   "../../project/shaders/averaging.vert");
    Color_program.addShaderFromSourceFile(QOpenGLShader::Fragment, "../../project/shaders/colorcorrect.frag");
    if (Color_program.link()) {
        setupShader(Color_shader, Color_program);
        cl_.brightness = glGetUniformLocation(Color_shader.progId, "u_brightness");
        cl_.contrast   = glGetUniformLocation(Color_shader.progId, "u_contrast");
        cl_.shadows    = glGetUniformLocation(Color_shader.progId, "u_shadows");
        cl_.highlights = glGetUniformLocation(Color_shader.progId, "u_highlights");
        cl_.gamma      = glGetUniformLocation(Color_shader.progId, "u_gamma");
        cl_.saturation = glGetUniformLocation(Color_shader.progId, "u_saturation");
        cl_.toneOn     = glGetUniformLocation(Color_shader.progId, "u_toneOn");
        cl_.rgbOn      = glGetUniformLocation(Color_shader.progId, "u_rgbOn");
        cl_.gain       = glGetUniformLocation(Color_shader.progId, "u_gain");
        cl_.wb         = glGetUniformLocation(Color_shader.progId, "u_wb");
        cl_.curveOn    = glGetUniformLocation(Color_shader.progId, "u_curveOn");
        cl_.curveTex   = glGetUniformLocation(Color_shader.progId, "u_curve");
        cl_.offset     = glGetUniformLocation(Color_shader.progId, "u_offset");
        cl_.rgbGamma   = glGetUniformLocation(Color_shader.progId, "u_rgbGamma");
    } else {
        qWarning() << "Color shader link failed:" << Color_program.log();
    }

    xl_.gMode          = glGetUniformLocation(Gaussian_shader.progId, "u_mode");
    xl_.gAmount        = glGetUniformLocation(Gaussian_shader.progId, "u_amount");
    xl_.sobelMode      = glGetUniformLocation(Sobel_shader.progId, "u_mode");
    xl_.sobelThreshold = glGetUniformLocation(Sobel_shader.progId, "u_threshold");
    xl_.sobelColor     = glGetUniformLocation(Sobel_shader.progId, "u_peakColor");
    if (zebraProg_) {
        xl_.zTex    = glGetUniformLocation(zebraProg_, "tex");
        xl_.zHighOn = glGetUniformLocation(zebraProg_, "u_highOn");
        xl_.zHigh   = glGetUniformLocation(zebraProg_, "u_high");
        xl_.zLowOn  = glGetUniformLocation(zebraProg_, "u_lowOn");
        xl_.zLow    = glGetUniformLocation(zebraProg_, "u_low");
        xl_.zPeriod = glGetUniformLocation(zebraProg_, "u_period");
        xl_.zOn     = glGetUniformLocation(zebraProg_, "u_zebraOn");
        xl_.zChannel= glGetUniformLocation(zebraProg_, "u_channel");
        xl_.cOrig   = glGetUniformLocation(zebraProg_, "u_orig");
        xl_.cOn     = glGetUniformLocation(zebraProg_, "u_compareOn");
        xl_.cDir    = glGetUniformLocation(zebraProg_, "u_compareDir");
        xl_.cPos    = glGetUniformLocation(zebraProg_, "u_comparePos");
        xl_.cLine   = glGetUniformLocation(zebraProg_, "u_lineW");
        xl_.sOn     = glGetUniformLocation(zebraProg_, "u_seamOn");
        xl_.sGrid   = glGetUniformLocation(zebraProg_, "u_tileGrid");
        xl_.sSize   = glGetUniformLocation(zebraProg_, "u_tileSize");
        xl_.sThr    = glGetUniformLocation(zebraProg_, "u_seamThr");
        xl_.sBand   = glGetUniformLocation(zebraProg_, "u_seamBand");
        xl_.sColor  = glGetUniformLocation(zebraProg_, "u_seamColor");
    }

    // GPU 情報（ini と突き合わせ）と OpenGL を描いている CUDA デバイスの特定
    queryCudaGPUs();
    getCudaDeviceIDFromOpenGL();

    cudaStreamCreateWithPriority(&interop_stream, cudaStreamDefault, displayStreamPriority());   // 最初は blocking。consumed 付きのコマが来たら non-blocking へ（setInteropNonBlocking）
    cudaEventCreateWithFlags(&encode_gl_event, cudaEventDisableTiming);

    inputSurfRetire.init(CudaObjRetireRing::SURFACE);
    fboTexRetire.init(CudaObjRetireRing::TEXTURE);

    for (int i = 0; i < kMaxFramesInFlight; i++) {
        cudaEventCreateWithFlags(&frameDone[i], cudaEventDisableTiming);
        frameDoneValid[i] = false;
    }
    // ヒストグラムは GL のコンピュートシェーダ（読めなければヒストグラムだけ無効）
    histProgOk_ = buildHistPrograms();
    cudaStreamCreate(&screenshotStream);

    initHistTarget(histSize_);

    doneCurrent();

    // 出してよい時刻を待つコマの保険（swap が来ないとき、時刻の少し後に sync へ拾わせる）
    releaseTimer_ = new QTimer(this);
    releaseTimer_->setSingleShot(true);
    releaseTimer_->setTimerType(Qt::PreciseTimer);
    connect(releaseTimer_, &QTimer::timeout, this, [this] { if (pending_) kickPresent(); });
    // 拍の空回り止め（swap がすぐ戻る環境。onFrameSwapped）
    heartbeatTimer_ = new QTimer(this);
    heartbeatTimer_->setSingleShot(true);
    heartbeatTimer_->setTimerType(Qt::PreciseTimer);
    connect(heartbeatTimer_, &QTimer::timeout, this, [this] { if (heartbeat_) kickPresent(); });

    fpsTimer.start();
    initialize_completed_flag = true;
    emit initialized();
    return true;
}

// ==============================================================
// フェンス
// ==============================================================
void VideoEngine::publishFrameFence()
{
    GLsync s = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    // 他のコンテキストから待つ場合、張った側で flush しないとフェンスが
    //   ドライバ内に留まり、待つ側が永久に待つことがある
    glFlush();

    QMutexLocker lock(&fenceMutex_);
    if (frameFence_) glDeleteSync(frameFence_);
    frameFence_ = s;
    frameFenceWaited_ = false;
}

// 裏に書く前（engine のコンテキスト）: 今の裏を描画スレッドが読み終えるのを GPU 側で待つ（CPU は待たない）
void VideoEngine::waitBackFree()
{
    QMutexLocker lock(&fenceMutex_);
    if (backFreeFence_) {
        glWaitSync(backFreeFence_, 0, GL_TIMEOUT_IGNORED);
        glDeleteSync(backFreeFence_);
        backFreeFence_ = nullptr;
    }
}

// 描画スレッドの sync（VideoItem / HistogramItem::updatePaintNode）から呼ぶ
void VideoEngine::waitFrameFence()
{
    QOpenGLContext* cur = QOpenGLContext::currentContext();
    if (!cur || cur == ctx_) return;

    QMutexLocker lock(&fenceMutex_);
    if (frameFence_ && !frameFenceWaited_) {
        cur->extraFunctions()->glWaitSync(frameFence_, 0, GL_TIMEOUT_IGNORED);
        frameFenceWaited_ = true;
    }
}

// ==============================================================
// 表と裏の入れ替え（描画スレッドの sync。GUI スレッドは止まっている）
//   裏に出してよいコマがあれば、裏の組（fbo などのメンバ）と表（front_）を入れ替える。
//   表から外れた組は、それまでの描画がまだ GPU で読んでいるかもしれないので、最後の描画のフェンス
//   （displayDoneFence_。swap のたびに張る）を backFreeFence_ にして、engine は書く前にそれを待つ
// ==============================================================
bool VideoEngine::syncFront()
{
    if (frontReset_.exchange(false)) {       // reset（ファイルを閉じた）: 表を消す
        front_.valid = false;
        front_.histValid = false;
        front_.shown = ShownFrame{};
    }
    if (!pending_) return false;
    // 両方の item が描き直される sync だけ（armSwap）。sync の回数が数えられない構成（noteBeforeSync が来ない）では見ない
    {
        const quint64 gen = syncGen_.load();
        if (gen != 0 && swapArmedGen_.load() != gen) {
            qCDebug(lcPacing) << "syncFront hold: not armed gen" << gen << "armed" << swapArmedGen_.load();
            return false;
        }
    }
    const qint64 now = mono_now_ns();
    if (releaseAtGen_ > 0 && syncGen_.load() < releaseAtGen_) {   // まだ入れる sync ではない（表示のペース。sync の回数で数える）
        qCDebug(lcPacing) << "syncFront hold: release gen" << releaseAtGen_ << "now gen" << syncGen_.load();
        return false;
    }
    if (releaseAtNs_ > 0 && now < releaseAtNs_) {   // まだ出す時刻ではない（表示のペース）
        qCDebug(lcPacing) << "syncFront hold: release in ms" << (releaseAtNs_ - now) / 1e6;
        return false;
    }
    // vsync オン: 裏のコマの GPU の処理（engine の frameFence）が終わっていなければ入れ替えない（今の表をもう一度出す）
    //   終わっていないコマを入れると、描画スレッドの描画が GPU 上でそれを待ち、狙った vblank に遅れる。
    //   10bit のウィンドウ（NVIDIA の Deep color の経路）は vblank に遅れた画面で 8bit と 10bit の絵がずれ、前後のフレームが
    //   場所ごとに混ざって見えた（ダイアログ・性能表示など UI が変わった所がちらつく）。転送の圧縮なしで表示用 GPU が
    //   混むと 3 割のフレームが遅れていた。vsync オフは狙う vblank がないので待たない（最大速度を落とさない）
    if (g_vsync_paced) {
        bool ready = true;
        QOpenGLContext* cur = QOpenGLContext::currentContext();
        if (cur && cur != ctx_) {
            QMutexLocker lock(&fenceMutex_);
            if (frameFence_) {
                const GLenum st = cur->extraFunctions()->glClientWaitSync(frameFence_, 0, 0);
                ready = (st == GL_ALREADY_SIGNALED || st == GL_CONDITION_SATISFIED);
            }
        }
        if (!ready) {
            notReadyHolds_.fetch_add(1);
            backHeldNotReady_ = true;
            qCDebug(lcPacing) << "syncFront hold: back frame GPU not done";
            if (!heartbeat_) {   // 拍がないときは自分で描き直しを頼む（拍があれば次の拍で見直す）
                QMetaObject::invokeMethod(this, [this] {
                    QTimer::singleShot(1, this, [this] { if (pending_) kickPresent(); });
                }, Qt::QueuedConnection);
            }
            return false;
        }
    }

    const Front old = front_;
    front_.valid    = true;
    front_.fbo      = fbo;           front_.fboTex  = fboTextureID;
    front_.tempfbo  = tempfbo;       front_.tempTex = tempTextureID;
    front_.res      = cudaResource2; front_.resShot = cudaResource_screenshot;
    front_.w = backW_; front_.h = backH_; front_.rgba16 = backRgba16_;
    front_.dispTex  = displayTex_ ? displayTex_ : fboTextureID;
    front_.size     = QSize(backW_, backH_);
    front_.histFbo  = histFbo;       front_.histTex = histTextureID;
    front_.histSize = histSize_;
    front_.histValid = backHistValid_;
    front_.shown    = rendered_;
    front_.shown.syncNs = now;
    front_.shown.entryGen = syncGen_.load();
    front_.shown.heldNotReady = backHeldNotReady_;
    backHeldNotReady_ = false;

    fbo = old.fbo;                   fboTextureID  = old.fboTex;
    tempfbo = old.tempfbo;           tempTextureID = old.tempTex;
    cudaResource2 = old.res;         cudaResource_screenshot = old.resShot;
    backW_ = old.w; backH_ = old.h;  backRgba16_ = old.rgba16;
    histFbo = old.histFbo;           histTextureID = old.histTex;
    histSize_ = old.histSize;
    displayTex_ = 0;
    backHistValid_ = false;

    {
        QMutexLocker lock(&fenceMutex_);
        QOpenGLContext* cur = QOpenGLContext::currentContext();
        if (backFreeFence_ && cur && cur != ctx_) cur->extraFunctions()->glDeleteSync(backFreeFence_);
        backFreeFence_    = displayDoneFence_;
        displayDoneFence_ = nullptr;
    }
    pending_ = false;
    qCDebug(lcPacing) << "syncFront SWAP gen" << syncGen_.load() << "frame" << front_.shown.frameNo
                      << "tex" << front_.dispTex << "backFreeFence" << (backFreeFence_ != nullptr);
    if (uploadAfterRender()) backRenderPending_.store(true);   // backFreed はこの描画を GL へ出した後（noteAfterRendering）
    else emit backFreed();     // 描画スレッドから。受け手は Queued
    return true;
}

// QQuickWindow::afterRendering（描画スレッド。描き終えて swap を呼ぶ直前。シーングラフのコンテキストがカレント）から呼ぶ
//   描き終えたフェンス（displayDoneFence_）はここで張る。swap の後（frameSwapped）に張ると、vsync オンではフェンスが
//   画面の切り替え（次の vblank）まで終わらず、engine がそれを待つ GL の処理 → 次の upload の CUDA の map（GL の完了を待つ）で
//   GUI スレッドが vblank まで止まっていた（コマの受け取りが 2 vblank 遅れ、デコードの刻みを取りこぼして 55fps）。
//   engine が知りたいのは「表のテクスチャを読み終えたか」だけなので、描画のコマンドの後で足りる
// 描画スレッドの GL のタイムスタンプ（計測。CSV の rnd_*）。クエリはコンテキスト間で共有されないので描画スレッドで作って読む
namespace {
using PfnQueryCounter        = void (QOPENGLF_APIENTRYP)(GLuint, GLenum);
using PfnGetQueryObjectui64v = void (QOPENGLF_APIENTRYP)(GLuint, GLenum, GLuint64*);
}
bool VideoEngine::renderStampInit()
{
    if (rsInit_) return rsQueryCounter_ != nullptr;
    rsInit_ = true;
    QOpenGLContext* cur = QOpenGLContext::currentContext();
    if (!cur) return false;
    rsQueryCounter_ = cur->getProcAddress("glQueryCounter");
    rsGetQueryUi64_ = cur->getProcAddress("glGetQueryObjectui64v");
    if (!rsQueryCounter_ || !rsGetQueryUi64_) { rsQueryCounter_ = rsGetQueryUi64_ = nullptr; return false; }
    return true;
}

GLuint VideoEngine::renderStamp()
{
    if (!renderStampInit()) return 0;
    QOpenGLExtraFunctions* f = QOpenGLContext::currentContext()->extraFunctions();
    GLuint q = 0;
    f->glGenQueries(1, &q);
    reinterpret_cast<PfnQueryCounter>(rsQueryCounter_)(q, GL_TIMESTAMP);
    return q;
}

// 描画スレッドのクエリを読む（まだなら -1）。読んだら消す
qint64 VideoEngine::renderStampRead(GLuint q, bool wait)
{
    if (!q || !rsGetQueryUi64_) return -1;
    QOpenGLExtraFunctions* f = QOpenGLContext::currentContext()->extraFunctions();
    GLuint avail = wait ? 1 : 0;   // wait: GL_QUERY_RESULT が出るまで待つ
    if (!wait) f->glGetQueryObjectuiv(q, GL_QUERY_RESULT_AVAILABLE, &avail);
    qint64 r = -1;
    if (avail) {
        GLuint64 t = 0;
        reinterpret_cast<PfnGetQueryObjectui64v>(rsGetQueryUi64_)(q, GL_QUERY_RESULT, &t);
        r = qint64(t) + rsOffsetNs_;
    }
    f->glDeleteQueries(1, &q);
    return r;
}

// QQuickWindow::beforeRendering（描画スレッド。sync の後、描画の前）から呼ぶ
// 描画スレッド: vblank の直後なら、vblank から renderDelayNs 経つまで描き始めない（renderDelayNs の理由）。
//   vblank の格子は GUI スレッドの vblankGrid が渡す（gridAnchorNs_ / gridPerNs_）
//   高分解能の待機タイマーで寝て、残り 0.3ms 未満は譲りながら待つ（Sleep は既定で 15.6ms 刻みなので使わない）
#if defined(_WIN32) && !defined(CREATE_WAITABLE_TIMER_HIGH_RESOLUTION)
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002   // Windows 10 1803 以降。古い SDK 向け（作れなければ譲りながら待つ）
#endif
void VideoEngine::waitRenderStart()
{
    // vsync オンのときだけ（vsync オフはちらつかない。待つと最大速度が落ちる）。拍かどうか（Qt 自身が起こした描画か）は問わない
    if (!g_vsync_paced) return;
    const qint64 per = gridPerNs_.load();
    const qint64 anchor = gridAnchorNs_.load();
    if (per <= 0 || anchor <= 0) return;
    qint64 t = mono_now_ns();
    const qint64 nearVb = anchor + qint64(std::llround(double(t - anchor) / double(per))) * per;   // 一番近い vblank
    const qint64 d = renderDelayNs(double(per));
    // その vblank の 0.5ms 前〜遅れの時刻の間なら、遅れの時刻まで待つ（それ以外は vblank から十分離れている）
    if (t - nearVb < -500000 || t - nearVb >= d) {
        qCDebug(lcPacing) << "renderStart no wait, from vblank ms" << (t - nearVb) / 1e6;
        return;
    }
    const qint64 at = nearVb + d;
    qCDebug(lcPacing) << "renderStart wait ms" << (at - t) / 1e6 << "from vblank ms" << (t - nearVb) / 1e6;
#ifdef _WIN32
    static thread_local HANDLE timer = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
    if (timer && at - t > 300000) {
        LARGE_INTEGER due;
        due.QuadPart = -LONGLONG((at - t - 200000) / 100);   // 100ns 単位・相対。少し手前で起きる
        if (SetWaitableTimer(timer, &due, 0, nullptr, nullptr, FALSE))
            WaitForSingleObject(timer, 100);
    }
#endif
    while ((t = mono_now_ns()) < at) std::this_thread::yield();
}

void VideoEngine::noteBeforeRendering(QQuickWindow* w)
{
    QOpenGLContext* cur = QOpenGLContext::currentContext();
    if (!cur || cur == ctx_) return;
    if (renderHoldsSwap_) {   // swap の排他: 前の swap の frameSwapped が来なかった（来ないことはないはずだが、固まらないように）
        renderHoldsSwap_ = false;
        inSwap_.store(false, std::memory_order_release);
        s_swapMutex.unlock();
    }
    waitRenderStart();   // 描画は vblank の少し後から（10bit のウィンドウのちらつき止め。renderDelayNs）
    if (glSerializeMode() > 0 && !renderHoldsGlSerial_) { s_glSerialMutex.lock(); renderHoldsGlSerial_ = true; }   // 診断
    const qint64 now = mono_now_ns();
    if (renderStampInit() && now - rsCalibNs_ > 1000000000LL) {   // GPU の時計と mono_now_ns の差（1 秒ごと）
        GLint64 g = 0;
        cur->extraFunctions()->glGetInteger64v(GL_TIMESTAMP, &g);
        rsCalibNs_  = mono_now_ns();
        rsOffsetNs_ = rsCalibNs_ - qint64(g);
    }
    if (rsQs_) cur->extraFunctions()->glDeleteQueries(1, &rsQs_);
    if (renderStampsOn_.load()) {   // 計測はログを取っているときだけ。描画の始まり（ここまでにためたコマンドも先に GL へ出す）
        if (w) w->beginExternalCommands();
        rsQs_ = renderStamp();
        if (w) w->endExternalCommands();
    } else {
        rsQs_ = 0;
    }
    rsCpuBeginNs_ = now;
}

// QQuickWindow::afterRendering（描画スレッド。swap の前）: このフレームの描画を全部含むフェンス（表から外した組に engine が書く前に待つ）
//   Qt 6 の OpenGL（RHI）は描画をコマンドとしてためておき、endFrame（swap の直前）でまとめて GL に出す。afterRendering の時点では
//   このフレームの描画はまだ GL に出ていないので、そのままフェンスを置くとフレームの描画より前に入ってすぐ通る。以前はそうなっていて、
//   engine がまだ描画スレッドが読んでいる組（表から外したばかり）へ次のコマを書いていた（vsync オン・表示のペースで、ウィンドウの
//   一部が抜けたり前のコマが出たりするちらつき）。beginExternalCommands でためていたコマンドを先に GL へ出させてから置く。
//   swap の後（frameSwapped）に置くと、vsync オンではフェンスが次の vblank まで終わらず engine が待たされる（3.1 の経緯）ので使わない
void VideoEngine::noteAfterRendering(QQuickWindow* w)
{
    qCDebug(lcPacing) << "afterRendering gen" << syncGen_.load();
    afterRenderNs_.store(mono_now_ns());
    QOpenGLContext* cur = QOpenGLContext::currentContext();
    if (!cur || cur == ctx_) { if (backRenderPending_.exchange(false)) emit backFreed(); return; }
    if (w) w->beginExternalCommands();   // ためていたこのフレームの描画を GL へ出す
    QOpenGLExtraFunctions* f = cur->extraFunctions();
    if (rsQe_) { f->glDeleteQueries(1, &rsQe_); rsQe_ = 0; }
    if (renderStampsOn_.load()) rsQe_ = renderStamp();   // 計測（CSV の rnd_*）: 描画の終わり
    GLsync s = f->glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    f->glFlush();
    {
        QMutexLocker lock(&fenceMutex_);
        if (displayDoneFence_) f->glDeleteSync(displayDoneFence_);
        displayDoneFence_ = s;
    }
    if (w) w->endExternalCommands();
    // 診断 UPLOAD_AFTER_RENDER: 表に入れた sync の描画を GL へ出したので、次のコマを積んでよい
    if (backRenderPending_.exchange(false)) emit backFreed();
    if (glSerializeMode() == 1 && renderHoldsGlSerial_) { renderHoldsGlSerial_ = false; s_glSerialMutex.unlock(); }   // 診断
    // swap の排他: この後 Qt が swap する。frameSwapped まで engine に GL を呼ばせない（engine が upload 中なら終わるまで待つ）
    if (swapExclusive() && !renderHoldsSwap_) {
        s_swapMutex.lock();
        renderHoldsSwap_ = true;
        inSwap_.store(true, std::memory_order_release);
    }
}

// 診断: CUDA_VIEWER_UPLOAD_AFTER_RENDER=1 で、次のコマの upload（重い処理を GPU に積む）を、表に入れた sync の描画を GL へ出した後にする。
//   表示のペースでは裏が空く（sync で表に入る）とすぐ次のコマを upload していて、その vblank のウィンドウの描画と、次のコマの重い処理
//   （16K のガウシアン 9x9 で約 20ms）が毎回同時に GPU に積まれていた。CUDA_VIEWER_PACING=0 でちらつきが大きく減ったのはこれが
//   効いている疑い。最後のリファクタで外すか本実装にする
// 診断: CUDA_VIEWER_PROC_BANDS=N（2..64）でフィルタのパスを N 本の帯に分けて描く（FBO_Rendering）。最後のリファクタで外すか本実装にする
int VideoEngine::procBands()
{
    static const int bands = [] {
        bool ok = false;
        const int v = qEnvironmentVariableIntValue("CUDA_VIEWER_PROC_BANDS", &ok);
        const int k = ok ? std::clamp(v, 1, 64) : 1;
        if (k > 1) qDebug() << "[diag] CUDA_VIEWER_PROC_BANDS=" << k << ": フィルタのパスを帯に分けて描く";
        return k;
    }();
    return bands;
}

bool VideoEngine::uploadAfterRender()
{
    static const bool on = [] {
        const bool v = qEnvironmentVariableIntValue("CUDA_VIEWER_UPLOAD_AFTER_RENDER") == 1;
        if (v) qDebug() << "[diag] CUDA_VIEWER_UPLOAD_AFTER_RENDER=1: 次のコマの upload を、表に入れた描画を GL へ出した後にする";
        return v;
    }();
    return on;
}

// QQuickWindow::beforeSynchronizing（描画スレッド。sync の始め）から呼ぶ。拍の重複を避けるための sync の回数
void VideoEngine::noteBeforeSync()
{
    lastSyncNs_.store(mono_now_ns());
    const quint64 g = syncGen_.fetch_add(1) + 1;
    qCDebug(lcPacing) << "beforeSync gen" << g << "armed" << swapArmedGen_.load() << "inKick" << inKick_;
}

// engine の処理の GPU の時刻（計測）を読む。serial より古いもの（画面に出なかったコマ）は捨てる。GUI スレッド・engine のコンテキスト
VideoEngine::ProcGpu VideoEngine::takeProcGpu(quint64 serial)
{
    ProcGpu r;
    if (gpuQs_.empty()) return r;
    EngineSwapLock swapLock;       // swap の排他（GL のクエリを読む）
    if (!makeCurrent()) return r;
    while (!gpuQs_.empty() && gpuQs_.front().serial <= serial) {
        const GpuQ q = gpuQs_.front();
        gpuQs_.pop_front();
        if (q.serial == serial) {
            GLuint a1 = 0, a2 = 0;
            glGetQueryObjectuiv(q.qs, GL_QUERY_RESULT_AVAILABLE, &a1);
            glGetQueryObjectuiv(q.qe, GL_QUERY_RESULT_AVAILABLE, &a2);
            r.cpuStartNs = q.cpuStartNs;
            if (a1) { GLuint64 t = 0; glGetQueryObjectui64v(q.qs, GL_QUERY_RESULT, &t); r.gpuStartNs = qint64(t) + gpuOffsetNs_; }
            if (a2) { GLuint64 t = 0; glGetQueryObjectui64v(q.qe, GL_QUERY_RESULT, &t); r.gpuEndNs   = qint64(t) + gpuOffsetNs_; }
            if (q.hqs && q.hqe) {
                GLuint b1 = 0, b2 = 0;
                glGetQueryObjectuiv(q.hqs, GL_QUERY_RESULT_AVAILABLE, &b1);
                glGetQueryObjectuiv(q.hqe, GL_QUERY_RESULT_AVAILABLE, &b2);
                if (b1 && b2) {
                    GLuint64 t1 = 0, t2 = 0;
                    glGetQueryObjectui64v(q.hqs, GL_QUERY_RESULT, &t1);
                    glGetQueryObjectui64v(q.hqe, GL_QUERY_RESULT, &t2);
                    r.histGpuMs = (double(t2) - double(t1)) / 1e6;
                }
            }
        }
        deleteGpuQ(q);
    }
    return r;
}

// upload を始めてから GPU の処理が終わるまで（ms）の直近 32 枚の最大（計測。CSV の ready_lat_ms）。1 回の外れ値は 100ms で頭打ち
void VideoEngine::noteReadyLatency(double ms)
{
    if (!(ms > 0)) return;
    ms = std::min(ms, 100.0);
    readyLat_[readyLatPos_] = ms;
    readyLatPos_ = (readyLatPos_ + 1) % kReadyLatN;
    if (readyLatCount_ < kReadyLatN) ++readyLatCount_;
    double m = 0;
    for (int i = 0; i < readyLatCount_; ++i) m = std::max(m, readyLat_[i]);
    readyLatMaxMs_ = m;
}

// 1 コマの GPU の仕事の時間（ms）: 直近 32 枚の 9 割の値（1 回の外れ値に引きずられない。重さが変われば十数枚で追従）
//   表示のペースが「何 vblank ごとに出すか」を決める（PlayerController::presentEveryVblanks）
void VideoEngine::noteGpuWork(double ms)
{
    if (!(ms > 0)) return;
    gpuWork_[gpuWorkPos_] = std::min(ms, 200.0);
    gpuWorkPos_ = (gpuWorkPos_ + 1) % kGpuWorkN;
    if (gpuWorkCount_ < kGpuWorkN) ++gpuWorkCount_;
    double tmp[kGpuWorkN];
    std::copy(gpuWork_, gpuWork_ + gpuWorkCount_, tmp);
    const int k = std::min(gpuWorkCount_ - 1, (gpuWorkCount_ * 9) / 10);
    std::nth_element(tmp, tmp + k, tmp + gpuWorkCount_);
    gpuWorkP90Ms_ = gpuWorkCount_ >= 8 ? tmp[k] : -1.0;   // 8 枚そろうまでは使わない
}

// 1 コマに要る時間（readySpanMs）: 裏が空いた時刻（前に画面に出たコマを表に入れた sync）から、このコマの GPU の処理が終わるまで。
//   データが揃ったのが裏が空いた後なら、揃った時刻から（デコード・転送の待ちは表示の GPU の仕事ではないので数えない）。
//   このコマは「前のコマの sync から N 回後の sync」までに処理が終わっていないと表に入れられないので、これが N 周期に収まるかで
//   表示の間隔が決まる（PlayerController::presentEveryVblanks）。直近 64 枚の 99 パーセンタイル（64 枚なら上から 2 番目）。
//   以前は「GPU の仕事 ＋ 1ms が N 周期の 9 割」という決め打ちの余裕で決めていて、240Hz（1 周期 4.17ms）では GPU の仕事 2.3〜2.9ms が
//   1 と 2 の境目になり、間隔が 1 と 2 を行き来して 122fps だった（vsync オフなら 240fps 出る）
void VideoEngine::noteReadySpan(const ShownFrame& painted, qint64 procGpuEndNs)
{
    if (!steady_ || lastPresentNs_ < 0) return;   // 一時停止・シークの明け（前のコマの sync がずっと前）は数えない
    if (procGpuEndNs <= 0 || presented_.syncNs <= 0) return;
    const qint64 start = std::max(presented_.syncNs, painted.readySinceNs);
    const double ms = std::clamp((procGpuEndNs - start) / 1e6, 0.0, 200.0);
    readySpan_[readySpanPos_] = ms;
    readySpanPos_ = (readySpanPos_ + 1) % kReadySpanN;
    if (readySpanCount_ < kReadySpanN) ++readySpanCount_;
    if (readySpanCount_ < 16) { readySpanP99Ms_ = -1.0; return; }   // 16 枚そろうまでは使わない
    double tmp[kReadySpanN];
    std::copy(readySpan_, readySpan_ + readySpanCount_, tmp);
    const int k = (readySpanCount_ - 1) * 99 / 100;
    std::nth_element(tmp, tmp + k, tmp + readySpanCount_);
    readySpanP99Ms_ = tmp[k];
}

void VideoEngine::onPresentShown(unsigned presentId, PresentTimeline* timeline)
{
    timeline_ = timeline;
    shownPresentId_ = presentId;
    onRenderThreadSwapped();
}

bool VideoEngine::hasDisplayFeedback() const
{
    return timeline_ && timeline_->hasStats();
}

// 取りこぼし = このコマが予定の vblank に出なかった。原因で分ける（直し方が違う）:
//   3 = 処理: GPU の処理が予定の sync（releaseGen）に間に合わず、入れ替えを見送って表に入るのが遅れた。
//       sync の回数で直接分かる。表示の間隔を広げれば直る（PlayerController::notePresentMiss）
//   1 = 表示側: 表に入ってから画面に出るまでに vblank を取りこぼした（その vblank に Present が間に合わない・描かなかった）。
//       自前の表示では表示の実績（PresentTimeline。DXGI の表示の統計）で分かる（画面に出たと分かってからなので、数えるのは 1 コマ遅れる）。
//       従来の Qt の窓では前のコマから「予定の間隔 ＋ 0.5 周期」以上空いた（処理の遅れでないもの）。表示の間隔を広げても直らない
//   2 = GUI: 表示側の遅れのうち、swap の通知が GUI スレッドに届くのが半周期以上遅れた（ウィンドウの移動・リサイズなど）
//   0 = 取りこぼしなし
//   以前は表示側の遅れも処理の遅れとして間隔を上げていたので、240Hz で 2 → 3 → 4 → 5 と上げても遅れが止まらず、fps が乱高下した
int VideoEngine::classifyMiss(double intervalMs, const ShownFrame& painted)
{
    qint64 vb = 0; double per = 0;
    if (!vblankGrid(vb, per)) return 0;
    const bool procLate = painted.releaseGen > 0 && painted.entryGen > painted.releaseGen && painted.heldNotReady;
    bool dispLate = false;
    if (hasDisplayFeedback()) {
        if (lateFrames_ > 0) { --lateFrames_; dispLate = true; }
    } else {
        dispLate = intervalMs > 0 && intervalMs * 1e6 > per * (plannedEvery_.load() + 0.5);
    }
    if (procLate) return 3;
    if (!dispLate) return 0;
    return swapToGuiMaxMs_ * 1e6 > per * 0.5 ? 2 : 1;
}

void VideoEngine::deleteGpuQ(const GpuQ& q)
{
    if (q.qs)  glDeleteQueries(1, &q.qs);
    if (q.qe)  glDeleteQueries(1, &q.qe);
    if (q.hqs) glDeleteQueries(1, &q.hqs);
    if (q.hqe) glDeleteQueries(1, &q.hqe);
}

// QQuickWindow::frameSwapped（描画スレッド）から呼ぶ
void VideoEngine::onRenderThreadSwapped()
{
    if (renderHoldsSwap_) {   // swap の排他: swap が戻った
        renderHoldsSwap_ = false;
        inSwap_.store(false, std::memory_order_release);
        s_swapMutex.unlock();
    }
    if (renderHoldsGlSerial_) { renderHoldsGlSerial_ = false; s_glSerialMutex.unlock(); }   // 診断（モード 2。1 の取りこぼしも）
    renderGen_.fetch_add(1);
    qCDebug(lcPacing) << "frameSwapped gen" << syncGen_.load();

    // 計測は GUI スレッドで（front_ を書くのは sync だけなので、ここで読んでよい）
    const qint64 now   = mono_now_ns();
    const qint64 after = afterRenderNs_.exchange(0);
    const ShownFrame shown = front_.valid ? front_.shown : ShownFrame{};
    const quint64 gen  = syncGen_.load();   // この swap の時点の sync の回数（拍がこの swap に応えてよいか）
    const unsigned presentId = std::exchange(shownPresentId_, 0u);   // 自前の表示のときだけ（onPresentShown）
    // 計測: この描画が GPU で始まった・終わった時刻（swap が戻った後なのでたいてい読める。読めなければ -1）
    RenderGpu rg;
    rg.cpuBeginNs = rsCpuBeginNs_;
    rg.gpuStartNs = renderStampRead(rsQs_); rsQs_ = 0;
    rg.gpuEndNs   = renderStampRead(rsQe_); rsQe_ = 0;
    QMetaObject::invokeMethod(this, [this, now, after, shown, gen, rg, presentId] {
        onFrameSwapped(now, after, shown, gen, rg, presentId);
    }, Qt::QueuedConnection);
}

// その場で sync まで進める（GUI スレッド）。映像の item を描き直し対象にして、UpdateRequest を直接送る
//   （update だけだと Windows は requestUpdate の約 5ms の後になる）。
//   拍（heartbeat_）の間は、待っているコマが無くても毎回描かせる（描かないと swap が来ず、拍が止まる）
void VideoEngine::kickPresent()
{
    if (!pending_ && !heartbeat_) return;
    emit presentRequested();   // 映像とヒストグラムの item が update()（同期の接続）
    armSwap();                 // → 次の sync で入れ替えてよい
    qCDebug(lcPacing) << "kick begin gen" << syncGen_.load() << "pending" << pending_ << "deferredUI" << deferredUpdate_;
    if (presentWindow_) {
        inKick_ = true;
        deferredUpdate_ = false;   // この sync で UI の変更もまとめて描く
        const qint64 t0 = mono_now_ns();
        lastKickNs_ = t0;
        ++kicks_;
        QEvent ev(QEvent::UpdateRequest);
        QCoreApplication::sendEvent(presentWindow_, &ev);
        // 計測（CSV の kick_max_ms / kick_sum_ms）: sync を頼んで GUI スレッドが止まった時間
        const double ms = (mono_now_ns() - t0) / 1e6;
        kickSumMs_ += ms;
        if (ms > kickMaxMs_) kickMaxMs_ = ms;
        inKick_ = false;
        qCDebug(lcPacing) << "kick end gen" << syncGen_.load() << "blocked ms" << ms;
    }
}

// ==============================================================
// 拍（表示のペースの最中だけ）: GUI スレッドから描画スレッドへの sync を vblank ごとに 1 回へまとめる
//   ドライバの vsync（強制オン）では swap は呼んだ時刻によらず次の vblank まで止まるので、描画を 1 回始めると描画スレッドは
//   その vblank までふさがる。threaded でも GUI スレッドが sync を頼むと（UI の更新の requestUpdate → UpdateRequest）
//   描画スレッドが空くまで待つので、UI の更新のたびに GUI スレッドが止まり（コマの受け取りが 約 49ms 遅れて 40fps）、
//   こちらの sync も vblank の直後まで待たされて 1〜2 vblank 遅れた（30〜46fps で乱高下）。
//   拍の間は、ウィンドウに来る UpdateRequest を止めて印だけ付け（eventFilter）、swap の直後（描画スレッドが空いた時）に
//   1 回だけ sync する（onFrameSwapped → kickPresent）。UI の変更もその sync で一緒に描くので、GUI スレッドは待たない
// ==============================================================
void VideoEngine::setHeartbeat(bool on)
{
    // 診断: CUDA_VIEWER_HEARTBEAT=0 で拍を使わない（出す時刻の待ち・先に裏へ描く・入れ替えの制限は残る）
    static const bool heartbeatOff = [] {
        const bool off = qEnvironmentVariable("CUDA_VIEWER_HEARTBEAT").trimmed() == "0";
        if (off) qDebug() << "[VideoEngine] 拍を使わない（CUDA_VIEWER_HEARTBEAT=0。診断用）";
        return off;
    }();
    if (heartbeatOff) on = false;
    if (heartbeat_ == on) return;
    heartbeat_ = on;
    lastKickNs_ = 0;
    if (timeline_) timeline_->resetChain();   // 予定（sync の回数）が vblank と 1 対 1 なのは拍の間だけ
    if (!on && heartbeatTimer_) heartbeatTimer_->stop();
    if (on) {
        // 拍を始める（最初の swap を起こす）
        QTimer::singleShot(0, this, [this] { if (heartbeat_) kickPresent(); });
    } else if (deferredUpdate_ && presentWindow_) {
        deferredUpdate_ = false;
        presentWindow_->requestUpdate();   // 止めていた UI の更新を描く
    }
}

// swap が vblank まで止まるか（拍を打ってから swap が戻るまで ÷ 周期）。120 回ぶんの中央値で決め、変わったらログに出す
//   止まる（0.5 以上）: ドライバの強制 vsync など。拍は swap の直後に打つ
//   止まらない: アプリ任せ・G-SYNC・全画面の独立フリップなど。拍は次の vblank の 1ms 後に打つ（空回り止め）
// 拍の描画を始める時刻の vblank からの遅れ。既定は 0（待たない）。診断用に残している（最後の整理で消す予定）
//   ちらつきの本当の原因は、GPU の処理が終わっていないコマを表に入れて vblank に遅れて出していたこと（syncFront で対処）。
//   以下はその原因が分かる前に入れた対症療法の経緯
//   拍（sync・表と裏の入れ替え）は swap の直後に打つ（engine は裏が空いたらすぐ次のコマを描ける）が、描画スレッドが GL に描いて
//   swap を積むのはこの時刻まで待つ（noteBeforeRendering。描画スレッドだけが待ち、GUI スレッドと engine は止まらない。
//   どのみち描画スレッドは swap で vblank まで止まるので、その待ちを前に回すだけ）。
//   swap が戻った直後（vblank の直後）にすぐ描いて swap を積むと、10bit のウィンドウ（R10G10B10A2。NVIDIA は 8bit と別の経路で
//   画面合成へ渡す）で、ウィンドウの一部（ダイアログ・操作バー・ヒストグラム）が抜けた画面や前の画面が混ざって出るちらつきが
//   起きた（8bit のウィンドウ・拍なしでは起きない）。拍そのものを遅らせると engine の描き始めも遅れ、16K 10bit で 52fps に落ちた
//   診断: CUDA_VIEWER_RENDER_DELAY=<周期に対する %>（0〜45。0 で待たない）
qint64 VideoEngine::renderDelayNs(double perNs)
{
    static const double pct = [] {
        bool ok = false;
        const double v = qEnvironmentVariable("CUDA_VIEWER_RENDER_DELAY").trimmed().toDouble(&ok);
        // 上限 45%: 描画（CPU 約 2ms・GPU 約 1〜2ms）が次の vblank に間に合う範囲
        const double p = ok ? std::clamp(v, 0.0, 45.0) : 0.0;   // 既定は待たない（原因は vblank に遅れるコマを出していたこと。syncFront で対処済み）
        qDebug().noquote() << QString("[VideoEngine] 描画を始める時刻: vblank の %1% 後（vsync オン）%2").arg(p).arg(ok ? "（CUDA_VIEWER_RENDER_DELAY）" : "");
        return p;
    }();
    return qint64(perNs * pct / 100.0);
}

void VideoEngine::noteSwapBlocking(double ratio)
{
    swapRatioSamples_.push_back(ratio);
    if (swapRatioSamples_.size() < 120) return;
    std::vector<double> v = swapRatioSamples_;
    swapRatioSamples_.clear();
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    const double med = v[v.size() / 2];
    const int mode = med >= 0.5 ? 1 : 0;
    if (mode != swapBlocksMode_) {
        swapBlocksMode_ = mode;
        qDebug().noquote() << QString("[VideoEngine] swap の止まり方: %1（拍を打ってから swap が戻るまで 中央値 %2 周期）")
                              .arg(mode ? "vblank まで止まる。拍は swap の直後に打つ"
                                        : "すぐ戻る。拍は次の vblank の 1ms 後に打つ（空回り止め）")
                              .arg(med, 0, 'f', 2);
    }
}

bool VideoEngine::eventFilter(QObject* obj, QEvent* ev)
{
    // 診断: Ctrl+Shift+M でログに印（ちらついた瞬間を記録と突き合わせる。CUDA_VIEWER_LOG_FILE と一緒に使う）
    if (obj == presentWindow_ && ev->type() == QEvent::KeyPress) {
        const auto* ke = static_cast<QKeyEvent*>(ev);
        if (ke->key() == Qt::Key_M && (ke->modifiers() & Qt::ControlModifier) && (ke->modifiers() & Qt::ShiftModifier)) {
            qDebug().noquote() << QString("[mark] 印（t_ms = %1）").arg(logT0Ns_ > 0 ? (mono_now_ns() - logT0Ns_) / 1e6 : -1.0, 0, 'f', 1);
            return true;
        }
    }
    if (obj == presentWindow_ && ev->type() == QEvent::UpdateRequest && heartbeat_ && !inKick_) {
        qCDebug(lcPacing) << "UpdateRequest held";
        deferredUpdate_ = true;            // 次の拍で描く
        return true;
    }
    return QObject::eventFilter(obj, ev);
}

void VideoEngine::setPresentWindow(QQuickWindow* w)
{
    if (presentWindow_) presentWindow_->removeEventFilter(this);
    presentWindow_ = w;
    if (w) w->installEventFilter(this);
}

// 描画スレッドが貼っているかもしれないテクスチャは、表から外れて描画を 2 回過ぎてから消す
//   （その間に item が新しい表を貼り直す。すぐ消すと名前が使い回されて別のテクスチャを貼ることがある）
void VideoEngine::retireGl(GLuint tex, GLuint fb)
{
    if (fb) glDeleteFramebuffers(1, &fb);   // FBO はコンテキスト間で共有されない（描画スレッドは使わない）
    if (tex) retiredGl_.push_back({tex, 0, renderGen_.load()});
}

void VideoEngine::collectRetiredGl()
{
    if (retiredGl_.empty()) return;
    const quint64 gen = renderGen_.load();
    for (size_t i = 0; i < retiredGl_.size();) {
        const GLuint t = retiredGl_[i].tex;
        const bool inFront = t == front_.dispTex || t == front_.fboTex || t == front_.tempTex || t == front_.histTex;
        if (!inFront && gen >= retiredGl_[i].gen + 2) {
            glDeleteTextures(1, &t);
            retiredGl_[i] = retiredGl_.back();
            retiredGl_.pop_back();
        } else {
            ++i;
        }
    }
}

// ==============================================================
// フレーム入力（GLWidget::uploadToGLTexture 相当）
// ==============================================================
// ==============================================================
// 変換のストリーム（interop_stream）を blocking / non-blocking に切り替える
//   ヒストグラムは CUDA を使わない（GL のコンピュートシェーダ。histgram_Analysys）
//   blocking のストリームは CUDA の既定ストリーム（レガシー）と暗黙に同期する。表示用 GPU のタイルは ffmpeg / NVDEC が
//   既定ストリームで出力するので、blocking のままだと変換が「既定ストリームに先に積まれた作業 = 先のコマのデコード」の
//   完了まで始まれない。デコーダを上限で回すと表示の処理が GPU の待ち行列に 3〜7 vblank 並び、vsync オンで表示が
//   34fps（16K 8bit）・16fps（16K 10bit）に落ちていた（CSV の proc_q_ms 48 / 123ms、GPU での実行は 0.7 / 2.9ms）。
//   non-blocking なら変換は自分のコマのデコード完了（decode_ready）だけを待つ。その代わり、デコーダが枠を使い回す前に
//   engine の「読み終えた」印（VideoFrame::consumed）を待つ（blocking の暗黙の同期が守っていた分）。
//   consumed が付いていないコマ（CPU デコード・イベントが確立できない環境）は blocking のまま（既定ストリームとの同期が保険）
// ==============================================================
// 表示の CUDA ストリームの優先度（数値が小さいほど高い）
//   表示用 GPU ではデコーダ（NVDEC の出力・タイルの転送・展開）が上限で回り、GPU は常に埋まっている。表示の作業（変換・
//   ヒストグラム）が同じ優先度だと SM の割り当てで後ろに回り、vblank に間に合わない。表示側を最高の優先度にして、
//   空いた SM から先に表示の作業のブロックを入れさせる（実行中のブロックは止めない）
int VideoEngine::displayStreamPriority()
{
    if (displayPrioInit_) return displayPrio_;
    displayPrioInit_ = true;
    int least = 0, greatest = 0;
    const bool off = qEnvironmentVariable("CUDA_VIEWER_DISPLAY_PRIO").trimmed() == "0";
    if (!off && cudaDeviceGetStreamPriorityRange(&least, &greatest) == cudaSuccess) displayPrio_ = greatest;
    else displayPrio_ = 0;
    qDebug().noquote() << QString("[VideoEngine] 表示のストリームの優先度: %1（範囲 %2..%3%4）")
                          .arg(displayPrio_).arg(least).arg(greatest).arg(off ? "、CUDA_VIEWER_DISPLAY_PRIO=0 で既定" : "");
    return displayPrio_;
}

void VideoEngine::setInteropNonBlocking(bool nb)
{
    if (nb == interopNonBlocking_ && interop_stream) return;
    if (interop_stream) { cudaStreamSynchronize(interop_stream); cudaStreamDestroy(interop_stream); interop_stream = nullptr; }
    cudaStreamCreateWithPriority(&interop_stream, nb ? cudaStreamNonBlocking : cudaStreamDefault, displayStreamPriority());
    interopNonBlocking_ = nb;
    qDebug().noquote() << QString("[VideoEngine] 変換のストリーム: %1")
                          .arg(nb ? "non-blocking（デコード完了をイベントで待ち、枠の使い回しはデコーダが待つ）"
                                  : "blocking（CUDA の既定ストリームと同期する。保険）");
}

void VideoEngine::upload(const VideoFrame& Frame)
{
    if (!initialize_completed_flag) return;
    EngineSwapLock swapLock;       // swap の排他（makeCurrent より前。GL を呼ぶ前に）
    if (!makeCurrent()) return;
    EngineGlSerialLock glSerial;   // 診断（CUDA_VIEWER_GL_SERIALIZE）

    // 変換のストリーム: デコーダが枠の使い回しを待つコマ（consumed 付き）なら non-blocking、そうでなければ blocking
    setInteropNonBlocking(Frame.consumed != nullptr);

    // 解像度・処理経路（8bit / 10bit）の変更に対応（寸法は 1 度だけ計算して使い回す）
    //   10bit 以上の素材は 10bit 経路（テクスチャ RGBA16）、それ以外は 8bit 経路（RGBA8）
    const int want_w = VideoInfo.width  * VideoInfo.width_scale;
    const int want_h = VideoInfo.height * VideoInfo.height_scale;
    const bool want16 = wantsRgba16(Frame);
    if (want_w != width_ || want_h != height_ || want16 != rgba16_) {
        if (want16 != rgba16_)
            qDebug() << "[VideoEngine] 処理経路:" << (want16 ? "10bit（RGBA16）" : "8bit（RGBA8）");
        rgba16_ = want16;
        initCudaTexture(want_w, want_h);
        initTextureCuda(want_w, want_h);
        initCudaScreenshot(want_w, want_h);
        setShaderUniform(want_w, want_h);
        initCudaHist();
        width_  = want_w;
        height_ = want_h;
        frame_valid_ = false;
        // 作り直したテクスチャにこのフレームをそのまま書いて描画する（捨てると、一時停止中に
        //   1 枚だけ届いた場合に次のフレームまで画面が空になる）
    }

    FrameNo = Frame.FrameNo;

    if (Frame.src_mode == SRC_NV12_TILE) {
        if (Frame.tile_count <= 0 || !Frame.d_y[0]) {
            qDebug() << "入力データがNULLです(NV12 tile)";
            return;
        }
    } else if (Frame.src_mode == SRC_YUV_PLANE) {
        if (Frame.plane_format == YUVFMT_NONE || !Frame.d_plane[0]) {
            qDebug() << "入力データがNULLです(YUV plane) fmt=" << Frame.plane_format;
            return;
        }
    } else {
        qWarning() << "[VideoEngine] src_mode が未設定です:" << Frame.src_mode;
        return;
    }

    // 性能 HUD: ここから upload の終わりまでを 1 フレームとして測る（OFF なら何もしない）
    perf_.frameBegin(this);
    pendingUploadNs_ = mono_now_ns();   // 表示の計測: upload → 画面に出るまで
    const qint64 pendingStartNs = pendingUploadNs_;

    // in-flight クランプ（K フレーム前の GPU 処理が終わるまで投入しない）
    const int fdIdx = frameDoneNo;
    if (frameDoneValid[fdIdx]) {
        const qint64 tw = mono_now_ns();
        cudaEventSynchronize(frameDone[fdIdx]);
        upWaitMs_ = (mono_now_ns() - tw) / 1e6;   // 計測（CSV の up_wait_ms）: 2 つ前のコマの GPU 処理を待った時間
    } else {
        upWaitMs_ = 0;
    }

    cudaArray_t array;
    const qint64 tm = mono_now_ns();
    cudaError_t err = cudaGraphicsMapResources(1, &cudaResource1, interop_stream);
    upMapMs_ = (mono_now_ns() - tm) / 1e6;        // 計測（CSV の up_map_ms）: 入力テクスチャの map（GL の完了を待つ）
    if (err != cudaSuccess) {
        qDebug() << "cudaGraphicsMapResources error:" << cudaGetErrorString(err);
        return;
    }
    err = cudaGraphicsSubResourceGetMappedArray(&array, cudaResource1, 0, 0);
    if (err != cudaSuccess) {
        qDebug() << "cudaGraphicsSubResourceGetMappedArray error:" << cudaGetErrorString(err);
        cudaGraphicsUnmapResources(1, &cudaResource1, interop_stream);
        return;
    }

    {
        // surface object は「この map で得た array」から毎回作る
        const int si = inputSurfRetire.acquire();
        cudaSurfaceObject_t surf = 0;
        if (!createInputSurface(array, surf)) {
            cudaGraphicsUnmapResources(1, &cudaResource1, interop_stream);
            return;
        }
        inputSurfRetire.store(si, surf);

        // NVDEC の出力コピー完了を GPU 側で待つ
        if (Frame.decode_ready) {
            cudaStreamWaitEvent(interop_stream, Frame.decode_ready, 0);
        }
        // 計測（CSV の data_ready_ms / conv_done_ms）: 変換のストリームがここまで進んだ時刻 = コマのデータが揃った時刻を
        //   CPU のコールバックで記録する（コールバックの前後はストリームが止まるが、ずれは数十 µs）
        HostStamp* hs = &hostStamps_[(++uploadSeq_) % kHostStamps];
        hs->seq.store(uploadSeq_); hs->readyNs.store(-1); hs->convNs.store(-1);
        curUploadSeq_ = uploadSeq_;
        cudaLaunchHostFunc(interop_stream, [](void* p) { static_cast<HostStamp*>(p)->readyNs.store(mono_now_ns()); }, hs);

        perf_.convertBegin(interop_stream);   // 変換カーネルの時間（デコード完了待ちの後から測る）
        if (Frame.src_mode == SRC_NV12_TILE)
            rgba16_ ? p010ToSurface(Frame, surf) : mergeToSurface(Frame, surf);
        else
            yuvToSurface(Frame, surf);
        perf_.convertEnd(interop_stream);
        // デコーダへ「このコマのタイルを読み終えた」（リングの枠を使い回してよい）
        if (Frame.consumed) cudaEventRecord(Frame.consumed, interop_stream);
        cudaLaunchHostFunc(interop_stream, [](void* p) { static_cast<HostStamp*>(p)->convNs.store(mono_now_ns()); }, hs);

        inputSurfRetire.retire(si, interop_stream);
    }

    err = cudaGraphicsUnmapResources(1, &cudaResource1, interop_stream);
    if (err != cudaSuccess) {
        qDebug() << "cudaGraphicsUnmapResources error:" << cudaGetErrorString(err);
        return;
    }

    cudaEventRecord(frameDone[fdIdx], interop_stream);
    frameDoneValid[fdIdx] = true;
    frameDoneNo = (fdIdx + 1) % kMaxFramesInFlight;

    {
        const qint64 tf = mono_now_ns();
        FBO_Rendering(Frame);
        // FBO_Rendering の中で rendered_ に移した後なので、ここで書き足す（計測。CSV の up_fbo_ms / up_total_ms）
        if (rendered_.uploadNs == pendingStartNs) {
            rendered_.upFboMs   = (mono_now_ns() - tf) / 1e6;
            rendered_.upTotalMs = (mono_now_ns() - pendingStartNs) / 1e6;
        }
    }
    perf_.frameEnd();
    // upload にかかった CPU の時間（表示のペースが「今から間に合う vblank」を見積もる）
    {
        const double ms = (mono_now_ns() - pendingStartNs) / 1e6;
        if (ms > 0 && ms < 100) uploadCpuEmaMs_ += (ms - uploadCpuEmaMs_) * 0.1;
    }

    fpsCount++;
    if (fpsTimer.elapsed() >= 1000) {
        fps = fpsCount * 1000.0 / fpsTimer.elapsed();
        fpsCount = 0;
        fpsTimer.restart();
    }
}

void VideoEngine::rerender(const VideoFrame& Frame)
{
    // 裏の組がまだ無い（入れ替えた直後の空の組）ときは FBO_Rendering が作る
    if (!initialize_completed_flag || width_ <= 0 || height_ <= 0 || !inputTextureID) return;
    EngineSwapLock swapLock;       // swap の排他
    if (!makeCurrent()) return;
    EngineGlSerialLock glSerial;   // 診断（CUDA_VIEWER_GL_SERIALIZE）
    FBO_Rendering(Frame);
}

void VideoEngine::reset()
{
    frame_valid_ = false;
    hist_valid_  = false;
    frame_serial_++;
    h_hist_stats = HistStats{};           // 前のファイルの統計を持ち越さない（読み出し中のものも捨てる）
    histReadTaken_ = histReadNext_;
    // 表示の計測も次のファイルへ持ち越さない
    rendered_ = presented_ = ShownFrame{};
    readyLatCount_ = readyLatPos_ = 0;   // 別のファイル・解像度: GPU の処理の重さを測り直す
    readyLatMaxMs_ = -1.0;
    gpuWorkCount_ = gpuWorkPos_ = 0;
    gpuWorkP90Ms_ = -1.0;
    readySpanCount_ = readySpanPos_ = 0;
    readySpanP99Ms_ = -1.0;
    lateFrames_ = 0;
    if (timeline_) timeline_->resetChain();
    backRenderPending_.store(false);
    pending_       = false;     // 裏のコマは出さない
    releaseAtNs_   = 0;
    releaseAtGen_  = 0;
    nextReleaseNs_ = 0;
    frontReset_.store(true);    // 表は次の sync で消す（front_ を書くのは sync だけ）
    if (releaseTimer_) releaseTimer_->stop();
    pendingUploadNs_  = -1;
    lastPresentNs_    = -1;
    lastPresentFrame_ = -1;
    overwrittenSince_ = 0;
    prevTickNs_       = 0;
    prevVblankIdx_    = -1;
    prevVblankNs_     = 0;
    emit frameReady();
    armSwap();                 // 表を消す sync で両方の item が描き直される
    emit histogramChanged();
}

// ==============================================================
// FBO レンダリング（GLWidget::FBO_Rendering 相当）
// ==============================================================
void VideoEngine::FBO_Rendering(const VideoFrame& Frame)
{
    // エンコードから通常モード移行の場合はスキップ
    if ((prev_encode_state == STATE_ENCODING) && encode_state == STATE_NOT_ENCODE) {
        prev_encode_state = encode_state;
        return;
    }
    prev_encode_state = encode_state;

    // このコマを出してよい時刻（表示のペース。1 回の描画で使い捨て）
    const qint64 releaseAt = nextReleaseNs_;
    const quint64 releaseGen = nextReleaseGen_;
    const qint64 readySince = nextReadySinceNs_;
    nextReleaseNs_ = 0;
    nextReleaseGen_ = 0;
    nextReadySinceNs_ = 0;

    collectRetiredGl();
    // 裏の組が今の大きさ・形式でなければ作り直す（解像度が変わった後、前の表が裏に回ってきたとき）
    if (!fbo || backW_ != width_ || backH_ != height_ || backRgba16_ != rgba16_)
        createBackTargets(width_, height_);
    if (!fbo) return;
    // 描画スレッドが裏の組（前の表）を読み終えてから上書きする（GPU 側で待つ）
    waitBackFree();

    // 計測（CSV の proc_*）: このコマの GL の処理が GPU で始まった時刻
    const qint64 procCpuStartNs = mono_now_ns();
    GLuint procQs = 0;
    glGenQueries(1, &procQs);
    glQueryCounter(procQs, GL_TIMESTAMP);
    if (procCpuStartNs - gpuCalibNs_ > 1000000000LL) {   // GPU の時計と mono_now_ns の差（1 秒ごと）
        GLint64 g = 0;
        glGetInteger64v(GL_TIMESTAMP, &g);
        gpuCalibNs_  = mono_now_ns();
        gpuOffsetNs_ = gpuCalibNs_ - qint64(g);
    }

    if (filter_change_flag) {
        setShaderUniformEnable();
        filter_change_flag = false;
    }
    if (kernel_change_flag) {
        uploadKernels();
        kernel_change_flag = false;
    }

    const shader* passes[4];
    int nPass = 0;
    // 処理パスの順: colorcorrect → gaussian → sobel → averaging（ON のものだけ）
    //   colorcorrect は画像補正・色補正・トーンカーブを 1 パスで掛ける（いちばん先 = 補正後の画で
    //   エッジ・ぼかしを見る）
    if ((g_AppSettings.colorEnabled || g_AppSettings.rgbEnabled || g_AppSettings.curveEnabled) && Color_shader.progId)
        passes[nPass++] = &Color_shader;
    if (g_AppSettings.gaussianfilterEnabled)  passes[nPass++] = &Gaussian_shader;
    if (g_AppSettings.sobelfilterEnabled)     passes[nPass++] = &Sobel_shader;
    if (g_AppSettings.averagingfilterEnabled) passes[nPass++] = &Averaging_shader;
    // 全部 OFF のときは素通し 1 パス（u_filterEnabled=0）
    if (nPass == 0) passes[nPass++] = &Averaging_shader;

    // トーンカーブの表はユニット 2 に置いておく（色補正のパスが読む）
    if (curveTexID) {
        glActiveTexture(GL_TEXTURE2);
        glBindTexture(GL_TEXTURE_1D, curveTexID);
    }
    GLuint srcTex = inputTextureID;
    bool   toFbo  = ((nPass % 2) == 1);   // 最終パスが fbo に着地するように開始側を決める
    perf_.glMark(this, PerfMeter::FilterBegin);
    for (int i = 0; i < nPass; i++) {
        glBindFramebuffer(GL_FRAMEBUFFER, toFbo ? fbo : tempfbo);
        glViewport(0, 0, width_, height_);
        glClear(GL_COLOR_BUFFER_BIT);
        glUseProgram(passes[i]->progId);
        // 上下反転は 1 パス目（CUDA の入力 → GL の向き）だけ。2 パス目以降は前のパスの
        //   結果（すでに GL の向き）を読むので反転しない。texelSize.y の符号も合わせ、
        //   カーネルの「上の行」が常に画像の上を指すようにする
        glBindVertexArray(i == 0 ? vao : vaoNoFlip);
        glUniform2f(passes[i]->loc_texelSize, 1.0f / width_, (i == 0 ? 1.0f : -1.0f) / height_);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, srcTex);
        if (const int nb = procBands(); nb > 1) {
            // 診断 CUDA_VIEWER_PROC_BANDS=N: 上下 N 本の帯に分けて描き、帯ごとに GPU へ出す（glFlush）。1 つの大きな描画
            //   （16K のガウシアン 9x9 で約 20ms）の間、ウィンドウの描画が GPU の順番待ちで vblank に遅れるのを、帯の切れ目で
            //   割り込めるようにする狙い。結果は帯に分けない場合と同じ（パスの中の画素は互いに読まない）
            glEnable(GL_SCISSOR_TEST);
            for (int b = 0; b < nb; ++b) {
                const int y0 = height_ * b / nb, y1 = height_ * (b + 1) / nb;
                glScissor(0, y0, width_, y1 - y0);
                glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_INT, nullptr);
                glFlush();
            }
            glDisable(GL_SCISSOR_TEST);
        } else {
            glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_INT, nullptr);
        }
        srcTex = toFbo ? fboTextureID : tempTextureID;
        toFbo  = !toFbo;
    }
    perf_.glMark(this, PerfMeter::FilterEnd);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glBindVertexArray(0);
    glUseProgram(0);
    glBindTexture(GL_TEXTURE_2D, 0);
    if (curveTexID) {
        glActiveTexture(GL_TEXTURE2);
        glBindTexture(GL_TEXTURE_1D, 0);
        glActiveTexture(GL_TEXTURE0);
    }

    if (screenshot_flag) {
        screenshot_flag = false;
        doScreenshot(Frame);
    }

    if (encode_state == STATE_ENCODING) {
        glDeleteQueries(1, &procQs);   // 計測は表示のコマだけ
        downloadToGLTexture_and_Encode(Frame);
        return;
    }
    if (encode_state != STATE_NOT_ENCODE) { glDeleteQueries(1, &procQs); return; }

    // ---- 表示モード ----
    backHistValid_ = false;
    if (g_AppSettings.histgram_flag && histProgOk_ && vbo_hist && histSsbo_ && fboTextureID) {
        QElapsedTimer ht;
        if (perf_.enabled()) ht.start();
        histgram_Analysys();
        drawHistogram();
        if (perf_.enabled()) perf_.addHistogram(ht.nsecsElapsed() / 1e6);   // CPU で積む時間（GPU の完了は待たない）
    } else if (hist_valid_) {
        hist_valid_ = false;
        emit histogramChanged();
    }

    // ---- 表示専用の最終パス（比較・チャンネル・ゼブラ・タイル境界）: fbo → tempfbo ----
    //   fbo は変えないので、ヒストグラム・画像保存・エンコードには入らない
    displayTex_ = 0;
    const bool zebraOn = g_AppSettings.zebraEnabled && (g_AppSettings.zebra_high_on || g_AppSettings.zebra_low_on);
    const bool compareOn = g_AppSettings.compareEnabled;
    // タイル境界の段差（タイル分割された動画のときだけ）
    const int  tileCols = std::max(1, VideoInfo.width_scale), tileRows = std::max(1, VideoInfo.height_scale);
    const bool seamOn = g_AppSettings.seamEnabled && g_AppSettings.seam_highlight && (tileCols * tileRows > 1)
                        && width_ % tileCols == 0 && height_ % tileRows == 0;
    if (zebraProg_ && (zebraOn || g_AppSettings.channelEnabled || compareOn || seamOn)) {
        perf_.glMark(this, PerfMeter::DisplayBegin);
        glBindFramebuffer(GL_FRAMEBUFFER, tempfbo);
        glViewport(0, 0, width_, height_);
        glUseProgram(zebraProg_);
        // 縞の幅は映像の高さに比例（8K で約 40px）。縮小表示でも縞が潰れにくい
        glUniform1f(xl_.zPeriod, std::max(8.0f, height_ / 108.0f));
        glUniform1i(xl_.zOn, zebraOn);
        glUniform1i(xl_.zChannel, g_AppSettings.channelEnabled ? std::clamp(g_AppSettings.channel_mode, 0, 3) : -1);
        // 比較表示：補正前 = CUDA から来た入力テクスチャ（ユニット 1）
        glUniform1i(xl_.cOrig, 1);
        glUniform1i(xl_.cOn,   compareOn);
        glUniform1i(xl_.cDir,  std::clamp(g_AppSettings.compare_dir, 0, 1));
        glUniform1f(xl_.cPos,  std::clamp(g_AppSettings.compare_pos10, 0, 1000) / 1000.0f);
        glUniform1f(xl_.cLine, std::max(2.0f, height_ / 540.0f));   // 8K で 8px（縮小表示でも見える太さ）
        glUniform1i(xl_.sOn, seamOn);
        glUniform2i(xl_.sGrid, tileCols, tileRows);
        glUniform2i(xl_.sSize, width_ / tileCols, height_ / tileRows);
        glUniform1f(xl_.sThr,  std::clamp(g_AppSettings.seam_threshold, 1, 64) / 255.0f);
        glUniform1i(xl_.sBand, std::max(3, height_ / 360));          // 8K で ±12px（縮小表示でも見える幅）
        // 強調の色（QML の Theme.seamColors と同じ順）
        static const GLfloat kSeamColors[][3] = {
            {0.31f, 0.82f, 0.77f}, {1.00f, 0.10f, 0.90f}, {1.00f, 0.23f, 0.19f},
            {0.20f, 0.78f, 0.35f}, {1.00f, 0.84f, 0.04f}, {1.00f, 1.00f, 1.00f},
        };
        glUniform3fv(xl_.sColor, 1, kSeamColors[std::clamp(g_AppSettings.seam_highlight_color, 0, 5)]);
        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_2D, inputTextureID);
        glBindVertexArray(vaoNoFlip);      // fbo はすでに GL の向き
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, fboTextureID);
        glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_INT, nullptr);
        glBindVertexArray(0);
        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_2D, 0);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, 0);
        glUseProgram(0);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        perf_.glMark(this, PerfMeter::DisplayEnd);
        displayTex_ = tempTextureID;
    }

    // スポイト: このフレームの画素のコピーを積む（要求があるときだけ。待たない）
    if (pickX_ >= 0) pickIssue(Frame.FrameNo);

    // 表示の計測: 前に描いたコマがまだ表に入っていなければ、ここで上書きされて出ないまま消える
    if (pending_) ++overwrittenSince_;

    frame_valid_ = true;
    frame_serial_++;
    rendered_.serial   = frame_serial_;
    rendered_.frameNo  = Frame.FrameNo;
    rendered_.uploadNs = pendingUploadNs_ >= 0 ? pendingUploadNs_ : mono_now_ns();
    pendingUploadNs_   = -1;
    rendered_.tickNs        = Frame.t_tick_ns;
    rendered_.decodeBeginNs = Frame.t_decode_begin_ns;
    rendered_.emitNs        = Frame.t_emit_ns;
    rendered_.upSeq         = curUploadSeq_;   // upload の時だけ（rerender は 0）
    curUploadSeq_           = 0;
    rendered_.recvNs        = Frame.t_recv_ns;
    rendered_.paced         = Frame.paced;
    rendered_.wakePlanNs    = Frame.t_wake_plan_ns;
    rendered_.wakeNs        = Frame.t_wake_ns;
    rendered_.pendWaits     = Frame.pend_waits;
    rendered_.dropped       = Frame.paced_dropped;
    rendered_.releaseNs     = releaseAt;
    rendered_.releaseGen    = releaseGen;
    rendered_.readySinceNs  = readySince;
    rendered_.upWaitMs      = upWaitMs_;
    rendered_.upMapMs       = upMapMs_;
    rendered_.upFboMs       = -1;
    rendered_.upTotalMs     = -1;
    upWaitMs_ = upMapMs_ = -1;
    pending_     = true;          // 次の sync で表に入る（releaseAt より後の sync で）
    backHeldNotReady_ = false;
    releaseAtGen_ = releaseGen;
    releaseAtNs_  = releaseGen > 0 ? 0 : releaseAt;   // sync の回数で数えるときは時刻では止めない（時刻は CSV・保険のタイマーだけ）
    {   // 計測: このコマの GL の処理が GPU で終わった時刻（読むのは画面に出たとき。onFrameSwapped）
        GLuint procQe = 0;
        glGenQueries(1, &procQe);
        glQueryCounter(procQe, GL_TIMESTAMP);
        gpuQs_.push_back({rendered_.serial, procQs, procQe, procCpuStartNs, curHistQs_, curHistQe_});
        curHistQs_ = curHistQe_ = 0;
        while (gpuQs_.size() > 16) {
            deleteGpuQ(gpuQs_.front());
            gpuQs_.pop_front();
        }
    }
    publishFrameFence();
    emit frameReady();
    // 出してよい時刻を待たないコマ: 両方の item が frameReady で update() した → 次の sync で入れ替えてよい
    //   （時刻を待つコマは kickPresent が armSwap する）
    if (!waitingRelease()) armSwap();

    // 出してよい時刻を待つコマ: 普段は拍（swap の直後の kickPresent）が拾う。swap が来ないとき（描画が止まっていた）の保険に、
    //   出す vblank の 1 つ前の vblank の 1/4 周期後にもタイマーで拾わせる（そのときまだ裏に残っていれば）。
    //   出してよい時刻は 2 つ前と 1 つ前の vblank の間（PlayerController::tryPresent）なので、その 3/4 周期後。
    //   それより前に拾うと、1 つ前の vblank より前の sync で入って 1 vblank 早く出てしまう
    if (releaseTimer_) {
        const qint64 now = mono_now_ns();
        if (releaseAt > 0) {
            qint64 vb = 0; double per = 0;
            const qint64 kickAt = releaseAt + (vblankGrid(vb, per) ? qint64(per * 0.75) : 12000000);
            releaseTimer_->start(std::max(0, int((kickAt - now + 500000) / 1000000)));
        } else {
            releaseTimer_->stop();
        }
    }
}

// ==============================================================
// 実際の vblank の格子（DWM）
//   DwmGetCompositionTimingInfo（hwnd = nullptr: 画面合成全体）の qpcVBlank と qpcRefreshPeriod を使う。
//   cRefresh（通し番号）は qpcVBlank と食い違うことがあったので使わない（番号が要るときは時刻の差から数える）。
//   周期が 3〜50ms から外れる値（モード切り替えの途中など）は捨てる
// ==============================================================
// vblank の格子の出どころか周期が変わったらログに出す（モニターの移動・リフレッシュの変更・VblankClock が測れなくなった）
void VideoEngine::logGridChange(int src, double perNs) const
{
    if (src == loggedGridSrc_ && (perNs <= 0 || std::abs(perNs - loggedGridPer_) < loggedGridPer_ * 0.02)) return;
    loggedGridSrc_ = src;
    loggedGridPer_ = perNs;
    qDebug().noquote() << QString("[VideoEngine] vblank の時刻: %1、周期 %2ms（%3Hz）")
                          .arg(src == 1 ? "ウィンドウのモニター（VblankClock）" : src == 0 ? "DWM（メインのモニター）" : "取れない")
                          .arg(perNs / 1e6, 0, 'f', 3).arg(perNs > 0 ? 1e9 / perNs : 0.0, 0, 'f', 2);
}

bool VideoEngine::vblankGrid(qint64& vbNs, double& perNs) const
{
    // ウィンドウがあるモニターの vblank（VblankClock）。メインと違うリフレッシュのモニターでも正しい
    if (VblankClock::instance().grid(vbNs, perNs)) {
        lastGridSrc_ = 1; logGridChange(1, perNs);
        gridAnchorNs_.store(vbNs); gridPerNs_.store(qint64(perNs));   // 描画スレッドへ（waitRenderStart）
        return true;
    }
    lastGridSrc_ = -1;
#ifdef Q_OS_WIN
    static const LARGE_INTEGER freq = [] { LARGE_INTEGER f; QueryPerformanceFrequency(&f); return f; }();
    if (freq.QuadPart <= 0) return false;
    DWM_TIMING_INFO ti{};
    ti.cbSize = sizeof(ti);
    if (FAILED(DwmGetCompositionTimingInfo(nullptr, &ti)) || ti.qpcRefreshPeriod == 0 || ti.qpcVBlank == 0) return false;
    const long long fq = freq.QuadPart;
    const ULONGLONG q  = ti.qpcVBlank;   // MSVC の steady_clock（mono_now_ns）と同じ換算
    vbNs  = qint64((long long)(q / fq) * 1000000000LL + (long long)(q % fq) * 1000000000LL / fq);
    perNs = double(ti.qpcRefreshPeriod) * 1e9 / double(fq);
    const bool ok = perNs >= 3e6 && perNs <= 50e6;
    if (ok) { lastGridSrc_ = 0; gridAnchorNs_.store(vbNs); gridPerNs_.store(qint64(perNs)); }
    logGridChange(ok ? 0 : -1, ok ? perNs : 0);
    return ok;
#else
    Q_UNUSED(vbNs); Q_UNUSED(perNs);
    return false;
#endif
}

// ==============================================================
// 表示の計測（画面に出たフレーム）
//   sync（syncFront）で表に入れたコマ → 描画スレッドの swap → QQuickWindow::frameSwapped
//   → onRenderThreadSwapped（描画スレッド。時刻と、表にあったコマを控える）→ onFrameSwapped（GUI スレッド。Queued）
//   swap は vsync で戻るので、frameSwapped の時刻 ≒ 画面に出た時刻
//   （ドライバがフリップを溜めるときは実際の表示はそれより後になりうる。間隔のばらつきを見る目的には足りる）
// ==============================================================

void VideoEngine::setSteadyPlayback(bool on)
{
    steady_ = on;
    if (!on) {
        // 一時停止・シーク・逆再生の間は起点を捨てる（再開直後の長い間隔を数えない）
        lastPresentNs_    = -1;
        lastPresentFrame_ = -1;
        overwrittenSince_ = 0;
        prevTickNs_       = 0;
        prevVblankIdx_    = -1;
        prevVblankNs_     = 0;
        lateFrames_       = 0;
        if (timeline_) timeline_->resetChain();   // 再開後のコマと、止める前のコマの vblank を比べない
        perf_.resetTiming();
    }
}

void VideoEngine::onFrameSwapped(qint64 now, qint64 afterRender, const ShownFrame& painted, quint64 syncGenAtSwap,
                                 const RenderGpu& rg, unsigned presentId)
{
    // 拍: swap の直後（描画スレッドが空いている）に次の sync。vsync の swap は vblank で戻るので sync は vblank の直後に来て、
    //   その描画の swap が次の vblank に出る。出してよい時刻を過ぎたコマがあれば、この sync で表に入る
    {   // 計測（CSV の swap_to_gui_max_ms）: 描画スレッドの swap から、GUI スレッドがこの通知を処理し始めるまで（GUI の混み具合）
        const double lag = (mono_now_ns() - now) / 1e6;
        if (lag > swapToGuiMaxMs_) swapToGuiMaxMs_ = lag;
    }
    //   ただし、この swap の後にもう sync が済んでいれば（描画スレッドは次の描画・swap の最中）拍は打たない。その swap の通知が
    //   次に来るので、そのとき打つ。打つと描画スレッドの swap（vsync で次の vblank まで）が終わるまで GUI スレッドが待ち、
    //   その間に次の swap の通知が溜まる → それに応えてまた待つ…と 1 つずれたまま毎周期 約 16ms 止まり続けていた
    //   （CSV の kick_max_ms 約 16ms・swap_to_gui_max_ms 約 17ms。コマの受け取りが 2 vblank 遅れ、刻みを取りこぼして 55〜57fps）
    //   swap がすぐ戻る環境（ドライバの垂直同期がアプリ任せ・G-SYNC・全画面の独立フリップなど）では、そのまま打つと
    //   「swap → すぐ sync → swap …」と空回りする。拍を打ってから周期の半分も経たずに swap が戻ったら、次の vblank の 1ms 後に打つ。
    //   swap が vblank まで止まる環境と同じく、sync は vblank の直後に 1 回になり、コマが出る vblank も揃う
    if (g_vsync_paced && !heartbeat_) {   // 描画スレッドの待ち（waitRenderStart）が使う vblank の格子を新しくしておく
        qint64 vb0 = 0; double per0 = 0;
        vblankGrid(vb0, per0);
    }
    // swap の排他: 拍の sync の前に錠を取り、sync（裏が空く）→ 次のコマの upload（swapReturned → tryPresent）を済ませてから放す。
    //   描画スレッドは sync の後の描画を終えて swap に入る前（afterRendering）にこの錠を待つので、upload が swap と重ならず、
    //   GUI スレッドも swap を待たない。拍の外（描画スレッドが swap 中）なら取れないので取らない（tryPresent が swap の最中を見送る）
    const bool swapLocked = swapExclusive() && s_swapMutex.tryLock();
    if (heartbeat_ && syncGen_.load() == syncGenAtSwap) {
        qint64 vb = 0; double per = 0;
        const bool grid = vblankGrid(vb, per);
        if (grid && lastKickNs_ > 0) noteSwapBlocking((now - lastKickNs_) / per);
        if (grid && heartbeatTimer_ && lastKickNs_ > 0 && now - lastKickNs_ < qint64(per * 0.5)) {
            const qint64 t = mono_now_ns();
            const qint64 nextVb = vb + qint64(std::ceil(double(t - vb) / per) * per);
            ++spinGuards_;
            heartbeatTimer_->start(std::max(0, int((nextVb + 1000000 - t + 500000) / 1000000)));
        } else {
            kickPresent();
        }
    }
    if (swapExclusive()) emit swapReturned();   // 同じスレッドの接続: その場で tryPresent（錠を持ったまま upload）
    if (swapLocked) s_swapMutex.unlock();

    // swap の回数と時間は同じフレームの描き直しも数える（二重に描いていないか、swap が止まっていないか）
    const double swapMs = afterRender > 0 ? (now - afterRender) / 1e6 : -1.0;
    ++swapsSincePresent_;
    if (swapMs > swapMaxMsSince_) swapMaxMsSince_ = swapMs;

    // 表示の実績: 新しいコマを初めて運んだ present を登録し、画面に出たと分かったコマが予定の vblank に出たかを見る
    //   （同じフレームの描き直しの present でも、統計が進めば前のコマの結果が分かる）
    const bool newFrame = painted.serial != 0 && painted.serial != presented_.serial;
    if (timeline_) {
        if (newFrame) timeline_->addFrame(steady_ && painted.releaseGen > 0 ? presentId : 0, painted.entryGen);
        lateFrames_ += timeline_->resolve();
    }
    // 同じフレームの描き直し（UI だけの更新・ズーム・出す時刻待ち）は表示として数えない
    if (!newFrame) return;
    // このコマの GPU の処理が終わった時刻（計測。ログを取っていなくても毎回読む: readyLatencyMs）
    const ProcGpu procH = takeProcGpu(painted.serial);
    if (procH.gpuEndNs > 0 && painted.uploadNs > 0) noteReadyLatency((procH.gpuEndNs - painted.uploadNs) / 1e6);
    // 1 コマの GPU の仕事の時間 = 変換（CUDA。データが揃ってから変換が終わるまで）＋ GL の処理（フィルタ・ヒストグラム・表示の
    //   最終パス。GL タイムスタンプの始まりから終わり）。待ち時間は含まない（gpuWorkMs）
    if (procH.gpuEndNs > 0 && procH.gpuStartNs > 0 && painted.upSeq > 0) {
        const HostStamp& h = hostStamps_[painted.upSeq % kHostStamps];
        double convMs = 0;
        if (h.seq.load() == painted.upSeq) {
            const qint64 rd = h.readyNs.load(), cv = h.convNs.load();
            if (rd > 0 && cv > rd) convMs = (cv - rd) / 1e6;
        }
        noteGpuWork(convMs + (procH.gpuEndNs - procH.gpuStartNs) / 1e6);
    }
    noteReadySpan(painted, procH.gpuEndNs);
    const double intervalMs = lastPresentNs_ >= 0 ? (now - lastPresentNs_) / 1e6 : -1.0;
    const double uploadIvMs = (lastPresentNs_ >= 0 && presented_.uploadNs >= 0 && painted.uploadNs >= 0)
                              ? (painted.uploadNs - presented_.uploadNs) / 1e6 : -1.0;
    const double latencyMs  = painted.uploadNs >= 0 ? (now - painted.uploadNs) / 1e6 : -1.0;
    const int    step       = lastPresentFrame_ >= 0 ? painted.frameNo - lastPresentFrame_ : 1;
    const int    overwritten = overwrittenSince_;

    if (steady_) perf_.addPresent(intervalMs, latencyMs, step, overwritten);

    // 取りこぼしの分類（classifyMiss。表示のペースのデコードの上限と表示の間隔が使う。CSV の miss）
    //   予定の間隔は PlayerController::presentEveryVblanks（重い処理では 2〜3 vblank ごとに出す）。以前は予定に関係なく 1.5 周期で
    //   数えていたので、重い処理で 3 vblank ごとに出すと毎回「取りこぼし 100%」になり、デコードの上限がリフレッシュまで下がっていた
    //   （処理を外した後、上限が 10% ずつ戻るのに約 30 秒かかった）
    const int missCls = classifyMiss(intervalMs, painted);
    const double presSwapMax = swapMaxMsSince_, presGuiLag = swapToGuiMaxMs_;

    // CSV（CUDA_VIEWER_PRESENT_LOG=<パス>。最初の表示で開く）
    if (!presentLogTried_) {
        presentLogTried_ = true;
        // 前後の空白・タブは捨てる（Qt Creator の実行環境に貼ったときに末尾のタブが入り、開けなかったことがある）
        const QString path = qEnvironmentVariable("CUDA_VIEWER_PRESENT_LOG").trimmed();
        if (!path.isEmpty()) {
            presentLogFile_ = std::make_unique<QFile>(path);
            if (presentLogFile_->open(QIODevice::WriteOnly | QIODevice::Truncate | QIODevice::Text)) {
                presentLog_ = std::make_unique<QTextStream>(presentLogFile_.get());
                *presentLog_ << "t_ms,frame_no,step,present_interval_ms,upload_interval_ms,upload_to_present_ms,overwritten,steady,"
                                "tick_interval_ms,tick_to_begin_ms,decode_ms,emit_to_recv_ms,recv_to_upload_ms,"
                                "vblank_idx,vblank_step,swap_phase,refresh_ms,paced,"
                                "swaps,swap_ms,swap_max_ms,sync_late_ms,pend_waits,dropped,vb_src,"
                                "up_wait_ms,up_map_ms,up_fbo_ms,up_total_ms,kick_max_ms,kick_sum_ms,swap_to_gui_max_ms,"
                                "miss,target_fps,cap_fps,over,"
                                "proc_q_ms,proc_gpu_ms,proc_end_to_sync_ms,proc_end_to_v_ms,rnd_q_ms,rnd_gpu_ms,rnd_end_to_v_ms,"
                                "data_ready_ms,conv_done_ms,ready_to_v_ms,interop_nb,"
                                "hist_gpu_ms,disp_prio,not_ready,ready_lat_ms,gpu_work_ms,ready_span_ms,feedback,free_to_up_ms\n";
                logT0Ns_ = now;
                renderStampsOn_.store(true);
                qDebug().noquote() << QString("[VideoEngine] 表示のログ: %1（t_ms の起点 t0 = %2 ms。CUDA_VIEWER_LOG_FILE の行頭と同じ時計）")
                                      .arg(path).arg(now / 1e6, 0, 'f', 3);
            } else {
                qWarning() << "[VideoEngine] 表示のログを開けません:" << path;
                presentLogFile_.reset();
            }
        }
    }
    if (presentLog_) {
        // 受け渡しの内訳（ms。どれかの時刻が無ければ -1）
        auto span = [](qint64 a, qint64 b) { return (a > 0 && b > 0) ? (b - a) / 1e6 : -1.0; };
        const ShownFrame& f = painted;
        const double tickIv   = span(prevTickNs_, f.tickNs);
        const double tickBeg  = span(f.tickNs, f.decodeBeginNs);
        const double decodeMs = span(f.decodeBeginNs, f.emitNs);
        const double emitRecv = span(f.emitNs, f.recvNs);
        const double recvUp   = span(f.recvNs, f.uploadNs);

        // 実際の vblank（DWM）。swap が戻った後の最初の vblank の番号と、swap がリフレッシュ周期のどこで起きたか（0..1。
        //   1 に近い = vblank の直前で間に合うかぎりぎり）。ウィンドウ表示では DWM が次の vblank で合成するので、
        //   vblank_step（前のフレームとの vblank の差）が実際に画面に出ていた vblank の数（遅れが一定なら）
        qint64 vbIdx = -1; long long vbStep = -1; double phase = -1, refreshMs = -1;
        {
            qint64 vbNs = 0; double perNs = 0;
            if (vblankGrid(vbNs, perNs)) {
                const double k  = double(now - vbNs) / perNs;          // 最後の vblank から何周期後に swap したか
                const double kf = std::floor(k);
                phase     = k - kf;
                const qint64 nextVb = vbNs + qint64((kf + 1) * perNs);  // swap の後の最初の vblank
                // 番号は時刻の差から数える（DWM の cRefresh は qpcVBlank と食い違うことがあり使わない）
                if (prevVblankIdx_ >= 0 && prevVblankNs_ > 0) {
                    vbStep = std::llround(double(nextVb - prevVblankNs_) / perNs);
                    vbIdx  = prevVblankIdx_ + vbStep;
                } else {
                    vbIdx = 0;
                }
                prevVblankNs_ = nextVb;
                refreshMs     = perNs / 1e6;
            }
        }
        auto num = [](double v) { return QString::number(v, 'f', 3); };
        // GPU の時刻（計測）: 処理（engine）は画面に出たこのコマの分を読む。狙った vblank V = 出してよい時刻 ＋ 1 周期 ＋ 0.5ms
        //   （表示のペースのコマだけ。PlayerController::tryPresent）。差は正なら間に合っている余裕、負なら遅れ
        auto gpuSpan = [](qint64 a, qint64 b) { return (a > 0 && b > 0) ? (b - a) / 1e6 : -9999.0; };
        const ProcGpu& proc = procH;
        // コマのデータが揃った時刻・変換が終わった時刻（CPU のコールバック。upload したコマだけ）
        qint64 hsReady = -1, hsConv = -1;
        if (f.upSeq > 0) {
            const HostStamp& h = hostStamps_[f.upSeq % kHostStamps];
            if (h.seq.load() == f.upSeq) { hsReady = h.readyNs.load(); hsConv = h.convNs.load(); }
        }
        qint64 targetV = -1;
        {
            qint64 vb2 = 0; double per2 = 0;
            if (f.releaseNs > 0 && vblankGrid(vb2, per2)) targetV = f.releaseNs + qint64(per2 * 1.5);   // 出してよい時刻は V − 1.5 周期
        }
        *presentLog_ << num((now - logT0Ns_) / 1e6) << ',' << f.frameNo << ',' << step << ','
                     << num(intervalMs) << ',' << num(uploadIvMs) << ','
                     << num(latencyMs) << ',' << overwritten << ',' << (steady_ ? 1 : 0) << ','
                     << num(tickIv) << ',' << num(tickBeg) << ',' << num(decodeMs) << ','
                     << num(emitRecv) << ',' << num(recvUp) << ','
                     << vbIdx << ',' << vbStep << ',' << QString::number(phase, 'f', 4) << ',' << num(refreshMs) << ','
                     << f.paced << ','
                     << swapsSincePresent_ << ',' << num(swapMs) << ',' << num(swapMaxMsSince_) << ','
                     << num(f.releaseNs > 0 && f.syncNs > 0 ? (f.syncNs - f.releaseNs) / 1e6 : -1.0) << ','
                     << f.pendWaits << ',' << f.dropped << ',' << lastGridSrc_ << ','
                     << num(f.upWaitMs) << ',' << num(f.upMapMs) << ',' << num(f.upFboMs) << ',' << num(f.upTotalMs) << ','
                     << num(kickMaxMs_) << ',' << num(kickSumMs_) << ',' << num(swapToGuiMaxMs_) << ','
                     << missCls << ',' << num(diagTargetFps_) << ',' << num(diagCapFps_) << ',' << (diagOver_ ? 1 : 0) << ','
                     << num(gpuSpan(proc.cpuStartNs, proc.gpuStartNs)) << ',' << num(gpuSpan(proc.gpuStartNs, proc.gpuEndNs)) << ','
                     << num(gpuSpan(proc.gpuEndNs, f.syncNs)) << ',' << num(gpuSpan(proc.gpuEndNs, targetV)) << ','
                     << num(gpuSpan(rg.cpuBeginNs, rg.gpuStartNs)) << ',' << num(gpuSpan(rg.gpuStartNs, rg.gpuEndNs)) << ','
                     << num(gpuSpan(rg.gpuEndNs, targetV)) << ','
                     << num(gpuSpan(f.emitNs, hsReady)) << ',' << num(gpuSpan(hsReady, hsConv)) << ','
                     << num(gpuSpan(hsReady, targetV)) << ',' << (interopNonBlocking_ ? 1 : 0) << ','
                     << num(proc.histGpuMs) << ','
                     << displayPrio_ << ',' << notReadyHolds_.exchange(0) << ',' << num(readyLatMaxMs_) << ',' << num(gpuWorkP90Ms_) << ','
                     << num(readySpanP99Ms_) << ',' << (hasDisplayFeedback() ? 1 : 0) << ','
                     << num(span(presented_.syncNs, f.uploadNs)) << '\n';   // 裏が空いてから upload を始めるまで（GUI スレッドの待ち）
        if (++presentLogLines_ % 120 == 0) presentLog_->flush();
        prevTickNs_    = f.tickNs;
        prevVblankIdx_ = vbIdx;
    }

    swapsSincePresent_ = 0;
    kickMaxMs_ = kickSumMs_ = 0;
    swapToGuiMaxMs_ = 0;
    swapMaxMsSince_    = -1;
    emit framePresented(now, missCls, presSwapMax, presGuiLag);   // 受け手は Queued で受けること（描画の途中で QML を動かさない）
    presented_        = painted;
    lastPresentNs_    = now;
    lastPresentFrame_ = painted.frameNo;
    overwrittenSince_ = 0;
}

void VideoEngine::setShaderUniformEnable()
{
    glUseProgram(Gaussian_shader.progId);
    glUniform1i(Gaussian_shader.loc_filterEnabled, g_AppSettings.gaussianfilterEnabled);
    glUseProgram(Sobel_shader.progId);
    glUniform1i(Sobel_shader.loc_filterEnabled, g_AppSettings.sobelfilterEnabled);
    glUseProgram(Averaging_shader.progId);
    glUniform1i(Averaging_shader.loc_filterEnabled, g_AppSettings.averagingfilterEnabled);

    // ソーベルの u_mode: 0 = Widgets 版の従来動作、1 = エッジのみ（輝度）、2 = ピーキング
    //   QML 版は sobel_mode（0/1）を 1/2 にして渡す（下の xl_.sobelMode）
    static const float kPeakColors[][3] = {
        {1.00f, 0.23f, 0.19f}, {0.20f, 0.78f, 0.35f}, {0.04f, 0.52f, 1.00f},
        {1.00f, 0.84f, 0.04f}, {1.00f, 1.00f, 1.00f},
    };
    const int ci = std::clamp(g_AppSettings.peaking_color, 0, 4);
    if (Color_shader.progId) {
        const AppSettings& a = g_AppSettings;
        glUseProgram(Color_shader.progId);
        glUniform1i(Color_shader.loc_filterEnabled, 1);
        glUniform1f(cl_.brightness, std::clamp(a.color_brightness, -100, 100) / 200.0f);    // ±0.5
        glUniform1f(cl_.contrast,   1.0f + std::clamp(a.color_contrast, -100, 100) / 100.0f); // 0..2 倍
        glUniform1f(cl_.shadows,    std::clamp(a.color_shadows, -100, 100) / 100.0f);         // -1..1
        glUniform1f(cl_.highlights, std::clamp(a.color_highlights, -100, 100) / 100.0f);      // -1..1
        glUniform1f(cl_.gamma,      std::clamp(a.color_gamma100, 10, 300) / 100.0f);
        glUniform1f(cl_.saturation, std::clamp(a.color_saturation, 0, 200) / 100.0f);
        glUniform1i(cl_.toneOn, a.colorEnabled);
        glUniform1i(cl_.rgbOn,  a.rgbEnabled);
        GLfloat gain[3], offset[3], gamma[3];
        for (int i = 0; i < 3; ++i) {
            gain[i]   = std::clamp(a.rgb_gain[i], 0, 200) / 100.0f;
            offset[i] = std::clamp(a.rgb_offset[i], -100, 100) / 200.0f;   // ±0.5
            gamma[i]  = std::clamp(a.rgb_gamma100[i], 10, 300) / 100.0f;
        }
        glUniform3fv(cl_.gain, 1, gain);

        // 色温度・ティント → R/G/B の倍率。輝度（Rec.709）で割って明るさが変わらないようにする
        const float t = std::clamp(a.color_temperature, -100, 100) / 100.0f;
        const float m = std::clamp(a.color_tint, -100, 100) / 100.0f;
        GLfloat wb[3] = { 1.0f + 0.25f * t, 1.0f - 0.25f * m, 1.0f - 0.25f * t };
        const float y = 0.2126f * wb[0] + 0.7152f * wb[1] + 0.0722f * wb[2];
        for (float& v : wb) v /= y;
        glUniform3fv(cl_.wb, 1, wb);

        // トーンカーブ：RGB 全体 → 各チャンネル の順に合成した 256 段の表を 1D テクスチャ（ユニット 2）へ
        glUniform1i(cl_.curveOn, a.curveEnabled);
        glUniform1i(cl_.curveTex, 2);
        if (a.curveEnabled) {
            const auto master = ToneCurve::lut(ToneCurve::parse(a.curve_pts[0]));
            std::array<float, 256> ch[3];
            for (int i = 0; i < 3; ++i) ch[i] = ToneCurve::lut(ToneCurve::parse(a.curve_pts[i + 1]));
            std::vector<float> rgb(256 * 3);
            for (int v = 0; v < 256; ++v) {
                const float m = master[v];                                   // 0..1
                for (int i = 0; i < 3; ++i) {
                    // 各チャンネルのカーブを m で線形補間して引く
                    const float f = m * 255.0f;
                    const int   lo = std::clamp(int(f), 0, 255), hi = std::min(lo + 1, 255);
                    rgb[v * 3 + i] = ch[i][lo] + (ch[i][hi] - ch[i][lo]) * (f - lo);
                }
            }
            if (!curveTexID) {
                glGenTextures(1, &curveTexID);
                glBindTexture(GL_TEXTURE_1D, curveTexID);
                glTexParameteri(GL_TEXTURE_1D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
                glTexParameteri(GL_TEXTURE_1D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
                glTexParameteri(GL_TEXTURE_1D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
                glTexImage1D(GL_TEXTURE_1D, 0, GL_RGB32F, 256, 0, GL_RGB, GL_FLOAT, nullptr);
            }
            glBindTexture(GL_TEXTURE_1D, curveTexID);
            glTexSubImage1D(GL_TEXTURE_1D, 0, 0, 256, GL_RGB, GL_FLOAT, rgb.data());
            glBindTexture(GL_TEXTURE_1D, 0);
        }
        glUniform3fv(cl_.offset, 1, offset);
        glUniform3fv(cl_.rgbGamma, 1, gamma);
    }

    glUseProgram(Gaussian_shader.progId);
    if (xl_.gMode >= 0)   glUniform1i(xl_.gMode, g_AppSettings.gaussian_mode == 1 ? 1 : 0);
    if (xl_.gAmount >= 0) glUniform1f(xl_.gAmount, std::clamp(g_AppSettings.sharpen_amount, 0, 500) / 100.0f);

    glUseProgram(Sobel_shader.progId);
    if (xl_.sobelMode >= 0)      glUniform1i(xl_.sobelMode, g_AppSettings.sobel_mode == 1 ? 2 : 1);
    if (xl_.sobelThreshold >= 0) glUniform1f(xl_.sobelThreshold, std::clamp(g_AppSettings.peaking_threshold, 0, 100) / 100.0f);
    if (xl_.sobelColor >= 0)     glUniform3fv(xl_.sobelColor, 1, kPeakColors[ci]);

    if (zebraProg_) {
        glUseProgram(zebraProg_);
        glUniform1i(xl_.zTex, 0);
        glUniform1i(xl_.zHighOn, g_AppSettings.zebra_high_on);
        glUniform1f(xl_.zHigh,   std::clamp(g_AppSettings.zebra_high_level, 0, 100) / 100.0f);
        glUniform1i(xl_.zLowOn,  g_AppSettings.zebra_low_on);
        glUniform1f(xl_.zLow,    std::clamp(g_AppSettings.zebra_low_level, 0, 100) / 100.0f);
    }
    glUseProgram(0);
}

void VideoEngine::setFilterKernel(bool gaussian, int size, const std::vector<float>& coeffs)
{
    KernelData& d = gaussian ? gaussKernel_ : avgKernel_;
    const int n = std::clamp(size | 1, 1, 9);
    if ((int)coeffs.size() < n * n) return;
    d.size = n;
    std::fill(std::begin(d.k), std::end(d.k), 0.0f);
    std::copy(coeffs.begin(), coeffs.begin() + n * n, d.k);
    kernel_change_flag = true;
}

void VideoEngine::uploadKernels()
{
    auto put = [this](const shader& s, const KernelData& d) {
        if (s.loc_radius < 0 || d.size <= 0) return;   // 未対応のシェーダ・未設定なら固定カーネルのまま
        glUseProgram(s.progId);
        glUniform1i(s.loc_radius, d.size / 2);
        if (s.loc_kernel >= 0) glUniform1fv(s.loc_kernel, 81, d.k);
    };
    put(Gaussian_shader, gaussKernel_);
    put(Averaging_shader, avgKernel_);
    glUseProgram(0);
}

// ==============================================================
// スポイト（フレーム単位・CUDA の非同期コピー）
//   描画したフレームごとに、指定位置の 1 画素（補正後 = fbo、補正前 = 入力テクスチャ）を
//   ピン留めしたホストメモリへ cudaMemcpy2DFromArrayAsync で積み、イベントで完了を確かめる
//   CPU は待たない。結果には「どのフレームの値か」を付ける（pickCollect → pickUpdated）
// ==============================================================
void VideoEngine::pickCollect()
{
    if (!pickPending_ || !pickEvent_) return;
    if (cudaEventQuery(pickEvent_) != cudaSuccess) return;   // まだ（待たない）
    pickPending_ = false;
    if (pickX_ < 0) return;                                   // 途中で停止された
    QVariantMap m;
    m["frame"] = pickReqFrame_;
    m["x"] = pickReqX_;  m["y"] = pickReqY_;
    if (pickReqRgba16_) {
        // 10bit 経路: RGBA16 を 10bit（0..1023）に直して返す
        const uint16_t* p = reinterpret_cast<const uint16_t*>(h_pick_);
        auto to10 = [](uint16_t v) { return int((v * 1023u + 32767u) / 65535u); };
        m["r"]  = to10(p[0]); m["g"]  = to10(p[1]); m["b"]  = to10(p[2]);
        m["r0"] = to10(p[4]); m["g0"] = to10(p[5]); m["b0"] = to10(p[6]);
        m["bits"] = 10;
    } else {
        m["r"]  = h_pick_[0]; m["g"]  = h_pick_[1]; m["b"]  = h_pick_[2];
        m["r0"] = h_pick_[4]; m["g0"] = h_pick_[5]; m["b0"] = h_pick_[6];
        m["bits"] = 8;
    }
    pickResult_ = m;
    emit pickUpdated();     // 表示もフレームごとに更新する
}

void VideoEngine::pickIssue(int frameNo)
{
    pickCollect();
    const int x = pickX_, y = pickY_;
    if (pickPending_ || x < 0 || y < 0 || x >= width_ || y >= height_) return;
    if (!cudaResource1 || !cudaResource2) return;

    if (!h_pick_) {
        if (cudaHostAlloc((void**)&h_pick_, 16, cudaHostAllocDefault) != cudaSuccess) { h_pick_ = nullptr; return; }
        cudaEventCreateWithFlags(&pickEvent_, cudaEventDisableTiming);
    }

    cudaGraphicsResource* res[] = { cudaResource2, cudaResource1 };
    if (cudaGraphicsMapResources(2, res, interop_stream) != cudaSuccess) return;
    cudaArray_t aAfter = nullptr, aBefore = nullptr;
    if (cudaGraphicsSubResourceGetMappedArray(&aAfter,  cudaResource2, 0, 0) == cudaSuccess &&
        cudaGraphicsSubResourceGetMappedArray(&aBefore, cudaResource1, 0, 0) == cudaSuccess) {
        // 補正後：fbo は GL の向き（下から数える）。補正前：入力テクスチャは上から数える
        //   1 画素は 8bit 経路 4 バイト（RGBA8）、10bit 経路 8 バイト（RGBA16）
        const size_t bpp = rgba16_ ? 8 : 4;
        cudaMemcpy2DFromArrayAsync(h_pick_ + 0,   bpp, aAfter,  size_t(x) * bpp, size_t(height_ - 1 - y), bpp, 1,
                                   cudaMemcpyDeviceToHost, interop_stream);
        cudaMemcpy2DFromArrayAsync(h_pick_ + bpp, bpp, aBefore, size_t(x) * bpp, size_t(y), bpp, 1,
                                   cudaMemcpyDeviceToHost, interop_stream);
        pickReqRgba16_ = rgba16_;
        cudaEventRecord(pickEvent_, interop_stream);
        pickPending_  = true;
        pickReqX_     = x;
        pickReqY_     = y;
        pickReqFrame_ = frameNo;
    }
    cudaGraphicsUnmapResources(2, res, interop_stream);
}

QVariantMap VideoEngine::pickResult()
{
    EngineSwapLock swapLock;       // swap の排他（GL の読み出し）
    pickCollect();
    return pickX_ < 0 ? QVariantMap() : pickResult_;
}

void VideoEngine::setShaderUniform(int width, int height)
{
    const shader* all[] = { &Gaussian_shader, &Sobel_shader, &Averaging_shader, &Color_shader };
    for (const shader* s : all) {
        if (!s->progId) continue;   // 色補正のシェーダが読めなかった場合
        glUseProgram(s->progId);
        glUniform1i(s->loc_tex, 0);
        glUniform2f(s->loc_texelSize, 1.0f / width, 1.0f / height);
    }
    glUseProgram(0);
}

// ==============================================================
// CUDA ↔ OpenGL のリソース（GLWidget と同じ）
// ==============================================================
void VideoEngine::initCudaTexture(int width, int height)
{
    inputSurfRetire.drain();

    if (cudaResource1) { cudaGraphicsUnregisterResource(cudaResource1); cudaResource1 = nullptr; }
    if (inputTextureID) { glDeleteTextures(1, &inputTextureID); inputTextureID = 0; }

    glGenTextures(1, &inputTextureID);
    glBindTexture(GL_TEXTURE_2D, inputTextureID);
    // 8bit 経路は RGBA8、10bit 経路は RGBA16（rgba16_）
    glTexImage2D(GL_TEXTURE_2D, 0, rgba16_ ? GL_RGBA16 : GL_RGBA8, width, height, 0, GL_RGBA,
                 rgba16_ ? GL_UNSIGNED_SHORT : GL_UNSIGNED_BYTE, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glBindTexture(GL_TEXTURE_2D, 0);

    // surface object を作るには SurfaceLoadStore で登録する
    cudaError_t err = cudaGraphicsGLRegisterImage(&cudaResource1, inputTextureID, GL_TEXTURE_2D,
                                                  cudaGraphicsRegisterFlagsSurfaceLoadStore);
    if (err != cudaSuccess) {
        qWarning() << "cudaGraphicsGLRegisterImage error:" << cudaGetErrorString(err);
        cudaResource1 = nullptr;
        glDeleteTextures(1, &inputTextureID);
        inputTextureID = 0;
    }
}

// 解像度・形式が変わったとき: 裏の組を作り直す。表の組は表示中なので触らず、次に裏へ回ってきたとき
//   FBO_Rendering が作り直す（大きさ・形式が今と違う組は使わない）
void VideoEngine::initTextureCuda(int width, int height)
{
    createBackTargets(width, height);
}

// 裏の組（fbo / tempfbo と、fbo の CUDA の登録 2 つ）を作る
void VideoEngine::createBackTargets(int width, int height)
{
    // 登録から作った texture object を先に片付ける（2 組で共用のリング）
    fboTexRetire.drain();

    if (cudaResource2)           { cudaGraphicsUnregisterResource(cudaResource2);           cudaResource2 = nullptr; }
    if (cudaResource_screenshot) { cudaGraphicsUnregisterResource(cudaResource_screenshot); cudaResource_screenshot = nullptr; }
    displayTex_ = 0;   // 作り直すので古い id を表示に使わない
    retireGl(fboTextureID, fbo);
    retireGl(tempTextureID, tempfbo);
    fboTextureID = fbo = tempTextureID = tempfbo = 0;
    backW_ = backH_ = 0;

    auto makeTarget = [this](GLuint& f, GLuint& t, int w, int h) {
        glGenFramebuffers(1, &f);
        glBindFramebuffer(GL_FRAMEBUFFER, f);
        glGenTextures(1, &t);
        glBindTexture(GL_TEXTURE_2D, t);
        // 入力テクスチャと同じ形式（8bit 経路 RGBA8 / 10bit 経路 RGBA16）
        glTexImage2D(GL_TEXTURE_2D, 0, rgba16_ ? GL_RGBA16 : GL_RGBA8, w, h, 0, GL_RGBA,
                     rgba16_ ? GL_UNSIGNED_SHORT : GL_UNSIGNED_BYTE, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t, 0);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glBindTexture(GL_TEXTURE_2D, 0);
    };
    makeTarget(fbo, fboTextureID, width, height);
    makeTarget(tempfbo, tempTextureID, width, height);

    cudaError_t err = cudaGraphicsGLRegisterImage(&cudaResource2, fboTextureID, GL_TEXTURE_2D,
                                                  cudaGraphicsRegisterFlagsReadOnly);
    if (err != cudaSuccess) {
        qDebug() << "cudaGraphicsGLRegisterImage (fbo) error:" << cudaGetErrorString(err);
        cudaResource2 = nullptr;
    }
    // GLWidget と同じく fboTextureID をもう一度登録している（画像保存用。読み取り専用）
    err = cudaGraphicsGLRegisterImage(&cudaResource_screenshot, fboTextureID, GL_TEXTURE_2D,
                                      cudaGraphicsRegisterFlagsReadOnly);
    if (err != cudaSuccess) {
        qDebug() << "cudaGraphicsGLRegisterImage (screenshot) error:" << cudaGetErrorString(err);
        cudaResource_screenshot = nullptr;
    }
    backW_ = width;
    backH_ = height;
    backRgba16_ = rgba16_;
}

void VideoEngine::initCudaScreenshot(int width, int height)
{
    waitScreenshotSaved();

    if (d_cudaScreenshot) { cudaFree(d_cudaScreenshot); d_cudaScreenshot = nullptr; }

    // 1 画素 4 バイト（RGBA8）。10bit 経路は PNG / TIFF を 16bit で保存するので 8 バイト（RGBA16）
    cudaError_t err = cudaMallocPitch(&d_cudaScreenshot, &d_cudaScreenshotPitch, width * (rgba16_ ? 8 : 4), height);
    if (err != cudaSuccess) {
        qDebug() << "cudaMallocPitch error:" << cudaGetErrorString(err);
        d_cudaScreenshot = nullptr;
        d_cudaScreenshotPitch = 0;
    }

    if (screenshotStream) {
        cudaStreamSynchronize(screenshotStream);
        cudaStreamDestroy(screenshotStream);
        screenshotStream = nullptr;
    }
    err = cudaStreamCreateWithFlags(&screenshotStream, cudaStreamNonBlocking);
    if (err != cudaSuccess) {
        qDebug() << "cudaStreamCreateWithFlags error:" << cudaGetErrorString(err);
        screenshotStream = nullptr;
    }
    // fbo の登録（cudaResource_screenshot）は組ごとに createBackTargets が作る
}

// ヒストグラムの GL の資源（名前は旧版の名残。CUDA は使わない）
void VideoEngine::initCudaHist()
{
    if (vbo_hist) { glDeleteBuffers(1, &vbo_hist); vbo_hist = 0; }
    glGenBuffers(1, &vbo_hist);
    glBindBuffer(GL_ARRAY_BUFFER, vbo_hist);
    // 頂点は多い方（10bit 経路の 1024 段）に合わせて確保する。コンピュートシェーダが SSBO として書く
    glBufferData(GL_ARRAY_BUFFER, HIST10_BINS * 3 * 3 * sizeof(float), nullptr, GL_DYNAMIC_DRAW);
    glBindBuffer(GL_ARRAY_BUFFER, 0);

    const GLsizeiptr histBytes = GLsizeiptr(HIST10_BINS) * 3 * sizeof(GLuint);
    if (!histSsbo_) {
        glCreateBuffers(1, &histSsbo_);
        glNamedBufferStorage(histSsbo_, histBytes, nullptr, GL_DYNAMIC_STORAGE_BIT);
    }
    for (int i = 0; i < kHistReadSlots; i++) {
        if (histReadFence_[i]) { glDeleteSync(histReadFence_[i]); histReadFence_[i] = nullptr; }
        if (!histReadBuf_[i]) {
            glCreateBuffers(1, &histReadBuf_[i]);
            glNamedBufferStorage(histReadBuf_[i], histBytes, nullptr, GL_MAP_READ_BIT | GL_CLIENT_STORAGE_BIT);
        }
    }
    histReadTaken_ = histReadNext_;   // 経路（段数）が変わったので、読み出し中のものは捨てる
}

void VideoEngine::setHistViewport(const QSize& px, qreal dpr)
{
    // 上限は 4K 全面に出しても足りる程度にしておく
    const QSize s(std::clamp(px.width(), 64, 4096), std::clamp(px.height(), 32, 4096));
    histWanted_ = s;
    histDpr_ = std::max<qreal>(1.0, dpr);
}

// ヒストグラムのプロット先（表示サイズに合わせて作る）
void VideoEngine::initHistTarget(const QSize& size)
{
    // 裏の組のプロット先だけ作り直す（表の組は表示中。裏へ回ってきたとき drawHistogram が作り直す）
    retireGl(histTextureID, histFbo);
    histTextureID = 0;
    histFbo = 0;
    histSize_ = size;

    glGenFramebuffers(1, &histFbo);
    glBindFramebuffer(GL_FRAMEBUFFER, histFbo);
    glGenTextures(1, &histTextureID);
    glBindTexture(GL_TEXTURE_2D, histTextureID);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, size.width(), size.height(), 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, histTextureID, 0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glBindTexture(GL_TEXTURE_2D, 0);
}

// NVDEC のタイルを行ごとのカーネル（decode_rows.cuh）に渡す形にする。行ごとに使えるか（先頭・pitch が 16 の倍数）と、
//   圧縮転送の詰めたタイルがあるかも返す（NVDEC の出力・cudaMallocPitch は常に 16 の倍数）
static P010Tiles decodeRowsTiles(const VideoFrame& Frame, int cols, bool& aligned, bool& packed)
{
    P010Tiles t = {};
    t.count = Frame.tile_count;
    t.cols  = std::max(1, cols);   // 横のタイル数（2×1 / 2×2 / 4×2）
    t.srcW  = Frame.tile_w;
    t.srcH  = Frame.tile_h;
    t.delta = Frame.packed_delta;
    aligned = true;
    packed  = false;
    auto a16 = [](const void* p, size_t pitch) { return (reinterpret_cast<uintptr_t>(p) & 15) == 0 && pitch % 16 == 0; };
    for (int i = 0; i < t.count && i < VideoFrame::MAX_TILES; i++) {
        t.y  [i] = Frame.d_y[i];
        t.uv [i] = Frame.d_uv[i];
        t.yp [i] = Frame.y_pitch[i];
        t.uvp[i] = Frame.uv_pitch[i];
        t.packed[i] = Frame.tile_packed[i];
        packed  = packed  || Frame.tile_packed[i];
        aligned = aligned && a16(t.y[i], t.yp[i]) && a16(t.uv[i], t.uvp[i]);
    }
    return t;
}

// 8bit 経路: NVDEC の NV12 タイル → RGBA8（10bit は p010ToSurface）
//   本線は行ごとのカーネル（圧縮転送の詰めたタイルもこれで差分を戻す）。先頭・pitch が 16 の倍数でないときだけ
//   タイル数ごとの旧版（通常は通らない。詰めたタイルは読めない）
bool VideoEngine::mergeToSurface(const VideoFrame& Frame, cudaSurfaceObject_t surf)
{
    const int outW = width_;
    const int outH = height_;
    const int srcW = Frame.tile_w;
    const int srcH = Frame.tile_h;

    if (Frame.tile_count == 1 || Frame.tile_count == 2 || Frame.tile_count == 4 || Frame.tile_count == 8) {
        bool aligned = false, packed = false;
        const P010Tiles t = decodeRowsTiles(Frame, VideoInfo.width_scale, aligned, packed);
        if (aligned)
            return CUDA_IMG_Proc->decode_rows_nv12_to_rgba8(surf, t, outW, outH, interop_stream);
        if (packed) {
            qWarning() << "[VideoEngine] 詰めたタイルの先頭・pitch が 16 の倍数ではありません";
            return false;
        }
    }

    uint8_t* y [VideoFrame::MAX_TILES];
    uint8_t* uv[VideoFrame::MAX_TILES];
    size_t   yp[VideoFrame::MAX_TILES];
    size_t   up[VideoFrame::MAX_TILES];
    for (int i = 0; i < VideoFrame::MAX_TILES; i++) {
        y [i] = Frame.d_y[i];
        uv[i] = Frame.d_uv[i];
        yp[i] = Frame.y_pitch[i];
        up[i] = Frame.uv_pitch[i];
    }

    switch (Frame.tile_count) {
    case 1:
        return CUDA_IMG_Proc->NV12_to_RGBA_8bit_surf(surf, y[0], yp[0], uv[0], up[0], outW, outH, interop_stream);
    case 2:
        return CUDA_IMG_Proc->nv12x2_to_rgba_merge_surf(
            surf,
            y[0], yp[0], uv[0], up[0],
            y[1], yp[1], uv[1], up[1],
            outW, outH, srcW, srcH, interop_stream);
    case 4:
        return CUDA_IMG_Proc->nv12x4_to_rgba_merge_surf(
            surf,
            y[0], yp[0], uv[0], up[0],
            y[1], yp[1], uv[1], up[1],
            y[2], yp[2], uv[2], up[2],
            y[3], yp[3], uv[3], up[3],
            outW, outH, srcW, srcH, interop_stream);
    case 8:
        return CUDA_IMG_Proc->nv12x8_to_rgba_merge_surf(
            surf,
            y[0], yp[0], uv[0], up[0],
            y[1], yp[1], uv[1], up[1],
            y[2], yp[2], uv[2], up[2],
            y[3], yp[3], uv[3], up[3],
            y[4], yp[4], uv[4], up[4],
            y[5], yp[5], uv[5], up[5],
            y[6], yp[6], uv[6], up[6],
            y[7], yp[7], uv[7], up[7],
            outW, outH, srcW, srcH, interop_stream);
    default:
        qWarning() << "[VideoEngine] unsupported tile count:" << Frame.tile_count;
        return false;
    }
}

// この素材を 10bit 経路（RGBA16）で処理するか
//   NVDEC（SRC_NV12_TILE）: 素材のビット深度（VideoInfo.bitdepth）が 9 以上なら P010 で来る
//   CPU デコード（SRC_YUV_PLANE）: 10bit のプレーン形式なら
bool VideoEngine::wantsRgba16(const VideoFrame& Frame) const
{
    if (Frame.src_mode == SRC_NV12_TILE) return VideoInfo.bitdepth > 8;
    if (Frame.src_mode == SRC_YUV_PLANE)
        return Frame.plane_format == YUVFMT_YUV420P_10 || Frame.plane_format == YUVFMT_YUV422P_10
            || Frame.plane_format == YUVFMT_GBRP_10;
    return false;
}

// 10bit 経路: NVDEC の P010 タイル → RGBA16（タイル数によらず 1 本のカーネル）
bool VideoEngine::p010ToSurface(const VideoFrame& Frame, cudaSurfaceObject_t surf)
{
    const int n = Frame.tile_count;
    if (n != 1 && n != 2 && n != 4 && n != 8) {
        qWarning() << "[VideoEngine] unsupported tile count:" << n;
        return false;
    }
    bool aligned = false, packed = false;
    const P010Tiles t = decodeRowsTiles(Frame, VideoInfo.width_scale, aligned, packed);
    // 本線は行ごとのカーネル（圧縮転送の詰めたタイルもこれで差分を戻す）。先頭・pitch が 16 の倍数でないときだけ旧版
    //   （NVDEC の出力・cudaMallocPitch は常に満たすので、通常は通らない。詰めたタイルは旧版では読めない）
    if (aligned)
        return CUDA_IMG_Proc->decode_rows_p010_to_rgba16(surf, t, width_, height_, interop_stream);
    if (packed) {
        qWarning() << "[VideoEngine] 詰めたタイルの先頭・pitch が 16 の倍数ではありません";
        return false;
    }
    return CUDA_IMG_Proc->p010_tiles_to_rgba16_surf(surf, t, width_, height_, interop_stream);
}

bool VideoEngine::yuvToSurface(const VideoFrame& Frame, cudaSurfaceObject_t surf)
{
    const int W = width_;
    const int H = height_;

    uint8_t* p [3];
    size_t   pp[3];
    for (int i = 0; i < 3; i++) {
        p [i] = Frame.d_plane[i];
        pp[i] = Frame.plane_pitch[i];
    }

    // 10bit 経路（RGBA16）: 10bit のプレーンだけがここに来る（wantsRgba16）
    if (rgba16_) {
        switch (Frame.plane_format) {
        case YUVFMT_YUV420P_10:
            return CUDA_IMG_Proc->yuv420p10_to_rgba16_surf(surf, p[0], pp[0], p[1], pp[1], p[2], pp[2], W, H,
                                                           Frame.plane_is_be, interop_stream);
        case YUVFMT_YUV422P_10:
            return CUDA_IMG_Proc->yuv422p10_to_rgba16_surf(surf, p[0], pp[0], p[1], pp[1], p[2], pp[2], W, H,
                                                           Frame.plane_is_be, interop_stream);
        case YUVFMT_GBRP_10:
            // data[0]=G, data[1]=B, data[2]=R → カーネルは r, g, b の順
            return CUDA_IMG_Proc->gbrp10_to_rgba16_surf(surf, p[2], pp[2], p[0], pp[0], p[1], pp[1], W, H, interop_stream);
        default:
            qWarning() << "[VideoEngine] unsupported plane format (10bit):" << Frame.plane_format;
            return false;
        }
    }

    switch (Frame.plane_format) {
    case YUVFMT_YUV420P_8:
        return CUDA_IMG_Proc->yuv420p_to_RGBA_8bit_surf(surf, p[0], pp[0], p[1], pp[1], p[2], pp[2], W, H, interop_stream);
    case YUVFMT_YUV420P_10:
        return CUDA_IMG_Proc->yuv420p_to_RGBA_10bit_surf(surf, p[0], pp[0], p[1], pp[1], p[2], pp[2], W, H,
                                                         Frame.plane_is_be, interop_stream);
    case YUVFMT_YUV422P_8:
        return CUDA_IMG_Proc->yuv422p_to_RGBA_8bit_surf(surf, p[0], pp[0], p[1], pp[1], p[2], pp[2], W, H, interop_stream);
    case YUVFMT_YUV422P_10:
        return CUDA_IMG_Proc->yuv422p_to_RGBA_10bit_surf(surf, p[0], pp[0], p[1], pp[1], p[2], pp[2], W, H,
                                                         Frame.plane_is_be, interop_stream);
    case YUVFMT_UYVY422_8:
        return CUDA_IMG_Proc->uyvy422_to_RGBA_8bit_surf(surf, p[0], pp[0], W, H, interop_stream);
    case YUVFMT_GBRP_10:
        // data[0]=G, data[1]=B, data[2]=R → カーネルは r, g, b の順
        return CUDA_IMG_Proc->rgb_to_RGBA_10bit_surf(surf,
                                                     p[2], pp[2],
                                                     p[0], pp[0],
                                                     p[1], pp[1],
                                                     W, H, interop_stream);
    default:
        qWarning() << "[VideoEngine] unsupported plane format:" << Frame.plane_format;
        return false;
    }
}

bool VideoEngine::createInputSurface(cudaArray_t array, cudaSurfaceObject_t& out)
{
    out = 0;
    cudaResourceDesc resDesc = {};
    resDesc.resType         = cudaResourceTypeArray;
    resDesc.res.array.array = array;

    cudaError_t err = cudaCreateSurfaceObject(&out, &resDesc);
    if (err != cudaSuccess) {
        qDebug() << "cudaCreateSurfaceObject error:" << cudaGetErrorString(err);
        out = 0;
        return false;
    }
    return true;
}

bool VideoEngine::createArrayTexture(cudaArray_t array, cudaTextureObject_t& out, const char* tag)
{
    out = 0;
    cudaResourceDesc resDesc = {};
    resDesc.resType         = cudaResourceTypeArray;
    resDesc.res.array.array = array;

    cudaTextureDesc texDesc = {};
    texDesc.addressMode[0]   = cudaAddressModeClamp;
    texDesc.addressMode[1]   = cudaAddressModeClamp;
    texDesc.filterMode       = cudaFilterModePoint;
    texDesc.readMode         = cudaReadModeElementType;
    texDesc.normalizedCoords = 0;

    cudaError_t err = cudaCreateTextureObject(&out, &resDesc, &texDesc, nullptr);
    if (err != cudaSuccess) {
        qDebug() << "cudaCreateTextureObject(" << tag << ") error:" << cudaGetErrorString(err);
        out = 0;
        return false;
    }
    return true;
}

// ==============================================================
// エンコード（GLWidget::downloadToGLTexture_and_Encode と同じ）
// ==============================================================
void VideoEngine::downloadToGLTexture_and_Encode(const VideoFrame& Frame)
{
    if (!cudaResource2) {
        qDebug() << "cudaResource2 is nullptr, can't map";
        return;
    }

    cudaArray_t array;
    // ★ ここの CUDA の失敗はエンコード中なら中断する（abortEncode）。黙って return すると
    //   コマ数が進まないまま毎コマ同じ失敗を繰り返し、エンコードが終わらない
    cudaError_t err = cudaGraphicsMapResources(1, &cudaResource2, interop_stream);
    if (err != cudaSuccess) {
        qDebug() << "cudaGraphicsMapResources error:" << cudaGetErrorString(err);
        abortEncode("FBO の受け渡し（map）", err);
        return;
    }
    err = cudaGraphicsSubResourceGetMappedArray(&array, cudaResource2, 0, 0);
    if (err != cudaSuccess) {
        qDebug() << "cudaGraphicsSubResourceGetMappedArray error:" << cudaGetErrorString(err);
        cudaGraphicsUnmapResources(1, &cudaResource2, interop_stream);
        abortEncode("FBO の受け渡し（配列の取得）", err);
        return;
    }

    // GL → CUDA の順序保証をイベントで save_encode の st へ渡す
    cudaEventRecord(encode_gl_event, interop_stream);

    const int ti = fboTexRetire.acquire();
    cudaTextureObject_t tex = 0;
    if (!createArrayTexture(array, tex, "fbo")) {
        cudaGraphicsUnmapResources(1, &cudaResource2, interop_stream);
        abortEncode("FBO の受け渡し（テクスチャの作成）", cudaGetLastError());
        return;
    }
    fboTexRetire.store(ti, tex);

    bool finished = false;
    cudaEvent_t convertDone = nullptr;
    // 途中で失敗（ディスクの空き不足・エンコーダのエラー等）していたら、そこで終える
    if (save_encoder != nullptr && !save_encoder->failed() && encode_FrameCount <= (MaxFrame - MinFrame)) {
        save_encoder->encode(Frame, tex, encode_gl_event, &convertDone);
        encode_FrameCount++;
    } else {
        finished = true;
    }

    // 変換完了を interop_stream に待たせてから unmap する
    if (convertDone) {
        cudaStreamWaitEvent(interop_stream, convertDone, 0);
    }
    fboTexRetire.retire(ti, interop_stream);

    err = cudaGraphicsUnmapResources(1, &cudaResource2, interop_stream);
    if (err != cudaSuccess) {
        qDebug() << "cudaGraphicsUnmapResources error:" << cudaGetErrorString(err);
        abortEncode("FBO の受け渡し（unmap）", err);
        return;
    }

    if (finished) finishEncode();
}

// 終わりの通知はエンコーダを閉じたときの 1 回だけ（閉じた後、状態が戻るまでに来たフレームでは出さない。
//   エラーで終えた直後に完了が出ると、画面のエラー表示が「完了」で上書きされるため）
void VideoEngine::finishEncode()
{
    if (!save_encoder) return;
    // close で吐き切りと trailer まで済ませ、結果を見る（空き不足は trailer でも出る）
    const bool ok = save_encoder->close();
    const QString failMsg = ok ? QString() : save_encoder->failMessage();
    delete save_encoder;
    save_encoder = nullptr;
    encode_FrameCount = 0;
    if (ok) emit encode_finished();
    else    emit encode_error(QStringLiteral("中断: %1（ファイルは不完全）").arg(failMsg));
}

void VideoEngine::abortEncode(const char* what, cudaError_t err)
{
    if (!save_encoder) return;   // エンコードしていない（表示だけ）なら今までどおり
    cudaGetLastError();
    save_encoder->abort(QStringLiteral("%1に失敗（%2）").arg(QString::fromUtf8(what), QString::fromUtf8(cudaGetErrorString(err))));
    finishEncode();
}

void VideoEngine::encode_mode(int flag)
{
    EngineSwapLock swapLock;       // swap の排他
    encode_state = flag;

    if (flag == STATE_ENCODING && save_encoder == nullptr) {
        // save_encode のコンストラクタは VRAM 不足などで例外を投げる
        try {
            // fbo の形式（10bit 経路は RGBA16）。10bit（P010）で出すかは save_encode が設定から決める
            save_encoder = new save_encode(height_, width_, rgba16_);
        }
        catch (const std::exception& e) {
            save_encoder = nullptr;
            encode_state = STATE_NOT_ENCODE;
            const QString msg = QString::fromUtf8(e.what());
            qWarning() << "[VideoEngine] save_encode init failed:" << msg;
            emit encode_error(QStringLiteral("開始できません: %1").arg(msg));
        }
        catch (...) {
            save_encoder = nullptr;
            encode_state = STATE_NOT_ENCODE;
            qWarning() << "[VideoEngine] save_encode init failed (unknown exception)";
            emit encode_error(QStringLiteral("開始できません: 不明なエラー"));
        }
    }
}

// ==============================================================
// 画像保存（GLWidget::FBO_Rendering 内の処理を切り出したもの）
// ==============================================================
void VideoEngine::waitScreenshotSaved()
{
    while (screenshotSaving.load())
        QThread::msleep(1);
}

void VideoEngine::doScreenshot(const VideoFrame& Frame)
{
    bool idle = false;
    if (!screenshotSaving.compare_exchange_strong(idle, true)) {
        qDebug() << "前のキャプチャを保存中のため今回は見送り";
        return;
    }

    // 保存を開始できなかった経路でも必ず screenshot_finished を出す
    auto abortScreenshot = [this](const char* why) {
        qWarning() << "スクリーンショット中止:" << why;
        screenshotSaving.store(false);
        emit screenshot_finished();
    };

    if (!screenshotEncoder) {
        try {
            screenshotEncoder = std::make_unique<gpuimg::Encoder>();
        } catch (const std::exception& e) {
            qWarning() << "gpuimg::Encoder 作成失敗:" << e.what();
        }
    }

    if (!d_cudaScreenshot || !cudaResource_screenshot || !screenshotStream || !screenshotEncoder) {
        abortScreenshot("未初期化");
        return;
    }

    // 保存形式（拡張子）を先に決める。10bit 経路の PNG / TIFF は設定（screenshot_depth）が "16" なら 16bit、
    //   それ以外は 8bit で保存する（JPEG / BMP は形式として 16bit を持てない。16bit は 10bit の値を広げて入れる）
    QString ext;
    gpuimg::EncodeParams params = makeScreenshotParams(ext);
    const bool save16 = rgba16_ && (ext == "png" || ext == "tif") && g_AppSettings.screenshot_depth != "8";

    bool ok = false;
    if (cudaGraphicsMapResources(1, &cudaResource_screenshot, screenshotStream) == cudaSuccess) {
        cudaArray_t cudaArray = nullptr;
        if (cudaGraphicsSubResourceGetMappedArray(&cudaArray, cudaResource_screenshot, 0, 0) == cudaSuccess) {
            if (!rgba16_ || save16) {
                // fbo をそのままコピー（8bit 経路は RGBA8、10bit 経路の PNG / TIFF は RGBA16）
                ok = cudaMemcpy2DFromArrayAsync(d_cudaScreenshot, d_cudaScreenshotPitch, cudaArray, 0, 0,
                                                static_cast<size_t>(width_) * (save16 ? 8 : 4), height_,
                                                cudaMemcpyDeviceToDevice, screenshotStream) == cudaSuccess;
            } else {
                // 10bit 経路で 8bit 保存（JPEG / BMP、8bit を選んだ PNG / TIFF）: fbo（RGBA16）を RGBA8 に四捨五入
                //   設定（screenshot_dither）が on なら縞を抑えるディザをかける
                //   texture object は変換が終わるまで消せないので、ここで待ってから消す（保存時だけ）
                cudaTextureObject_t tex = 0;
                if (createArrayTexture(cudaArray, tex, "screenshot")) {
                    ok = CUDA_IMG_Proc->rgba16_to_rgba8_tex(tex, static_cast<uint8_t*>(d_cudaScreenshot),
                                                            d_cudaScreenshotPitch, width_, height_,
                                                            g_AppSettings.screenshot_dither != "off", screenshotStream);
                    cudaStreamSynchronize(screenshotStream);
                    cudaDestroyTextureObject(tex);
                }
            }
        }
        cudaGraphicsUnmapResources(1, &cudaResource_screenshot, screenshotStream);
    }
    if (!ok) {
        abortScreenshot(cudaGetErrorString(cudaGetLastError()));
        return;
    }

    QString saveDir = g_AppSettings.saveScreenshot_folder;
    if (saveDir.isEmpty() || !QDir(saveDir).exists())
        saveDir = QDir::homePath();
    const QString baseName = QFileInfo(g_AppSettings.decode_path).completeBaseName();

    params.stream(screenshotStream)   // 上のコピー完了を GPU 側で待ってから圧縮
          .flipVertical();            // OpenGL は下の行から並ぶので上下反転して保存
    const QString savePath = QDir(saveDir).filePath(
        QString("screenshot_%1_No.%2.%3").arg(baseName).arg(Frame.FrameNo).arg(ext));

    // pitch は cudaMallocPitch が返した値を使う
    const gpuimg::Image img = save16
        ? gpuimg::Image::rgba16(d_cudaScreenshot, width_, height_, d_cudaScreenshotPitch)
        : gpuimg::Image::rgba8 (d_cudaScreenshot, width_, height_, d_cudaScreenshotPitch);
    gpuimg::Encoder* enc = screenshotEncoder.get();

    QThreadPool::globalInstance()->start(QRunnable::create(
        [this, enc, img, params, savePath]() {
            try {
                gpuimg_stats st = enc->save(savePath.toUtf8().constData(), img, params);
                qDebug() << "screenshot saved:" << savePath << st.seconds << "s";
            } catch (const std::exception& e) {
                qWarning() << "screenshot:" << e.what();
            }
            // emit を先に（store(false) の瞬間にデストラクタが進みうる）
            emit screenshot_finished();
            screenshotSaving.store(false);
        }));
}

// ==============================================================
// ヒストグラム
// ==============================================================
// ---- コンピュートシェーダ ----
//   集計（histCount8_ / histCount10_）: ワークグループ 32×8。x は 1 グループ 32 画素の列、y はグループの高さ分ずつ飛ばして
//     画面の下まで数える（grid-stride）。グループ内は shared に数え、最後に全体（SSBO）へ 1 回だけ足す。
//     値 → 段は CUDA 版と同じ式（8bit: 0..255 そのまま、10bit: 16bit 値を 0..1023 に四捨五入。スポイトと同じ）
//   仕上げ（histFinish_）: 1 グループ 256。3 色の度数の最大（縦軸）を求め、線の頂点を vbo_hist（SSBO として）へ書く
static const char* kHistCountSrc = R"(
layout(local_size_x = 32, local_size_y = 8) in;
layout(binding = 0) uniform sampler2D u_tex;
layout(std430, binding = 0) buffer Hist { uint h[]; };
uniform ivec2 u_size;
const uint NB = uint(BINS);
shared uint s[3 * BINS];
uint toBin(float v) {
#if IS16
    uint v16 = uint(v * 65535.0 + 0.5);
    return min((v16 * 1023u + 32767u) / 65535u, NB - 1u);
#else
    return min(uint(v * 255.0 + 0.5), NB - 1u);
#endif
}
void main() {
    uint tid = gl_LocalInvocationIndex;
    for (uint i = tid; i < 3u * NB; i += 256u) s[i] = 0u;
    barrier();
    int x = int(gl_GlobalInvocationID.x);
    if (x < u_size.x) {
        int ystep = int(gl_NumWorkGroups.y) * 8;
        for (int y = int(gl_GlobalInvocationID.y); y < u_size.y; y += ystep) {
            vec4 p = texelFetch(u_tex, ivec2(x, y), 0);
            atomicAdd(s[toBin(p.r)], 1u);
            atomicAdd(s[NB + toBin(p.g)], 1u);
            atomicAdd(s[2u * NB + toBin(p.b)], 1u);
        }
    }
    barrier();
    for (uint i = tid; i < 3u * NB; i += 256u) { uint v = s[i]; if (v != 0u) atomicAdd(h[i], v); }
}
)";
static const char* kHistFinishSrc = R"(#version 450
layout(local_size_x = 256) in;
layout(std430, binding = 0) readonly buffer Hist { uint h[]; };
layout(std430, binding = 1) writeonly buffer Vbo { float v[]; };
uniform int u_bins;
shared uint sp[256];
void main() {
    uint t = gl_LocalInvocationIndex;
    uint nb = uint(u_bins);
    uint pk = 0u;
    for (uint i = t; i < 3u * nb; i += 256u) pk = max(pk, h[i]);
    sp[t] = pk;
    barrier();
    for (uint st = 128u; st > 0u; st >>= 1) {
        if (t < st) sp[t] = max(sp[t], sp[t + st]);
        barrier();
    }
    float inv = 1.0 / float(max(1u, sp[0]));
    // 並びは R → G → B の順に nb 点ずつ。1 点は (x = 0..1, y = 度数 / 縦軸の最大, 0)
    for (uint i = t; i < 3u * nb; i += 256u) {
        uint b = i % nb;
        v[i * 3u + 0u] = float(b) / float(nb - 1u);
        v[i * 3u + 1u] = float(h[i]) * inv;
        v[i * 3u + 2u] = 0.0;
    }
}
)";

bool VideoEngine::buildHistPrograms()
{
    auto build = [](QOpenGLShaderProgram& p, const QByteArray& src, const char* name) {
        if (!p.addShaderFromSourceCode(QOpenGLShader::Compute, src) || !p.link()) {
            qWarning() << "[VideoEngine] ヒストグラムのシェーダ" << name << "を作れません:" << p.log();
            return false;
        }
        return true;
    };
    const QByteArray count = QByteArray(kHistCountSrc);
    bool ok = build(histCount8_,  QByteArray("#version 450\n#define BINS 256\n#define IS16 0\n") + count, "count8")
           && build(histCount10_, QByteArray("#version 450\n#define BINS ") + QByteArray::number(HIST10_BINS) + "\n#define IS16 1\n" + count, "count10")
           && build(histFinish_,  QByteArray(kHistFinishSrc), "finish");
    if (!ok) return false;
    histSizeLoc8_  = glGetUniformLocation(histCount8_.programId(),  "u_size");
    histSizeLoc10_ = glGetUniformLocation(histCount10_.programId(), "u_size");
    histBinsLoc_   = glGetUniformLocation(histFinish_.programId(),  "u_bins");
    return true;
}

// 終わった読み出しのうち一番新しいものから統計を求める（待たない）
//   最小・最大 = 度数が 0 でない最初・最後の段（無ければ -1）、平均 = 段の加重平均（0.1 に丸める）、縦軸 = 3 色の度数の最大
//   （CUDA 版の histogram_status* と同じ定義）
void VideoEngine::collectHistStats()
{
    for (int i = 0; i < kHistReadSlots; i++) {
        if (!histReadFence_[i]) continue;
        const GLenum st = glClientWaitSync(histReadFence_[i], 0, 0);
        if (st != GL_ALREADY_SIGNALED && st != GL_CONDITION_SATISFIED) continue;
        glDeleteSync(histReadFence_[i]);
        histReadFence_[i] = nullptr;
        if (histReadSeq_[i] < histReadTaken_) continue;   // 新しいものを既に拾った・捨てた
        const int nb = histReadBins_[i];
        std::vector<GLuint> hv(size_t(nb) * 3);
        glGetNamedBufferSubData(histReadBuf_[i], 0, GLsizeiptr(hv.size() * sizeof(GLuint)), hv.data());
        HistStats out{};
        int mins[3], maxs[3];
        double avgs[3];
        unsigned int peak = 0;
        for (int ch = 0; ch < 3; ch++) {
            const GLuint* hc = hv.data() + size_t(ch) * nb;
            int mn = -1, mx = -1;
            unsigned long long sum = 0, cnt = 0;
            for (int b = 0; b < nb; b++) {
                const unsigned int v = hc[b];
                if (v) { if (mn < 0) mn = b; mx = b; }
                peak = std::max(peak, v);
                sum += (unsigned long long)b * v;
                cnt += v;
            }
            mins[ch] = mn; maxs[ch] = mx;
            avgs[ch] = cnt ? std::round(double(sum) / double(cnt) * 10.0) / 10.0 : 0.0;
        }
        out.min_r = mins[0]; out.max_r = maxs[0]; out.avg_r = avgs[0];
        out.min_g = mins[1]; out.max_g = maxs[1]; out.avg_g = avgs[1];
        out.min_b = mins[2]; out.max_b = maxs[2]; out.avg_b = avgs[2];
        out.max_y_axis = int(peak);
        h_hist_stats = out;
        histReadTaken_ = histReadSeq_[i] + 1;
    }
}

// ヒストグラムの集計（engine のコンテキスト。fbo に描き終えた直後）
//   フレームの GL の処理と同じ待ち行列に積む。CPU も GPU も CUDA を待たない
//   以前は CUDA で集計していた（fbo を map → CUDA で集計 → unmap → GL で線を描く）。表示用 GPU ではデコーダの CUDA の
//   作業が常に積まれていて、GL → CUDA → GL の受け渡しがフレームの途中に入り、map の GL 待ちが中央値 19.6ms
//   （集計そのものは 1.3ms）。16K 10bit の vsync オンで表示が 60 → 37fps に落ち、ガクついていた
//   統計（目盛りの数字・最小・最大・平均）は読み出しが終わったコマのもの（ふつう 1 コマ前）。線の形は今のコマ
void VideoEngine::histgram_Analysys()
{
    if (!histProgOk_ || !histSsbo_ || !vbo_hist || !fboTextureID || width_ <= 0 || height_ <= 0) return;

    collectHistStats();

    if (presentLog_) {   // 計測（CSV の hist_gpu_ms）
        if (curHistQs_) glDeleteQueries(1, &curHistQs_);
        if (curHistQe_) glDeleteQueries(1, &curHistQe_);
        glGenQueries(1, &curHistQs_);
        glGenQueries(1, &curHistQe_);
        glQueryCounter(curHistQs_, GL_TIMESTAMP);
    }

    // 8bit 経路は 256 段、10bit 経路は 1024 段（10bit の値ごと）
    num_bins = rgba16_ ? HIST10_BINS : 256;
    const GLsizeiptr bytes = GLsizeiptr(num_bins) * 3 * sizeof(GLuint);
    const GLuint zero = 0;
    glClearNamedBufferSubData(histSsbo_, GL_R32UI, 0, bytes, GL_RED_INTEGER, GL_UNSIGNED_INT, &zero);

    // 集計: x は幅を覆い、グループ数は全体で約 1024 まで（全体への足し込みがグループ数 × 段数で済む）
    QOpenGLShaderProgram& cp = rgba16_ ? histCount10_ : histCount8_;
    const GLint sizeLoc = rgba16_ ? histSizeLoc10_ : histSizeLoc8_;
    const GLuint gx = GLuint((width_ + 31) / 32);
    const GLuint gyMax = GLuint((height_ + 7) / 8);
    const GLuint gy = std::max<GLuint>(1, std::min<GLuint>(gyMax, 1024 / std::max<GLuint>(1, gx)));
    glUseProgram(cp.programId());
    glUniform2i(sizeLoc, width_, height_);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, fboTextureID);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, histSsbo_);
    glDispatchCompute(gx, gy, 1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);

    // 仕上げ: 縦軸の最大と線の頂点
    glUseProgram(histFinish_.programId());
    glUniform1i(histBinsLoc_, num_bins);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, vbo_hist);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_VERTEX_ATTRIB_ARRAY_BARRIER_BIT);

    // 統計の読み出し: 空いている受け皿へコピーしてフェンス（全部使用中 = GPU が大きく遅れている時はこのコマは飛ばす）
    for (int i = 0; i < kHistReadSlots; i++) {
        if (histReadFence_[i]) continue;
        glCopyNamedBufferSubData(histSsbo_, histReadBuf_[i], 0, 0, bytes);
        histReadFence_[i] = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
        histReadBins_[i]  = num_bins;
        histReadSeq_[i]   = histReadNext_++;
        break;
    }

    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, 0);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, 0);
    glBindTexture(GL_TEXTURE_2D, 0);
    glUseProgram(0);
    if (curHistQe_) glQueryCounter(curHistQe_, GL_TIMESTAMP);
}

// プロット本体を histFbo へ（GLWidget::paintGL のヒストグラム部分）
//   背景・目盛りの数字は QML 側。ここはグリッド線と RGB の線だけ
//   透明背景に描くので、アルファは premultiplied で積む（シーングラフの合成方式）
void VideoEngine::drawHistogram()
{
    hist_labels_ = make_nice_y_labels(h_hist_stats.max_y_axis);
    const bool ok = (h_hist_stats.max_y_axis > 0) && (hist_labels_.size() >= 3);

    if (!ok) {
        if (hist_valid_) { hist_valid_ = false; emit histogramChanged(); }
        return;
    }

    // 表示側のサイズが変わっていたら作り直す（ここは engine のコンテキストがカレント）
    if (histWanted_ != histSize_ || !histFbo) initHistTarget(histWanted_);
    glBindFramebuffer(GL_FRAMEBUFFER, histFbo);
    glViewport(0, 0, histSize_.width(), histSize_.height());
    glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(0);
    glBindVertexArray(0);

    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    glOrtho(0.0, 1.0, 0.0, 1.0, -1.0, 1.0);
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();

    glEnable(GL_BLEND);
    // 線の太さを小数で効かせるためアンチエイリアス線にする
    //   （非 AA の線は整数ピクセルに丸められ、小さい表示で太く見える）
    glEnable(GL_LINE_SMOOTH);
    glHint(GL_LINE_SMOOTH_HINT, GL_NICEST);

    // 線の太さは表示サイズに比例（論理幅 300px で 0.8、600px 以上で 1.6）
    const float plotW = float(histSize_.width() / histDpr_);
    const float lineScale = std::clamp(plotW / 375.0f, 0.8f, 1.6f);
    glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);

    const float maxY = (float)h_hist_stats.max_y_axis;
    const float l0 = (float)hist_labels_[0] / maxY;
    const float l1 = (float)hist_labels_[1] / maxY;
    const float l2 = (float)hist_labels_[2] / maxY;

    // --- グリッド ---
    glLineWidth(float(0.6 * lineScale * histDpr_));
    glColor4f(1.0f, 1.0f, 1.0f, 0.14f);
    glBegin(GL_LINES);
    const float xs[] = { 0.25f, 0.5f, 0.75f };
    for (float x : xs) { glVertex2f(x, 0.0f); glVertex2f(x, 1.0f); }
    const float ys[] = { l0, l1, l2 };
    for (float y : ys) { if (y <= 1.0f) { glVertex2f(0.0f, y); glVertex2f(1.0f, y); } }
    glEnd();

    // --- RGB ---
    glBindBuffer(GL_ARRAY_BUFFER, vbo_hist);
    glEnableClientState(GL_VERTEX_ARRAY);
    glVertexPointer(3, GL_FLOAT, 0, 0);

    glLineWidth(float(lineScale * histDpr_));
    glColor4f(1.00f, 0.48f, 0.48f, 0.95f);
    glDrawArrays(GL_LINE_STRIP, 0, num_bins);
    glColor4f(0.43f, 0.91f, 0.63f, 0.95f);
    glDrawArrays(GL_LINE_STRIP, num_bins, num_bins);
    glColor4f(0.48f, 0.72f, 1.00f, 0.95f);
    glDrawArrays(GL_LINE_STRIP, num_bins * 2, num_bins);

    glDisableClientState(GL_VERTEX_ARRAY);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    glDisable(GL_LINE_SMOOTH);
    glDisable(GL_BLEND);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    hist_valid_ = true;
    backHistValid_ = true;
    emit histogramChanged();
}

QVariantMap VideoEngine::histStats() const
{
    QVariantMap m;
    m["valid"] = hist_valid_;
    m["minR"] = h_hist_stats.min_r; m["maxR"] = h_hist_stats.max_r; m["avgR"] = h_hist_stats.avg_r;
    m["minG"] = h_hist_stats.min_g; m["maxG"] = h_hist_stats.max_g; m["avgG"] = h_hist_stats.avg_g;
    m["minB"] = h_hist_stats.min_b; m["maxB"] = h_hist_stats.max_b; m["avgB"] = h_hist_stats.avg_b;
    m["maxY"] = h_hist_stats.max_y_axis;
    m["bins"] = num_bins;   // 横軸の段数（8bit 経路 256、10bit 経路 1024）
    QVariantList labels;
    for (int i = 0; i < (int)hist_labels_.size() && i < 3; i++)
        if (hist_labels_[i] <= h_hist_stats.max_y_axis) labels << hist_labels_[i];
    m["labels"] = labels;
    return m;
}

// 切りのよい Y 軸ラベル（GLWidget と同じ）
std::vector<int> VideoEngine::make_nice_y_labels(int max_value)
{
    const int num_divs = 3;
    std::vector<int> labels;
    if (max_value <= 0) return labels;

    double raw_step = static_cast<double>(max_value) / num_divs;
    double magnitude = pow(10.0, floor(log10(raw_step)));
    double normalized = raw_step / magnitude;

    double nice_factor = 1.0;
    if (normalized < 1.5)      nice_factor = 1.0;
    else if (normalized < 3.0) nice_factor = 2.0;
    else if (normalized < 7.0) nice_factor = 5.0;
    else                       nice_factor = 10.0;

    double nice_step = nice_factor * magnitude;
    for (double v = nice_step; v < max_value; v += nice_step)
        labels.push_back(static_cast<int>(v));
    if (labels.empty() || labels.back() < max_value)
        labels.push_back(static_cast<int>(ceil(max_value / nice_step) * nice_step));
    while (labels.size() < 3)
        labels.push_back(labels.empty() ? max_value : labels.back());
    return labels;
}

// ==============================================================
// GPU 情報（GLWidget と同じ）
// ==============================================================
void VideoEngine::queryCudaGPUs()
{
    std::vector<GPUInfo> savedGPUInfo = g_GPUInfo;
    std::vector<GPUInfo> currentGPUInfo;

    int count = 0;
    cudaGetDeviceCount(&count);
    for (int i = 0; i < count; i++) {
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, i);

        GPUInfo info;
        info.deviceID = i;
        info.deviceName = QString::fromUtf8(prop.name);
        info.CC_major = prop.major;
        info.CC_minor = prop.minor;
        info.Max_Memory_Usage = (int)(prop.totalGlobalMem / (1024 * 1024));
        cudaDeviceGetAttribute(&info.pciDomain, cudaDevAttrPciDomainId, i);
        cudaDeviceGetAttribute(&info.pciBus, cudaDevAttrPciBusId, i);
        cudaDeviceGetAttribute(&info.pciDevice, cudaDevAttrPciDeviceId, i);
        info.tile_weight = 10;
        info.openglEnable = false;
        currentGPUInfo.push_back(info);
    }

    auto same = [](const GPUInfo& a, const GPUInfo& b) {
        return a.pciDomain == b.pciDomain && a.pciBus == b.pciBus && a.pciDevice == b.pciDevice &&
               a.deviceName == b.deviceName && a.CC_major == b.CC_major && a.CC_minor == b.CC_minor &&
               a.Max_Memory_Usage == b.Max_Memory_Usage;
    };

    bool allMatch = (savedGPUInfo.size() == currentGPUInfo.size());
    if (allMatch) {
        for (const auto& cur : currentGPUInfo) {
            bool found = false;
            for (const auto& saved : savedGPUInfo) {
                if (same(saved, cur)) { found = true; break; }
            }
            if (!found) { allMatch = false; break; }
        }
    }

    g_GPUInfo.clear();
    for (auto& cur : currentGPUInfo) {
        if (allMatch) {
            for (const auto& saved : savedGPUInfo) {
                if (same(saved, cur)) {
                    cur.tile_weight = saved.tile_weight;
                    cur.decode_weight = saved.decode_weight;   // マルチ GPU デコードの重み
                    cur.openglEnable = saved.openglEnable;
                    break;
                }
            }
        } else {
            cur.tile_weight = 10;
            cur.decode_weight = -1;   // 構成が変わったらデコードは表示用 GPU だけに戻す
            cur.openglEnable = false;
        }
        g_GPUInfo.push_back(cur);
    }
    qDebug() << (allMatch ? "[GPU MATCH] All GPUs matched -> restored tile_weight"
                          : "[GPU MISMATCH] Partial match -> reset ALL tile_weight=10");
}

void VideoEngine::getCudaDeviceIDFromOpenGL()
{
    unsigned int count = 0;
    int devices[8] = {};
    cudaError_t err = cudaGLGetDevices(&count, devices, 8, cudaGLDeviceListCurrentFrame);
    if (err != cudaSuccess) {
        qDebug() << "cudaGLGetDevices failed:" << cudaGetErrorString(err);
        return;
    }
    if (count == 0 || devices[0] < 0) {
        qDebug() << "No CUDA device associated with OpenGL context.";
        return;
    }

    const int oglDev = devices[0];
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, oglDev);
    GPUInfo ogl;
    ogl.deviceName = QString::fromUtf8(prop.name);
    ogl.CC_major = prop.major;
    ogl.CC_minor = prop.minor;
    ogl.Max_Memory_Usage = (int)(prop.totalGlobalMem / (1024 * 1024));
    cudaDeviceGetAttribute(&ogl.pciDomain, cudaDevAttrPciDomainId, oglDev);
    cudaDeviceGetAttribute(&ogl.pciBus, cudaDevAttrPciBusId, oglDev);
    cudaDeviceGetAttribute(&ogl.pciDevice, cudaDevAttrPciDeviceId, oglDev);

    auto same = [](const GPUInfo& a, const GPUInfo& b) {
        return a.pciDomain == b.pciDomain && a.pciBus == b.pciBus && a.pciDevice == b.pciDevice &&
               a.deviceName == b.deviceName && a.CC_major == b.CC_major && a.CC_minor == b.CC_minor &&
               a.Max_Memory_Usage == b.Max_Memory_Usage;
    };

    // 前回 ini で openglEnable=true だった GPU と比べ、変わっていれば重みを初期化
    bool hasSaved = false, oglChanged = false;
    for (const auto& gpu : g_GPUInfo) {
        if (gpu.openglEnable) { hasSaved = true; oglChanged = !same(gpu, ogl); break; }
    }

    for (auto& gpu : g_GPUInfo) gpu.openglEnable = false;

    bool found = false;
    for (auto& gpu : g_GPUInfo) {
        if (same(gpu, ogl)) {
            found = true;
            gpu.openglEnable = true;
            g_openglDeviceID = gpu.deviceID;
            if (hasSaved && oglChanged) {
                qDebug() << "[INFO] OpenGL GPU changed -> Reset ALL tile_weight = 10";
                for (auto& g : g_GPUInfo) g.tile_weight = 10;
            }
            cudaSetDevice(g_openglDeviceID);
            qDebug() << "Matched OpenGL GPU: deviceID =" << gpu.deviceID << gpu.deviceName;
            break;
        }
    }
    if (!found) {
        qDebug() << "[ERROR] OpenGL GPU match not found in g_GPUInfo:" << ogl.deviceName;
    }
}
