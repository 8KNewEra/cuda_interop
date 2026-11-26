// ==============================================================
// VideoEngine の組（Slot）の輪: 表・処理済み・裏・空き（videoengine.h の先頭の説明）
//   責任: 処理したコマを置く組を持ち回すこと。どの組に書くか（acquireBack）、書き終えたコマを処理済みへ（commitBack）、
//   どのコマを表に入れるか（syncFront）、組の数をいくつにするか（rebuildRing / decideRingSize）
//
//   スレッド: syncFront は描画スレッドの sync（GUI スレッドは止まっている）。ほかは GUI スレッドで engine のコンテキストが
//   カレントのとき。front_ / ready_ / spare_ を両方のスレッドが同時に触ることはない
// ==============================================================
#include "src/qmlui/videoengine.h"

#include <QDebug>
#include <QLoggingCategory>
#include <QOpenGLContext>
#include <QOpenGLExtraFunctions>
#include <QTimer>
#include <algorithm>

Q_DECLARE_LOGGING_CATEGORY(lcPacing)

namespace {
constexpr int kMinSlots = 2;   // 表と裏（以前と同じ）
constexpr int kMaxSlots = 4;   // 表 ＋ 処理済み 2 ＋ 裏。3 周期分の順番待ちを吸える（360Hz でも 8.3ms）
// 組を増やすときに残しておく表示用 GPU のメモリ（全体に対する割合）。ドライバ・画面合成と、後から確保するもの
//   （エンコード・画像保存・ウィンドウの大きさの変更）の分。組は 16K で 1 組 0.5〜1.1GB と大きいので、空きを使い切らない
constexpr double kVramReserveRatio = 0.10;
}

// ---- 裏（メンバ）と組の受け渡し ----
VideoEngine::Slot VideoEngine::takeBack()
{
    Slot s;
    s.fbo = fbo;                 s.fboTex = fboTextureID;
    s.tempfbo = tempfbo;         s.tempTex = tempTextureID;
    s.res = cudaResource2;       s.resShot = cudaResource_screenshot;
    s.w = backW_; s.h = backH_;  s.rgba16 = backRgba16_;
    s.dispTex = displayTex_ ? displayTex_ : fboTextureID;
    s.size = QSize(backW_, backH_);
    s.histFbo = histFbo;         s.histTex = histTextureID;
    s.histSize = histSize_;
    s.histValid = backHistValid_;
    fbo = fboTextureID = tempfbo = tempTextureID = 0;
    cudaResource2 = cudaResource_screenshot = nullptr;
    backW_ = backH_ = 0;
    histFbo = histTextureID = 0;
    displayTex_ = 0;
    backHistValid_ = false;
    return s;
}

void VideoEngine::putBack(const Slot& s)
{
    fbo = s.fbo;                 fboTextureID = s.fboTex;
    tempfbo = s.tempfbo;         tempTextureID = s.tempTex;
    cudaResource2 = s.res;       cudaResource_screenshot = s.resShot;
    backW_ = s.w; backH_ = s.h;  backRgba16_ = s.rgba16;
    histFbo = s.histFbo;         histTextureID = s.histTex;
    histSize_ = s.histSize;
    displayTex_ = 0;             // 表示するテクスチャは書いたときに決める（FBO_Rendering）
    backHistValid_ = false;
}

qint64 VideoEngine::slotBytes(int width, int height, bool rgba16) const
{
    return 2LL * width * height * (rgba16 ? 8 : 4);   // fbo と tempfbo（ヒストグラムのプロット先は小さいので数えない）
}

// fbo / tempfbo と、fbo の CUDA の登録 2 つ（NVENC・ヒストグラム・スポイト用と画像保存用）を作る
bool VideoEngine::createSlot(Slot& s, int width, int height)
{
    s = Slot{};
    while (glGetError() != GL_NO_ERROR) {}   // 前の誤りを捨てる（作れたかをこの後の glGetError で見る）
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
    makeTarget(s.fbo, s.fboTex, width, height);
    makeTarget(s.tempfbo, s.tempTex, width, height);
    s.w = width; s.h = height; s.rgba16 = rgba16_;
    s.size = QSize(width, height);
    s.dispTex = s.fboTex;
    if (glGetError() == GL_OUT_OF_MEMORY) {
        qWarning() << "[VideoEngine] 組を作れない（表示用 GPU のメモリが足りない）";
        destroySlot(s);
        return false;
    }
    cudaError_t err = cudaGraphicsGLRegisterImage(&s.res, s.fboTex, GL_TEXTURE_2D, cudaGraphicsRegisterFlagsReadOnly);
    if (err != cudaSuccess) {
        qDebug() << "cudaGraphicsGLRegisterImage (fbo) error:" << cudaGetErrorString(err);
        s.res = nullptr;
    }
    // GLWidget と同じく fboTex をもう一度登録している（画像保存用。読み取り専用）
    err = cudaGraphicsGLRegisterImage(&s.resShot, s.fboTex, GL_TEXTURE_2D, cudaGraphicsRegisterFlagsReadOnly);
    if (err != cudaSuccess) {
        qDebug() << "cudaGraphicsGLRegisterImage (screenshot) error:" << cudaGetErrorString(err);
        s.resShot = nullptr;
    }
    return true;
}

void VideoEngine::destroySlot(Slot& s)
{
    // 登録から作った texture object を先に片付ける（組で共用のリング）
    fboTexRetire.drain();
    if (s.res)     { cudaGraphicsUnregisterResource(s.res);     s.res = nullptr; }
    if (s.resShot) { cudaGraphicsUnregisterResource(s.resShot); s.resShot = nullptr; }
    const qint64 half = slotBytes(s.w, s.h, s.rgba16) / 2;
    retireGl(s.fboTex, s.fbo, half);
    retireGl(s.tempTex, s.tempfbo, half);
    retireGl(s.histTex, s.histFbo);
    s = Slot{};
}

void VideoEngine::deleteDeadFences()
{
    for (GLsync f : deadFences_) if (f) glDeleteSync(f);
    deadFences_.clear();
}

// ---- 書く組を用意する（FBO_Rendering の始め）----
//   裏があればそれ。無ければ空き（描画スレッドが読み終えるのを GPU 側で待つ）→ まだ組の数に足りなければ作る →
//   どれも無ければ、処理済みのうち一番古いコマを出さずに上書きする（以前の「裏を上書き」と同じ）
bool VideoEngine::acquireBack()
{
    deleteDeadFences();
    if (!fbo) {
        if (!spare_.empty()) {
            const SpareSlot sp = spare_.back();
            spare_.pop_back();
            putBack(sp.slot);
            QMutexLocker lock(&fenceMutex_);
            if (backFreeFence_) glDeleteSync(backFreeFence_);
            backFreeFence_ = sp.freeFence;
        } else if (slotsMade_ < ringSize_) {
            Slot s;
            if (createSlot(s, width_, height_)) {
                ++slotsMade_;
                putBack(s);
            } else {
                ringSize_ = std::max(1, slotsMade_);   // これ以上は作れない
            }
        }
        if (!fbo && !ready_.empty()) {
            const ReadyFrame r = ready_.front();
            ready_.pop_front();
            deadFences_.push_back(r.fence);
            putBack(r.slot);
            ++overwrittenSince_;   // 表示の計測: 出ないまま消えたコマ
        }
        if (!fbo) return false;
    }
    // 大きさ・形式が今と違う組（解像度が変わる前の表が回ってきた）は作り直す
    if (backW_ != width_ || backH_ != height_ || backRgba16_ != rgba16_) {
        Slot old = takeBack();
        destroySlot(old);
        Slot s;
        if (!createSlot(s, width_, height_)) { --slotsMade_; ringSize_ = std::max(1, slotsMade_); return false; }
        putBack(s);
    }
    return true;
}

// ---- 書き終えた裏を処理済みへ（FBO_Rendering の終わり。表示モードのとき）----
void VideoEngine::commitBack(qint64 releaseAtNs, quint64 releaseAtGen)
{
    ReadyFrame r;
    r.slot = takeBack();
    r.slot.shown = rendered_;
    r.fence = makeFrameFence();
    r.releaseAtNs = releaseAtNs;
    r.releaseAtGen = releaseAtGen;
    ready_.push_back(r);
}

// 処理済みのコマを出さずに空きへ（ファイルを閉じた・シーク）。描画スレッドは読んでいないので空きのフェンスは要らない
void VideoEngine::dropAllReady()
{
    while (!ready_.empty()) {
        ReadyFrame r = ready_.front();
        ready_.pop_front();
        deadFences_.push_back(r.fence);
        r.slot.valid = false;
        r.slot.histValid = false;
        spare_.push_back({r.slot, nullptr});
    }
}

// ---- 組の数 ----
// 表示用 GPU の空きメモリ（cudaMemGetInfo。GL のテクスチャも数える）に、retireGl でまだ消していない分を足し、全体の 1 割を
//   残して何組増やせるか。今ある組は数に入れたまま（作り直す組は同じ大きさを使い回す）
int VideoEngine::decideRingSize(qint64 bytesPerSlot) const
{
    size_t freeB = 0, totalB = 0;
    if (cudaMemGetInfo(&freeB, &totalB) != cudaSuccess || totalB == 0 || bytesPerSlot <= 0) {
        cudaGetLastError();
        return kMinSlots;
    }
    const qint64 avail = qint64(freeB) + retiredBytes_ - qint64(double(totalB) * kVramReserveRatio);
    const int extra = avail > 0 ? int(avail / bytesPerSlot) : 0;
    const int n = std::clamp(slotsMade_ + extra, kMinSlots, kMaxSlots);
    qDebug().noquote() << QString("[VideoEngine] 処理済みのコマの組: %1 組（最大 %2。1 組 %3 GB、表示用 GPU の空き %4 GB / %5 GB、"
                                  "1 割は残す%6）")
                          .arg(n).arg(kMaxSlots).arg(bytesPerSlot / 1e9, 0, 'f', 2)
                          .arg((qint64(freeB) + retiredBytes_) / 1e9, 0, 'f', 1).arg(totalB / 1e9, 0, 'f', 1)
                          .arg(n < kMaxSlots ? "。メモリが足りないので減らした" : "");
    return n;
}

// 解像度・形式が決まった（ファイルを開いた・変わった）: 組の数を決めて、足りない分を作る。
//   大きさ・形式が変わったときは、表以外の組を作り直す（表は表示中なので、空きに戻ってきたとき acquireBack が作り直す）
void VideoEngine::rebuildRing(int width, int height)
{
    const bool resized = backW_ != width || backH_ != height || backRgba16_ != rgba16_ || !ringDecided_;
    if (resized) {
        dropAllReady();
        for (SpareSlot& sp : spare_) {
            if (sp.slot.w == width && sp.slot.h == height && sp.slot.rgba16 == rgba16_) continue;   // そのまま使う
            if (sp.freeFence) { deadFences_.push_back(sp.freeFence); sp.freeFence = nullptr; }
            destroySlot(sp.slot);
            --slotsMade_;
        }
        spare_.erase(std::remove_if(spare_.begin(), spare_.end(), [](const SpareSlot& sp) { return sp.slot.fbo == 0; }),
                     spare_.end());
        if (fbo && (backW_ != width || backH_ != height || backRgba16_ != rgba16_)) {
            Slot old = takeBack();
            destroySlot(old);
            --slotsMade_;
            QMutexLocker lock(&fenceMutex_);
            if (backFreeFence_) { glDeleteSync(backFreeFence_); backFreeFence_ = nullptr; }
        }
        deleteDeadFences();
    }
    ringSize_ = decideRingSize(slotBytes(width, height, rgba16_));
    ringDecided_ = true;
    // 余った空きの組は消す（前のファイルより組を減らした）
    while (slotsMade_ > ringSize_ && !spare_.empty()) {
        destroySlot(spare_.back().slot);
        if (spare_.back().freeFence) deadFences_.push_back(spare_.back().freeFence);
        spare_.pop_back();
        --slotsMade_;
    }
    // 足りない分は今作る（再生の途中で 1GB 単位の確保をしてがくつかない）。1 つは裏に、残りは空きに
    while (slotsMade_ < ringSize_) {
        Slot s;
        if (!createSlot(s, width, height)) { ringSize_ = std::max(1, slotsMade_); break; }
        ++slotsMade_;
        if (!fbo) putBack(s);
        else spare_.push_back({s, nullptr});
    }
}

// ==============================================================
// 表へ入れる（描画スレッドの sync。GUI スレッドは止まっている）
//   処理済みのコマ（出す順）のうち、出してよい（sync の回数・時刻が来た）もので、GPU の処理が終わった一番新しいものを表に入れる。
//   それより古い出してよいコマは出さずに空きへ（出す時刻を過ぎている）。古い表は空きへ。描画スレッドがまだ読んでいるかもしれない
//   ので、最後の描画のフェンス（displayDoneFence_）を空きのフェンスにして、engine は書く前にそれを待つ
// ==============================================================
bool VideoEngine::syncFront()
{
    if (frontReset_.exchange(false)) {       // reset（ファイルを閉じた）: 表を消す
        front_.valid = false;
        front_.histValid = false;
        front_.shown = ShownFrame{};
    }
    if (ready_.empty()) return false;
    // 両方の item が描き直される sync だけ（armSwap）。sync の回数が数えられない構成（noteBeforeSync が来ない）では見ない
    const quint64 gen = syncGen_.load();
    if (gen != 0 && swapArmedGen_.load() != gen) {
        qCDebug(lcPacing) << "syncFront hold: not armed gen" << gen << "armed" << swapArmedGen_.load();
        return false;
    }
    const qint64 now = mono_now_ns();
    int eligible = -1;   // 出してよい一番新しいコマ
    for (int i = 0; i < int(ready_.size()); ++i) {
        const ReadyFrame& r = ready_[size_t(i)];
        if (r.releaseAtGen > 0 && gen < r.releaseAtGen) break;   // まだ入れる sync ではない（表示のペース）
        if (r.releaseAtNs > 0 && now < r.releaseAtNs) break;     // まだ出す時刻ではない
        eligible = i;
    }
    if (eligible < 0) {
        qCDebug(lcPacing) << "syncFront hold: release gen" << ready_.front().releaseAtGen << "now gen" << gen;
        return false;
    }
    int pick = eligible;
    // vsync オン: GPU の処理（そのコマのフェンス）が終わっていないコマは入れない（今の表をもう一度出す）。
    //   終わっていないコマを入れると、描画スレッドの描画が GPU 上でそれを待ち、狙った vblank に遅れる。
    //   10bit のウィンドウ（NVIDIA の Deep color の経路）は vblank に遅れた画面で 8bit と 10bit の絵がずれ、前後のフレームが
    //   場所ごとに混ざって見えた。vsync オフは狙う vblank がないので待たない（最大速度を落とさない）
    if (g_vsync_paced) {
        QOpenGLContext* cur = QOpenGLContext::currentContext();
        auto done = [&](const ReadyFrame& r) {
            if (!cur || cur == ctx_ || !r.fence) return true;
            const GLenum st = cur->extraFunctions()->glClientWaitSync(r.fence, 0, 0);
            return st == GL_ALREADY_SIGNALED || st == GL_CONDITION_SATISFIED;
        };
        while (pick >= 0 && !done(ready_[size_t(pick)])) --pick;
        // 出してよいのに処理が終わっていないコマ（pick より新しい分）: この sync は見送った（処理の遅れ。classifyMiss）
        for (int i = pick + 1; i <= eligible; ++i) ready_[size_t(i)].heldNotReady = true;
        if (pick < 0) {
            notReadyHolds_.fetch_add(1);
            qCDebug(lcPacing) << "syncFront hold: frame GPU not done";
            if (!heartbeat_) {   // 拍がないときは自分で描き直しを頼む（拍があれば次の拍で見直す）
                QMetaObject::invokeMethod(this, [this] {
                    QTimer::singleShot(1, this, [this] { if (!ready_.empty()) kickPresent(); });
                }, Qt::QueuedConnection);
            }
            return false;
        }
    }
    // pick より古いコマは出す時刻を過ぎたので出さない
    for (int i = 0; i < pick; ++i) {
        ReadyFrame r = ready_.front();
        ready_.pop_front();
        deadFences_.push_back(r.fence);
        spare_.push_back({r.slot, nullptr});
        ++overwrittenSince_;
    }
    ReadyFrame r = ready_.front();
    ready_.pop_front();

    GLsync freeFence = nullptr;
    {
        QMutexLocker lock(&fenceMutex_);
        freeFence = displayDoneFence_;   // 古い表を描画スレッドが読み終えた印
        displayDoneFence_ = nullptr;
        if (frameFence_) deadFences_.push_back(frameFence_);
        frameFence_ = r.fence;           // 描画スレッドはこれを待ってから貼る（waitFrameFence）
        frameFenceWaited_ = false;
    }
    if (front_.fbo) spare_.push_back({front_, freeFence});
    else if (freeFence) deadFences_.push_back(freeFence);

    front_ = r.slot;
    front_.valid = true;
    front_.shown.syncNs = now;
    front_.shown.entryGen = gen;
    front_.shown.heldNotReady = r.heldNotReady;
    qCDebug(lcPacing) << "syncFront SWAP gen" << gen << "frame" << front_.shown.frameNo << "tex" << front_.dispTex
                      << "ready left" << ready_.size() << "spare" << spare_.size();
    if (uploadAfterRender()) backRenderPending_.store(true);   // backFreed はこの描画を GL へ出した後（noteAfterRendering）
    else emit backFreed();     // 描画スレッドから。受け手は Queued
    return true;
}
