// ==============================================================
// VideoEngine の組（Slot）の輪: 表・処理済み・裏・空き（videoengine.h の先頭の説明）
//   責任: 処理したコマを置く組を持ち回すこと。どの組に書くか（acquireBack）、書き終えたコマを処理済みへ（commitBack）、
//   どのコマを表に入れるか（syncFront）、組の数をいくつにするか（rebuildRing / decideRingSize）
//
//   スレッド: すべて GUI スレッド（描画も PresentHost が GUI スレッドでする）。syncFront は描画の sync の中（PresentHost の文脈が
//   カレント）、ほかは engine のコンテキストがカレントのとき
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
//   裏があればそれ。無ければ空き（描画が読み終えるのを GPU 側で待つ）→ まだ組の数に足りなければ作る →
//   どれも無ければ、処理済みのうち一番古いコマを出さずに上書きする（以前の「裏を上書き」と同じ）
bool VideoEngine::acquireBack()
{
    deleteDeadFences();
    if (!fbo) {
        // 空きが無く、組の数に足りなければ頼む（別スレッドで作るなら今は無い。届いたら backFreed で呼び直される）
        if (spare_.empty() && slotsMade_ + slotsPending_ < ringSize_) requestSlots(1, width_, height_);
        takeSpareToBack();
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
        --slotsMade_;
        {
            QMutexLocker lock(&fenceMutex_);
            if (backFreeFence_) { glDeleteSync(backFreeFence_); backFreeFence_ = nullptr; }
        }
        if (spare_.empty() && slotsMade_ + slotsPending_ < ringSize_) requestSlots(1, width_, height_);
        takeSpareToBack();
        if (!fbo) return false;   // 作っている（届いたら backFreed で呼び直される）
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

// 処理済みのコマを出さずに空きへ（ファイルを閉じた・シーク）。描画は読んでいないので空きのフェンスは要らない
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
    ringMadeLast_ = ringFreedLast_ = 0;
    ringMakeMsLast_ = ringFreeMsLast_ = 0;
    const qint64 tFree = mono_now_ns();
    const int madeBefore = slotsMade_;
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
    ringCompleteSent_ = false;
    const int afterFree0 = slotsMade_;
    // 余った空きの組は消す（前のファイルより組を減らした）
    while (slotsMade_ > ringSize_ && !spare_.empty()) {
        destroySlot(spare_.back().slot);
        if (spare_.back().freeFence) deadFences_.push_back(spare_.back().freeFence);
        spare_.pop_back();
        --slotsMade_;
    }
    ringFreedLast_ = std::max(0, madeBefore - slotsMade_);
    ringFreeMsLast_ = (mono_now_ns() - tFree) / 1e6;
    (void)afterFree0;
    const qint64 tMake = mono_now_ns();
    // 足りない分を今頼む（再生の途中で 1GB 単位の確保をしてがくつかない）。作るのは別スレッド（SlotMaker）で、届いたら
    //   裏か空きに入る（onSlotMade）。以前はここで作っていて、1 組 260〜510 ms × 組の数だけ GUI と表示が止まっていた
    const int need = ringSize_ - slotsMade_ - slotsPending_;
    ringMadeLast_ = std::max(0, need);
    if (need > 0) requestSlots(need, width, height);
    ringMakeMsLast_ = (mono_now_ns() - tMake) / 1e6;
    noteRingProgress();   // 前のファイルの組をそのまま使えた・ここで作った
}

QString VideoEngine::ringMemoryText() const
{
    const qint64 one = (width_ > 0 && height_ > 0) ? slotBytes(width_, height_, rgba16_) : 0;
    return QString("組 %1 個（頼んで届いていない %2）× %3 GB = %4 GB・消す待ち %5 GB")
        .arg(slotsMade_).arg(slotsPending_).arg(one / 1e9, 0, 'f', 2)
        .arg(one * slotsMade_ / 1e9, 0, 'f', 2).arg(retiredBytes_ / 1e9, 0, 'f', 2);
}

// ---- ファイルの後始末 ----
void VideoEngine::releaseFileResources()
{
    reset();   // 処理済みのコマを空きへ・表は次の sync で消す・計測を戻す
    releasing_ = true;
    releaseStartNs_ = mono_now_ns();
    releaseRenders_ = 0;
    releaseFreedBytes_ = 0;
    releaseDeleteMs_ = 0;
    if (makeCurrent()) {
        // 入力テクスチャと画像保存用（大きさはファイルごと。次のファイルの最初のコマで作り直す: forceInputReinit_）
        waitScreenshotSaved();
        inputSurfRetire.drain();
        if (cudaResource1) { cudaGraphicsUnregisterResource(cudaResource1); cudaResource1 = nullptr; }
        if (inputTextureID) {
            retireGl(inputTextureID, 0, qint64(width_) * height_ * (rgba16_ ? 8 : 4));
            inputTextureID = 0;
        }
        if (d_cudaScreenshot) {
            releaseFreedBytes_ += qint64(d_cudaScreenshotPitch) * height_;
            cudaFree(d_cudaScreenshot);
            d_cudaScreenshot = nullptr;
            d_cudaScreenshotPitch = 0;
        }
        // 裏と空きの組を消す（表は次の sync が外してから: syncFront → continueRelease）
        if (fbo) {
            Slot s = takeBack();
            destroySlot(s);
            --slotsMade_;
        }
        for (SpareSlot& sp : spare_) {
            if (sp.freeFence) deadFences_.push_back(sp.freeFence);
            destroySlot(sp.slot);
            --slotsMade_;
        }
        spare_.clear();
        {
            QMutexLocker lock(&fenceMutex_);
            if (backFreeFence_) { glDeleteSync(backFreeFence_); backFreeFence_ = nullptr; }
        }
        deleteDeadFences();
    }
    ringDecided_ = false;
    ringCompleteSent_ = false;
    forceInputReinit_ = true;
    continueRelease();
}

// 後始末の続き（GUI スレッド。描画が画面に入るたび・頼んでいた組が届くたびに呼ばれる）:
//   表から外した組を消し、消してよくなった GL の資源を消す。全部消えたら GPU で終わるのを待って知らせる
void VideoEngine::continueRelease()
{
    if (!releasing_) return;
    if (!makeCurrent()) {   // 文脈が無い（初期化に失敗した）: 消すものも無いので終わったことにする
        releasing_ = false;
        emit fileResourcesReleased();
        return;
    }
    if (releasedFront_.fbo) {
        destroySlot(releasedFront_);
        --slotsMade_;
    }
    collectRetiredGl();
    deleteDeadFences();
    if (!front_.fbo && retiredGl_.empty() && texDeletesPending_ == 0 && slotsPending_ == 0) {
        const qint64 tFinish = mono_now_ns();
        glFinish();   // この文脈で消したもの（FBO など）も GPU で手放させる（大きいテクスチャは SlotMaker が消して待った）
        releasing_ = false;
        slotsMade_ = 0;
        qDebug().noquote() << QString("[VideoEngine] 前のファイルの組を片付けた: %1 ms（描画 %2 回を待った・消した %3 GB（別のスレッドで %4 ms）・"
                                      "GPU の終わりを待つ %5 ms）")
                                  .arg((mono_now_ns() - releaseStartNs_) / 1e6, 0, 'f', 1).arg(releaseRenders_)
                                  .arg(releaseFreedBytes_ / 1e9, 0, 'f', 2).arg(releaseDeleteMs_, 0, 'f', 1)
                                  .arg((mono_now_ns() - tFinish) / 1e6, 0, 'f', 1);
        emit fileResourcesReleased();
        return;
    }
    // まだ: 表を外す sync・消してよい時期（描画 2 回）を進めるため、描き直しを頼む（画面に入ると recordShownFrame からまた呼ばれる）。
    //   ウィンドウが隠れていて描かないときは、見えて描いたときに進む
    emit frameReady();
}

// 組が全部そろったら知らせる（決めるたびに 1 回）
void VideoEngine::noteRingProgress()
{
    if (ringCompleteSent_ || !ringComplete()) return;
    ringCompleteSent_ = true;
    emit ringCompleted();
}

// 組を n 個頼む。SlotMaker があれば別スレッドで作る（onSlotMade）。無ければここで作って裏か空きに入れる
void VideoEngine::requestSlots(int n, int width, int height)
{
    if (n <= 0) return;
    if (slotMaker_ && slotMaker_->running()) {
        slotsPending_ += n;
        slotMaker_->request(n, width, height, rgba16_);
        return;
    }
    for (int i = 0; i < n; ++i) {
        Slot s;
        if (!createSlot(s, width, height)) { ringSize_ = std::max(1, slotsMade_); break; }
        ++slotsMade_;
        if (!fbo) putBack(s);
        else spare_.push_back({s, nullptr});
    }
}

// 別スレッドで作った組を受け取る: テクスチャを作り終えるのを GPU 側で待ち、この文脈の FBO を作って裏か空きに入れる
//   （FBO は文脈ごとのもので共有されないので、作るスレッドでは作らない）
void VideoEngine::onSlotMade(const SlotMaker::Made& m)
{
    slotsPending_ = std::max(0, slotsPending_ - 1);
    if (releasing_) {
        // ファイルの後始末の間に届いた組（前のファイルで頼んだ分）は捨てる
        if (m.ok && makeCurrent()) {
            glWaitSync(m.fence, 0, GL_TIMEOUT_IGNORED);
            glDeleteSync(m.fence);
            discardMade(m);
        }
        continueRelease();
        return;
    }
    if (!m.ok) {
        qWarning() << "[VideoEngine] 組を作れない（表示用 GPU のメモリが足りない）";
        ringSize_ = std::max(1, slotsMade_ + slotsPending_);
        noteRingProgress();   // 作れた数で足りることにした
        return;
    }
    if (!makeCurrent()) { discardMade(m); return; }
    glWaitSync(m.fence, 0, GL_TIMEOUT_IGNORED);
    glDeleteSync(m.fence);
    // 頼んだ後に大きさ・形式が変わった（別のファイルを開いた）・組が足りている: 捨てて、足りなければ今の大きさで頼み直す
    if (m.w != width_ || m.h != height_ || m.rgba16 != rgba16_ || slotsMade_ >= ringSize_) {
        discardMade(m);
        const int need = ringSize_ - slotsMade_ - slotsPending_;
        if (need > 0 && width_ > 0 && height_ > 0) requestSlots(need, width_, height_);
        return;
    }
    Slot s;
    auto makeFbo = [this](GLuint& f, GLuint tex) {
        glGenFramebuffers(1, &f);
        glBindFramebuffer(GL_FRAMEBUFFER, f);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
    };
    s.fboTex = m.fboTex;   makeFbo(s.fbo, s.fboTex);
    s.tempTex = m.tempTex; makeFbo(s.tempfbo, s.tempTex);
    s.res = m.res; s.resShot = m.resShot;
    s.w = m.w; s.h = m.h; s.rgba16 = m.rgba16;
    s.size = QSize(m.w, m.h);
    s.dispTex = s.fboTex;
    ++slotsMade_;
    if (!fbo) putBack(s);
    else spare_.push_back({s, nullptr});
    qDebug().noquote() << QString("[VideoEngine] 組を作った（別のスレッド）: テクスチャ %1ms・CUDA の登録 %2ms（%3 / %4 組）")
                          .arg(m.texMs, 0, 'f', 1).arg(m.regMs, 0, 'f', 1).arg(slotsMade_).arg(ringSize_);
    emit backFreed();   // 組を待っていたコマを処理できる（受け手は Queued）
    noteRingProgress();
}

void VideoEngine::discardMade(const SlotMaker::Made& m)
{
    if (m.res)     cudaGraphicsUnregisterResource(m.res);
    if (m.resShot) cudaGraphicsUnregisterResource(m.resShot);
    const qint64 half = slotBytes(m.w, m.h, m.rgba16) / 2;
    retireGl(m.fboTex, 0, half);
    retireGl(m.tempTex, 0, half);
}

void VideoEngine::takeSpareToBack()
{
    if (fbo || spare_.empty()) return;
    const SpareSlot sp = spare_.back();
    spare_.pop_back();
    putBack(sp.slot);
    QMutexLocker lock(&fenceMutex_);
    if (backFreeFence_) glDeleteSync(backFreeFence_);
    backFreeFence_ = sp.freeFence;
}

// ==============================================================
// 表へ入れる（描画の sync。VideoItem / HistogramItem::updatePaintNode）
//   処理済みのコマ（出す順）のうち、出してよい（sync の回数・時刻が来た）もので、GPU の処理が終わった一番新しいものを表に入れる。
//   それより古い出してよいコマは出さずに空きへ（出す時刻を過ぎている）。古い表は空きへ。描画（GPU）がまだ読んでいるかもしれない
//   ので、最後の描画のフェンス（displayDoneFence_）を空きのフェンスにして、engine は書く前にそれを待つ
// ==============================================================
bool VideoEngine::syncFront()
{
    if (frontReset_.exchange(false)) {       // reset（ファイルを閉じた）: 表を消す
        front_.valid = false;
        front_.histValid = false;
        front_.shown = ShownFrame{};
        if (releasing_ && front_.fbo) {
            // ファイルの後始末: 表の組も消す（この sync の後は貼らない。消すのは engine の文脈で: continueRelease）
            releasedFront_ = front_;
            front_ = Slot{};
            QMutexLocker lock(&fenceMutex_);
            if (displayDoneFence_) { deadFences_.push_back(displayDoneFence_); displayDoneFence_ = nullptr; }
        }
    }
    if (ready_.empty()) return false;
    const quint64 gen = syncGen_.load();   // vblank の拍の回数（onVblankTick）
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
    //   終わっていないコマを入れると、描画が GPU 上でそれを待ち、狙った vblank に遅れる。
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
        freeFence = displayDoneFence_;   // 古い表を描画が読み終えた印
        displayDoneFence_ = nullptr;
        if (frameFence_) deadFences_.push_back(frameFence_);
        frameFence_ = r.fence;           // 描画はこれを待ってから貼る（waitFrameFence）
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
    emit backFreed();          // 受け手は Queued
    return true;
}
