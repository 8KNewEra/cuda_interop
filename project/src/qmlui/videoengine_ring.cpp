// ==============================================================
// VideoEngine の組（Slot）の輪: 表・処理済み・裏・空き（RENDER_CORE.md 6）
//   組 = 表示の大きさのテクスチャ（RGBA16。表示用の縮小と表示ツールの結果）＋ そのコマのヒストグラムの通し番号。
//   全解像度の画像は組には持たない（FrameStore。最後に処理したコマだけ）。
//   どの組に書くか（acquireBack）、書き終えたコマを処理済みへ（commitBack）、どれを表に入れるか（syncFront）、
//   組の数（decideRingSize / rebuildRing）。すべて GUI スレッド
// ==============================================================
#include "src/qmlui/videoengine.h"
#include "src/main/renderdebug.h"
#include "src/main/apicheck.h"
#include "src/qmlui/glreferenceproc.h"

#include <QDebug>
#include <QOpenGLContext>
#include <QOpenGLExtraFunctions>
#include <QTimer>
#include <algorithm>

namespace {
constexpr int kMinSlots = 2;   // 表と裏（以前と同じ）
constexpr int kMaxSlots = 4;   // 表 ＋ 処理済み 2 ＋ 裏。3 周期分の順番待ちを吸える（360Hz でも 8.3ms）
// 組を増やすときに残す表示用 GPU のメモリ（全体に対する割合。ドライバ・画面合成・後から確保するものの分）
constexpr double kVramReserveRatio = 0.10;
}

// ==============================================================
// 組を作る（ファイルを開いたとき・組のテクスチャの大きさが変わったとき）
// ==============================================================

// 表示用 GPU の空き（retireGl でまだ消していない分を足す）から、全体の 1 割を残して何組増やせるか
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
    RENDER_LOG << QString("[VideoEngine] 表示の組: %1 組（最大 %2。1 組 %3 GB、表示用 GPU の空き %4 GB / %5 GB、"
                                  "1 割は残す%6）")
                          .arg(n).arg(kMaxSlots).arg(bytesPerSlot / 1e9, 0, 'f', 2)
                          .arg((qint64(freeB) + retiredBytes_) / 1e9, 0, 'f', 1).arg(totalB / 1e9, 0, 'f', 1)
                          .arg(n < kMaxSlots ? "。メモリが足りないので減らした" : "");
    return n;
}

qint64 VideoEngine::slotBytes(const QSize& texSize)
{
    return qint64(texSize.width()) * texSize.height() * 8;   // RGBA16
}

QString VideoEngine::ringMemoryText() const
{
    const qint64 one = slotBytes(displayCap_);
    const qint64 full = frames_.bytes() + (glRef_ ? glRef_->bytes() : 0);
    return QString("全解像度 %1 GB ＋ 組 %2 個 × %3 GB = %4 GB・消す待ち %5 GB")
        .arg(full / 1e9, 0, 'f', 2).arg(slotsMade_).arg(one / 1e9, 0, 'f', 3)
        .arg(one * slotsMade_ / 1e9, 0, 'f', 2).arg(retiredBytes_ / 1e9, 0, 'f', 2);
}

// ファイルを開いた（最初のコマ）: 組の数を決めて足りない分を作る。処理済みのコマは出さない。
//   大きさが今と違う空きの組は消す（表・裏は回ってきたとき acquireBack が作り直す）
void VideoEngine::rebuildRing()
{
    dropAllReady();
    for (SpareSlot& sp : spare_) {
        if (sp.slot.texSize == displayCap_) continue;   // そのまま使う
        if (sp.freeFence) { deadFences_.push_back(sp.freeFence); sp.freeFence = nullptr; }
        destroySlot(sp.slot);
        --slotsMade_;
    }
    spare_.erase(std::remove_if(spare_.begin(), spare_.end(), [](const SpareSlot& sp) { return sp.slot.tex == 0; }),
                 spare_.end());
    deleteDeadFences();
    ringSize_ = decideRingSize(slotBytes(displayCap_));
    ringDecided_ = true;
    ringCompleteSent_ = false;
    // 余った空きの組は消す（前のファイルより組を減らした）
    while (slotsMade_ > ringSize_ && !spare_.empty()) {
        destroySlot(spare_.back().slot);
        if (spare_.back().freeFence) deadFences_.push_back(spare_.back().freeFence);
        spare_.pop_back();
        --slotsMade_;
    }
    // 足りない分を今作る（表示の大きさなので軽い）
    const int need = ringSize_ - slotsMade_;
    if (need > 0) requestSlots(need);
    noteRingProgress();
}

// 組を n 個作って裏か空きに入れる。作れなければ作れた数で足りることにする
void VideoEngine::requestSlots(int n)
{
    for (int i = 0; i < n; ++i) {
        Slot s;
        if (!createSlot(s, displayCap_)) { ringSize_ = std::max(1, slotsMade_); break; }
        ++slotsMade_;
        if (!back_.tex) putBack(s);
        else spare_.push_back({s, nullptr});
    }
}

// 組が全部そろったら知らせる（決めるたびに 1 回）
void VideoEngine::noteRingProgress()
{
    if (ringCompleteSent_ || !ringComplete()) return;
    ringCompleteSent_ = true;
    emit ringCompleted();
}

// 表示の大きさのテクスチャ（RGBA16。CUDA が surface で書く）
bool VideoEngine::createSlot(Slot& s, const QSize& texSize)
{
    s = Slot{};
    while (glGetError() != GL_NO_ERROR) {}   // 前の誤りを捨てる（作れたかをこの後の glGetError で見る）
    glGenTextures(1, &s.tex);
    glBindTexture(GL_TEXTURE_2D, s.tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16, texSize.width(), texSize.height(), 0, GL_RGBA, GL_UNSIGNED_SHORT, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glBindTexture(GL_TEXTURE_2D, 0);
    s.texSize = texSize;
    if (glGetError() == GL_OUT_OF_MEMORY) {
        qWarning() << "[VideoEngine] 組を作れない（表示用 GPU のメモリが足りない）";
        destroySlot(s);
        return false;
    }
    if (!CUDA_OK(cudaGraphicsGLRegisterImage(&s.res, s.tex, GL_TEXTURE_2D, cudaGraphicsRegisterFlagsSurfaceLoadStore))) {
        destroySlot(s);
        return false;
    }
    return true;
}

// ==============================================================
// コマごとの受け渡し: 裏に書く → 処理済み → 表
// ==============================================================

// 書く組を用意する: 裏 → 空き（描画が読み終えるのを GPU 側で待つ）→ 足りなければ作る →
//   どれも無ければ処理済みの一番古いコマを上書きする
bool VideoEngine::acquireBack()
{
    deleteDeadFences();
    if (!back_.tex) {
        // 空きが無く、組の数に足りなければ作る
        if (spare_.empty() && slotsMade_ < ringSize_) requestSlots(1);
        takeSpareToBack();
        if (!back_.tex && !ready_.empty()) {
            const ReadyFrame r = ready_.front();
            ready_.pop_front();
            deadFences_.push_back(r.fence);
            putBack(r.slot);
            ++overwrittenSince_;   // 表示の計測: 出ないまま消えたコマ
        }
        if (!back_.tex) return false;
    }
    // 組のテクスチャの大きさが今と違う組（画面より大きく映すよう頼まれて広げる前の組）は作り直す
    if (back_.texSize != displayCap_) {
        Slot old = takeBack();
        destroySlot(old);
        --slotsMade_;
        {
            QMutexLocker lock(&fenceMutex_);
            if (backFreeFence_) { glDeleteSync(backFreeFence_); backFreeFence_ = nullptr; }
        }
        if (spare_.empty() && slotsMade_ < ringSize_) requestSlots(1);
        takeSpareToBack();
        if (!back_.tex) return false;
    }
    return true;
}

void VideoEngine::takeSpareToBack()
{
    if (back_.tex || spare_.empty()) return;
    const SpareSlot sp = spare_.back();
    spare_.pop_back();
    putBack(sp.slot);
    QMutexLocker lock(&fenceMutex_);
    if (backFreeFence_) glDeleteSync(backFreeFence_);
    backFreeFence_ = sp.freeFence;
}

VideoEngine::Slot VideoEngine::takeBack()
{
    Slot s = back_;
    back_ = Slot{};
    return s;
}

void VideoEngine::putBack(const Slot& s)
{
    back_ = s;
    back_.valid = false;
    back_.used = QSize();          // 書いたときに決める（renderDisplay）
    back_.histSeq = 0;
}

void VideoEngine::commitBack(const ShownFrame& shown, qint64 releaseAtNs, quint64 releaseAtGen)
{
    ReadyFrame r;
    r.slot = takeBack();
    r.slot.shown = shown;
    r.slot.key = ++commitSeq_;
    r.fence = makeFrameFence();
    r.releaseAtNs = releaseAtNs;
    r.releaseAtGen = releaseAtGen;
    ready_.push_back(r);
}

bool VideoEngine::syncFront()
{
    if (frontReset_.exchange(false)) {       // reset（ファイルを閉じた）: 表を消す
        front_.valid = false;
        front_.histSeq = 0;
        front_.shown = ShownFrame{};
        if (releasing_ && front_.tex) {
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
        return false;
    }
    int pick = eligible;
    // vsync オン: GPU の処理が終わっていないコマは入れない（描画がそれを待って vblank に遅れる）。vsync オフは待たない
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
    if (front_.tex) spare_.push_back({front_, freeFence});
    else if (freeFence) deadFences_.push_back(freeFence);

    front_ = r.slot;
    front_.valid = true;
    front_.shown.syncNs = now;
    front_.shown.entryGen = gen;
    front_.shown.heldNotReady = r.heldNotReady;
    emit backFreed();          // 受け手は Queued
    return true;
}

// 処理済みのコマを出さずに空きへ（ファイルを閉じた・シーク）。描画は読んでいないので空きのフェンスは要らない
void VideoEngine::dropAllReady()
{
    while (!ready_.empty()) {
        ReadyFrame r = ready_.front();
        ready_.pop_front();
        deadFences_.push_back(r.fence);
        r.slot.valid = false;
        r.slot.histSeq = 0;
        spare_.push_back({r.slot, nullptr});
    }
}

// ==============================================================
// ファイルの後始末（全解像度の画像と組を手放す）
// ==============================================================

void VideoEngine::releaseFileResources()
{
    reset();   // 処理済みのコマを空きへ・表は次の sync で消す・計測を戻す
    releasing_ = true;
    releaseStartNs_ = mono_now_ns();
    releaseRenders_ = 0;
    releaseFreedBytes_ = 0;
    releaseDeleteMs_ = 0;
    if (makeCurrent()) {
        // 全解像度の画像・GL 版のテクスチャ・画像保存用（大きさはファイルごと。次のファイルの最初のコマで作り直す:
        //   forceInputReinit_）。読み書きしている CUDA の仕事を終えてから放す
        waitScreenshotSaved();
        const qint64 t0 = mono_now_ns();
        if (interop_stream) CUDA_OK(cudaStreamSynchronize(interop_stream));
        releaseFreedBytes_ += frames_.bytes() + (glRef_ ? glRef_->bytes() : 0);
        releaseFrameStore();
        procIsInput_ = true;
        if (glRef_) glRef_->releaseTextures();
        releaseDeleteMs_ += (mono_now_ns() - t0) / 1e6;
        if (d_cudaScreenshot) {
            releaseFreedBytes_ += qint64(d_cudaScreenshotPitch) * height_;
            cudaFree(d_cudaScreenshot);
            d_cudaScreenshot = nullptr;
            d_cudaScreenshotPitch = 0;
        }
        // 裏と空きの組を消す（表は次の sync が外してから: syncFront → continueRelease）
        if (back_.tex) {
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

// 後始末の続き（描画が画面に入るたびに呼ばれる）:
//   表から外した組と、消してよくなった GL の資源を消す。全部消えたら GPU で終わるのを待って知らせる
void VideoEngine::continueRelease()
{
    if (!releasing_) return;
    if (!makeCurrent()) {   // 文脈が無い（初期化に失敗した）: 消すものも無いので終わったことにする
        releasing_ = false;
        emit fileResourcesReleased();
        return;
    }
    if (releasedFront_.tex) {
        destroySlot(releasedFront_);
        --slotsMade_;
    }
    collectRetiredGl();
    deleteDeadFences();
    if (!front_.tex && retiredGl_.empty()) {
        const qint64 tFinish = mono_now_ns();
        glFinish();   // この文脈で消したものを GPU で手放させる
        releasing_ = false;
        slotsMade_ = 0;
        RENDER_LOG << QString("[VideoEngine] 前のファイルの画像と組を片付けた: %1 ms（描画 %2 回を待った・消した %3 GB（%4 ms）・"
                                      "GPU の終わりを待つ %5 ms）")
                                  .arg((mono_now_ns() - releaseStartNs_) / 1e6, 0, 'f', 1).arg(releaseRenders_)
                                  .arg(releaseFreedBytes_ / 1e9, 0, 'f', 2).arg(releaseDeleteMs_, 0, 'f', 1)
                                  .arg((mono_now_ns() - tFinish) / 1e6, 0, 'f', 1);
        emit fileResourcesReleased();
        return;
    }
    // まだ: 描画 2 回を進めるため描き直しを頼む（隠れていて描かないときは、見えて描いたときに進む）
    emit frameReady();
}

void VideoEngine::destroySlot(Slot& s)
{
    // 組のテクスチャから作った surface を先に片付ける（組で共用のリング）
    dispSurfRetire_.drain();
    if (s.res) { cudaGraphicsUnregisterResource(s.res); s.res = nullptr; }
    retireGl(s.tex, 0, slotBytes(s.texSize));
    s = Slot{};
}

void VideoEngine::deleteDeadFences()
{
    for (GLsync f : deadFences_) if (f) glDeleteSync(f);
    deadFences_.clear();
}
