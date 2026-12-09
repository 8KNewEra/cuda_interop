// ==============================================================
// VideoEngine の組（Slot）の輪: 表・処理済み・裏・空き（RENDER_CORE.md 6）
//   組 = 表示の大きさのテクスチャ（D3D11 の RGBA16F。表示用の縮小と表示ツールの結果）＋ そのコマのヒストグラムの通し番号。
//   書く・読むの順番は D3D11FrameSync の共有フェンス（書き終えた値 wrote・描画が読み終える値 freeAfter）。
//   全解像度の画像は組には持たない（FrameStore。最後に処理したコマだけ）。
//   どの組に書くか（acquireBack）、書き終えたコマを処理済みへ（commitBack）、どれを表に入れるか（syncFront）、
//   組の数（decideRingSize / rebuildRing）。すべて GUI スレッド
// ==============================================================
#include "src/qmlui/videoengine.h"
#include "src/main/renderdebug.h"
#include "src/main/apicheck.h"
#include "src/qmlui/d3d11framesync.h"

#include <QDebug>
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

// 表示用 GPU の空きから、全体の 1 割を残して何組増やせるか
int VideoEngine::decideRingSize(qint64 bytesPerSlot) const
{
    size_t freeB = 0, totalB = 0;
    if (cudaMemGetInfo(&freeB, &totalB) != cudaSuccess || totalB == 0 || bytesPerSlot <= 0) {
        cudaGetLastError();
        return kMinSlots;
    }
    const qint64 avail = qint64(freeB) - qint64(double(totalB) * kVramReserveRatio);
    const int extra = avail > 0 ? int(avail / bytesPerSlot) : 0;
    const int n = std::clamp(slotsMade_ + extra, kMinSlots, kMaxSlots);
    RENDER_LOG << QString("[VideoEngine] 表示の組: %1 組（最大 %2。1 組 %3 GB、表示用 GPU の空き %4 GB / %5 GB、"
                                  "1 割は残す%6）")
                          .arg(n).arg(kMaxSlots).arg(bytesPerSlot / 1e9, 0, 'f', 2)
                          .arg(qint64(freeB) / 1e9, 0, 'f', 1).arg(totalB / 1e9, 0, 'f', 1)
                          .arg(n < kMaxSlots ? "。メモリが足りないので減らした" : "");
    return n;
}

QString VideoEngine::ringMemoryText() const
{
    const qint64 one = DisplayTexture::bytes(displayCap_);
    const qint64 full = frames_.bytes();
    const qint64 shot = d_cudaScreenshot ? qint64(d_cudaScreenshotPitch) * height_ : 0;   // 画像保存の写し先
    const qint64 proc = CUDA_IMG_Proc ? CUDA_IMG_Proc->proc_buf_bytes() : 0;           // 処理パスの間（ON のときだけ）
    return QString("全解像度 %1 GB ＋ 組 %2 個 × %3 GB = %4 GB ＋ 画像保存 %5 GB ＋ 処理パスの作業 %6 GB")
        .arg(full / 1e9, 0, 'f', 2).arg(slotsMade_).arg(one / 1e9, 0, 'f', 3)
        .arg(one * slotsMade_ / 1e9, 0, 'f', 2).arg(shot / 1e9, 0, 'f', 2).arg(proc / 1e9, 0, 'f', 2);
}

// ファイルを開いた（最初のコマ）: 組の数を決めて足りない分を作る。処理済みのコマは出さない。
//   大きさが今と違う空きの組は消す（表・裏は回ってきたとき acquireBack が作り直す）
void VideoEngine::rebuildRing()
{
    dropAllReady();
    for (SpareSlot& sp : spare_) {
        if (sp.slot.tex.size == displayCap_) continue;   // そのまま使う
        destroySlot(sp.slot);
        --slotsMade_;
    }
    spare_.erase(std::remove_if(spare_.begin(), spare_.end(), [](const SpareSlot& sp) { return !sp.slot.tex.valid(); }),
                 spare_.end());
    ringSize_ = decideRingSize(DisplayTexture::bytes(displayCap_));
    ringDecided_ = true;
    ringCompleteSent_ = false;
    // 余った空きの組は消す（前のファイルより組を減らした）
    while (slotsMade_ > ringSize_ && !spare_.empty()) {
        destroySlot(spare_.back().slot);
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
        if (!back_.tex.valid()) putBack(s, 0);
        else spare_.push_back({s, 0});
    }
}

// 組が全部そろったら知らせる（決めるたびに 1 回）
void VideoEngine::noteRingProgress()
{
    if (ringCompleteSent_ || !ringComplete()) return;
    ringCompleteSent_ = true;
    emit ringCompleted();
}

// 表示の大きさのテクスチャ（D3D11 の RGBA16F。表示の D3D11 のデバイスに作り、CUDA が surface で書く。DisplayTexture）
bool VideoEngine::createSlot(Slot& s, const QSize& texSize)
{
    s = Slot{};
    if (!sync_) return false;   // 表示がまだつながっていない（PresentHost::initialize の前）
    QString why;
    if (!s.tex.create(sync_->device(), texSize, &why)) {
        qWarning().noquote() << "[VideoEngine] 組を作れない（表示用 GPU のメモリが足りない など）:" << why;
        return false;
    }
    return true;
}

// ==============================================================
// コマごとの受け渡し: 裏に書く → 処理済み → 表
// ==============================================================

// 書く組を用意する: 裏 → 空き（描画が読み終えるのは書く直前に GPU で待つ: backFreeAfter_）→ 足りなければ作る →
//   どれも無ければ処理済みの一番古いコマを上書きする
bool VideoEngine::acquireBack()
{
    if (!back_.tex.valid()) {
        // 空きが無く、組の数に足りなければ作る
        if (spare_.empty() && slotsMade_ < ringSize_) requestSlots(1);
        takeSpareToBack();
        if (!back_.tex.valid() && !ready_.empty()) {
            const ReadyFrame r = ready_.front();   // 描画は読んでいない（書いたのは同じストリーム）
            ready_.pop_front();
            putBack(r.slot, 0);
            ++overwrittenSince_;   // 表示の計測: 出ないまま消えたコマ
        }
        if (!back_.tex.valid()) return false;
    }
    // 組のテクスチャの大きさが今と違う組（画面より大きく映すよう頼まれて広げる前の組）は作り直す
    if (back_.tex.size != displayCap_) {
        Slot old = takeBack();
        destroySlot(old);
        --slotsMade_;
        if (spare_.empty() && slotsMade_ < ringSize_) requestSlots(1);
        takeSpareToBack();
        if (!back_.tex.valid()) return false;
    }
    return true;
}

void VideoEngine::takeSpareToBack()
{
    if (back_.tex.valid() || spare_.empty()) return;
    const SpareSlot sp = spare_.back();
    spare_.pop_back();
    putBack(sp.slot, sp.freeAfter);
}

VideoEngine::Slot VideoEngine::takeBack()
{
    Slot s = back_;
    back_ = Slot{};
    backFreeAfter_ = 0;
    return s;
}

// 組を裏にする。freeAfter: この描画の値が終われば描画はこの組を読み終えている（書く前に待つ。0 = 待たない）
void VideoEngine::putBack(const Slot& s, quint64 freeAfter)
{
    back_ = s;
    backFreeAfter_ = freeAfter;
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
    // 書き終えた合図（描画はこの値を GPU で待ってから貼る: waitFrontWritten）。積めなければ CPU で書き終えるのを待つ
    r.wrote = sync_ ? sync_->cudaSignalWrote(interop_stream) : 0;
    if (!r.wrote) {
        static int fails = 0;
        if (++fails <= 5) qWarning() << "[VideoEngine] 書き終えた合図を積めないので、CPU で書き終えるのを待つ";
        CUDA_OK(cudaStreamSynchronize(interop_stream));
    }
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
        if (releasing_ && front_.tex.valid()) {
            // ファイルの後始末: 表の組も消す（この sync の後は貼らない。消すのは描画が進んでから: continueRelease）
            releasedFront_ = front_;
            front_ = Slot{};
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
        auto done = [&](const ReadyFrame& r) { return !sync_ || sync_->wroteDone(r.wrote); };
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
        spare_.push_back({r.slot, 0});   // 描画は読んでいない
        ++overwrittenSince_;
    }
    ReadyFrame r = ready_.front();
    ready_.pop_front();

    frontWrote_ = r.wrote;   // 描画はこれを GPU で待ってから貼る（waitFrontWritten）
    frontWaited_ = false;
    // 古い表を最後に読んだのは、この sync の前に出した描画（この描画からは新しい表を貼る: VideoItem）
    if (front_.tex.valid()) spare_.push_back({front_, sync_ ? sync_->lastDrawn() : 0});

    front_ = r.slot;
    front_.valid = true;
    front_.shown.syncNs = now;
    front_.shown.entryGen = gen;
    front_.shown.heldNotReady = r.heldNotReady;
    emit backFreed();          // 受け手は Queued
    return true;
}

// 処理済みのコマを出さずに空きへ（ファイルを閉じた・シーク）。描画は読んでいないので待つ値は要らない
void VideoEngine::dropAllReady()
{
    while (!ready_.empty()) {
        ReadyFrame r = ready_.front();
        ready_.pop_front();
        r.slot.valid = false;
        r.slot.histSeq = 0;
        spare_.push_back({r.slot, 0});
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
    // 全解像度の画像・画像保存用（大きさはファイルごと。次のファイルの最初のコマで作り直す:
    //   forceInputReinit_）。読み書きしている CUDA の仕事を終えてから放す
    waitScreenshotSaved();
    const qint64 t0 = mono_now_ns();
    if (interop_stream) CUDA_OK(cudaStreamSynchronize(interop_stream));
    releaseFreedBytes_ += frames_.bytes();
    releaseFrameStore();
    procIsInput_ = true;
    if (d_cudaScreenshot) {
        releaseFreedBytes_ += qint64(d_cudaScreenshotPitch) * height_;
        cudaFree(d_cudaScreenshot);
        d_cudaScreenshot = nullptr;
        d_cudaScreenshotPitch = 0;
    }
    // 裏と空きの組を消す（表は次の sync が外してから: syncFront → continueRelease）
    if (back_.tex.valid()) {
        Slot s = takeBack();
        releaseFreedBytes_ += DisplayTexture::bytes(s.tex.size);
        destroySlot(s);
        --slotsMade_;
    }
    for (SpareSlot& sp : spare_) {
        releaseFreedBytes_ += DisplayTexture::bytes(sp.slot.tex.size);
        destroySlot(sp.slot);
        --slotsMade_;
    }
    spare_.clear();
    releaseDeleteMs_ += (mono_now_ns() - t0) / 1e6;
    ringDecided_ = false;
    ringCompleteSent_ = false;
    forceInputReinit_ = true;
    continueRelease();
}

// 後始末の続き（描画が画面に入るたびに呼ばれる）: 表から外した組を消す。表がもう無ければ知らせる。
//   表から外した組は、外した sync の後の描画から貼られていない（その前の描画が読んでいても D3D11 が実体を残す）
void VideoEngine::continueRelease()
{
    if (!releasing_) return;
    if (releasedFront_.tex.valid()) {
        releaseFreedBytes_ += DisplayTexture::bytes(releasedFront_.tex.size);
        destroySlot(releasedFront_);
        --slotsMade_;
    }
    if (!front_.tex.valid()) {
        releasing_ = false;
        slotsMade_ = 0;
        size_t freeB = 0, totalB = 0;   // 計測: 片付けた後の表示用 GPU の空き（開き直しで減っていかないか）
        if (cudaMemGetInfo(&freeB, &totalB) != cudaSuccess) cudaGetLastError();
        qInfo().noquote() << QString("[VideoEngine] 前のファイルの画像と組を片付けた: %1 ms（描画 %2 回を待った・消した %3 GB（%4 ms））。"
                              "表示用 GPU の空き %5 GB / %6 GB")
                                  .arg((mono_now_ns() - releaseStartNs_) / 1e6, 0, 'f', 1).arg(releaseRenders_)
                                  .arg(releaseFreedBytes_ / 1e9, 0, 'f', 2).arg(releaseDeleteMs_, 0, 'f', 1)
                                  .arg(freeB / 1e9, 0, 'f', 2).arg(totalB / 1e9, 0, 'f', 2);
        emit fileResourcesReleased();
        return;
    }
    // まだ: 表を外す描画を頼む（隠れていて描かないときは、見えて描いたときに進む）
    emit frameReady();
}

// 組を消す。書いている CUDA の仕事を終えてから（描画が読んでいる途中でも、D3D11 は GPU が使い終えるまで実体を残す。
//   Qt Quick が包んだもの（VideoItem）も SRV が参照を持つ）
void VideoEngine::destroySlot(Slot& s)
{
    if (s.tex.valid()) {
        if (interop_stream) CUDA_OK(cudaStreamSynchronize(interop_stream));
        s.tex.release();
    }
    s = Slot{};
}

// 組を全部消す（detachDisplay・破棄。描画はもう止まっている）
void VideoEngine::destroyAllSlots()
{
    if (interop_stream) cudaStreamSynchronize(interop_stream);
    for (Slot* o : { &front_, &back_, &releasedFront_ }) o->tex.release();
    for (ReadyFrame& r : ready_) r.slot.tex.release();
    for (SpareSlot& sp : spare_) sp.slot.tex.release();
    front_ = Slot{};
    back_ = Slot{};
    releasedFront_ = Slot{};
    ready_.clear();
    spare_.clear();
    backFreeAfter_ = 0;
    slotsMade_ = 0;
    ringDecided_ = false;
    ringCompleteSent_ = false;
}
