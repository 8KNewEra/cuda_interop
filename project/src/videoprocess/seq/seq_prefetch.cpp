#include "src/videoprocess/seq/seq_prefetch.h"
#include "src/videoprocess/cpu/pinned_frames.h"
#include "src/videoprocess/seq/cpu_cores.h"

#include <QFile>
#include <QFileInfo>
#include <QDebug>
#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdlib>
#include <cuda_runtime.h>
#include <gpuimg/gpuimg_decode.h>
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/error.h>
}

bool SeqPrefetch::open(const ImageSequence& seq, const AVCodecParameters* par, const AVCodec* dec, PinnedFramePool* pool,
                       int device, int workers, int window, int threadsPerWorker, QString* why)
{
    close();
    gpu_    = false;
    split_  = Split{};
    seq_    = seq;
    pool_   = pool;
    window_ = std::max(1, window);
    lastTaken_ = -2;
    lastStep_  = 1;
    stop_   = false;
    workers = std::max(1, workers);
    for (int k = 0; k < workers; k++) {
        AVCodecContext* c = avcodec_alloc_context3(dec);
        if (!c || avcodec_parameters_to_context(c, par) < 0) {
            avcodec_free_context(&c);
            if (why) *why = QStringLiteral("デコーダを準備できません（連番の作業スレッド）");
            close();
            return false;
        }
        // 並べるのはコマ単位（作業スレッドの数）。1 コマの中はスライス並列（対応していれば。持つコマは増えない）
        c->thread_count = std::max(1, threadsPerWorker);
        c->thread_type  = FF_THREAD_SLICE;
        if (pool_) pool_->attach(c, device);
        const int r = avcodec_open2(c, dec, nullptr);
        if (r < 0) {
            if (pool_) pool_->detach(c);
            avcodec_free_context(&c);
            char e[AV_ERROR_MAX_STRING_SIZE] = {};
            av_strerror(r, e, sizeof(e));
            if (why) *why = QStringLiteral("デコーダを開けません（連番の作業スレッド: %1）").arg(QString::fromUtf8(e));
            close();
            return false;
        }
        sliceThreads_ = c->active_thread_type == FF_THREAD_SLICE ? c->thread_count : 1;
        ctxs_.push_back(c);
    }
    for (size_t k = 0; k < ctxs_.size(); k++) threads_.emplace_back(&SeqPrefetch::worker, this, ctxs_[k], int(k));
    return true;
}

bool SeqPrefetch::openGpu(const ImageSequence& seq, int device, int workers, int window, int nSlots, size_t rowBytes,
                          int width, int height, int layout, int sample, const Split& split, QString* why)
{
    close();
    gpu_     = true;
    seq_     = seq;
    pool_    = nullptr;
    device_  = device;
    width_   = width;
    height_  = height;
    layout_  = layout;
    sample_  = sample;
    window_  = std::max(1, window);
    lastTaken_ = -2;
    lastStep_  = 1;
    stop_    = false;
    sliceThreads_ = 1;
    workers  = std::max(1, workers);
    split_   = split;
    warmed_  = false;
    alive_   = workers;
    slotPitch_ = rowBytes;
    slotBytes_ = rowBytes * size_t(height);
    auto failWith = [&](const QString& m) {
        if (why) *why = m;
        close();
        return false;
    };
    if (cudaSetDevice(device) != cudaSuccess) return failWith(QStringLiteral("GPU を選べません（連番の GPU デコード）"));
    const int slotCount = seq.still() ? 1 : split_.gate > 0 ? nSlots : std::max(nSlots, window_ + 2);   // 1 枚の画像は 1 回だけデコードして使い続ける
    for (int k = 0; k < slotCount; k++) {
        void* p = nullptr;
        if (cudaMalloc(&p, slotBytes_) != cudaSuccess) {
            cudaGetLastError();
            return failWith(QStringLiteral("GPU のメモリが足りません（画像のコマ置き場 %1 個目）").arg(k + 1));
        }
        slots_.push_back(static_cast<uint8_t*>(p));
        freeSlots_.push_back(k);
        cudaEvent_t ev = nullptr;
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            return failWith(QStringLiteral("CUDA のイベントを作れません（連番の GPU デコード）"));
        }
        slotRead_.push_back(ev);
    }
    for (int k = 0; k < split_.count; k++) {
        void* p = nullptr;
        if (cudaMalloc(&p, split_.bytes) != cudaSuccess) {
            cudaGetLastError();
            return failWith(QStringLiteral("GPU のメモリが足りません（画像の作業領域 %1 個目）").arg(k + 1));
        }
        scratch_.push_back(static_cast<uint8_t*>(p));
        freeScratch_.push_back(k);
    }
    gw_.resize(size_t(workers));
    for (GpuWorker& w : gw_) {
        gpuimg_decoder_options o;
        gpuimg_decoder_options_init(&o);
        o.device = device;
        if (gpuimg_decoder_create(&o, &w.dec) != GPUIMG_OK)
            return failWith(QStringLiteral("gpuimg のデコーダを作れません（%1）").arg(QString::fromUtf8(gpuimg_last_error_message())));
        const QByteArray layer = seq.layer.value_or(QString()).toUtf8();
        gpuimg_decoder_set_layer(w.dec, seq.layer ? layer.constData() : nullptr);
        if (cudaStreamCreateWithFlags(&w.stream, cudaStreamNonBlocking) != cudaSuccess) {
            cudaGetLastError();
            return failWith(QStringLiteral("CUDA のストリームを作れません（連番の GPU デコード）"));
        }
    }
    for (int k = 0; k < workers; k++) threads_.emplace_back(split_.gate > 0 ? &SeqPrefetch::workerSplit : &SeqPrefetch::workerGpu, this, k);
    return true;
}

void SeqPrefetch::close()
{
    {
        std::lock_guard<std::mutex> lock(mu_);
        stop_ = true;
    }
    workCv_.notify_all();
    doneCv_.notify_all();
    for (std::thread& t : threads_) if (t.joinable()) t.join();
    threads_.clear();
    std::lock_guard<std::mutex> lock(mu_);
    for (auto& [i, r] : results_) av_frame_free(&r.frame);
    results_.clear();
    queue_.clear();
    running_.clear();
    for (AVCodecContext*& c : ctxs_) {
        if (pool_) pool_->detach(c);
        avcodec_free_context(&c);
    }
    ctxs_.clear();
    // GPU の連番の片付け（作業スレッドは止まっているので、デコードは終わっている: 各スレッドが wait してから結果を出す）
    for (GpuWorker& w : gw_) {
        if (w.dec) gpuimg_decoder_destroy(w.dec);
        if (w.stream) cudaStreamDestroy(w.stream);
        freeHost(w);
    }
    gw_.clear();
    for (uint8_t* p : scratch_) cudaFree(p);
    scratch_.clear();
    freeScratch_.clear();
    want_.clear();
    near_.clear();
    for (uint8_t* p : slots_) cudaFree(p);        // GUI の変換が読んでいれば、終わるのを待ってから放される
    for (cudaEvent_t e : slotRead_) cudaEventDestroy(e);
    slotRead_.clear();
    slots_.clear();
    freeSlots_.clear();
}

// 結果を捨てる（コマを放す・コマ置き場を空きへ）
void SeqPrefetch::drop(Result& r)
{
    av_frame_free(&r.frame);
    if (r.slot >= 0) { freeSlots_.push_back(r.slot); r.slot = -1; workCv_.notify_all(); }
}

void SeqPrefetch::releaseSlot(int s)
{
    if (s < 0) return;
    {
        std::lock_guard<std::mutex> lock(mu_);
        freeSlots_.push_back(s);
    }
    workCv_.notify_all();
}

// 先読みの範囲を i から window コマへ（i が前回の 1 つ前なら後ろ向き）。範囲外の予約と結果は捨てる
void SeqPrefetch::schedule(int i, bool taken)
{
    // 向き: 前回の 1 つ前なら後ろ向き（逆再生）。同じコマ（受け取った直後の決め直し）は前回の向きのまま
    //   （以前は受け取った直後に前向きへ戻り、逆再生の先読みを毎回捨てていた）
    // 再生範囲の中にいれば、範囲の端で反対の端へ回り込む（繰り返し再生で、先頭のコマも先に読んでおく）
    const int lo = std::clamp(rangeFirst_, 0, seq_.frames() - 1);
    const int hi = std::clamp(rangeLast_, lo, seq_.frames() - 1);
    const bool backWrap = lastStep_ < 0 && i == hi && lastTaken_ == lo;   // 逆再生で先頭から終わりへ回り込んだ
    const int step = (i == lastTaken_) ? lastStep_ : (i == lastTaken_ - 1 || backWrap) ? -1 : 1;
    lastTaken_ = i;
    lastStep_  = step;
    const bool wrap = i >= lo && i <= hi;
    const int len = hi - lo + 1;
    std::vector<int> want;
    for (int k = 0; k < window_; k++) {
        int j = i + k * step;
        if (wrap) {
            if (k >= len) break;                              // 範囲より先読みの方が長い
            if (j > hi) j = lo + (j - hi - 1) % len;
            if (j < lo) j = hi - (lo - j - 1) % len;
        } else if (j < 0 || j >= seq_.frames()) {
            break;
        }
        want.push_back(j);
    }
    std::set<int> wantSet(want.begin(), want.end());
    if (split_.gate > 0) {
        // 2 段: GPU に置くのは近い gate コマだけ。範囲から外れたコマ置き場はすぐ返す（残すと、近いコマの置き場が無くなって止まる）
        near_.clear();
        for (int j : want)
            if (!(taken && j == i) && int(near_.size()) < split_.gate) near_.insert(j);
        want_ = std::move(wantSet);
        wantSet = near_;
    }
    for (auto it = results_.begin(); it != results_.end();) {
        // 2 段で読めなかった画像（置き場を持たない）は、範囲にいる間は覚えておく（捨てると何度も読み直す）
        const bool keep = split_.gate > 0 && it->second.slot < 0 ? want_.count(it->first) > 0 : wantSet.count(it->first) > 0;
        if (keep) { ++it; continue; }
        drop(it->second);
        it = results_.erase(it);
    }
    queue_.clear();
    // 作業中のものは数に入れる（終わったら結果に入る）。足りない分を近い順に予約
    const int room = window_ - int(results_.size()) - int(running_.size());
    int added = 0;
    for (int j : want) {
        if (results_.count(j) || running_.count(j)) continue;
        // 受け取ったばかりのコマは予約しない（以前はここで i を予約し直し、どのコマも 2 回デコードしていた。2026-12-20、
        //   30fps 指定で表示 30 枚 / 秒に作業スレッドが 61 枚 / 秒デコードしていた）
        if (taken && j == i) continue;
        if (added >= std::max(1, room) && j != i) break;
        queue_.push_back(j);
        added++;
    }
    workCv_.notify_all();
}

void SeqPrefetch::setRange(int first, int last)
{
    std::lock_guard<std::mutex> lock(mu_);
    rangeFirst_ = first;
    rangeLast_  = last;
}

SeqPrefetch::Got SeqPrefetch::take(int i, AVFrame* out, int* slot, QString* why, const std::atomic<bool>& stop)
{
    std::unique_lock<std::mutex> lock(mu_);
    if (stop_ || threads_.empty()) return Got::Stopped;
    schedule(i);
    for (;;) {
        auto it = results_.find(i);
        if (it != results_.end()) {
            Result r = std::move(it->second);
            results_.erase(it);
            schedule(i, true);   // 空いた分を予約し直す（次のコマへ）
            if (r.slot >= 0) {                       // GPU の連番: コマ置き場の番号を渡す（受け取った側が releaseSlot）
                if (slot) *slot = r.slot;
                else { freeSlots_.push_back(r.slot); workCv_.notify_all(); }
                return Got::Frame;
            }
            if (!r.frame) {
                if (why) *why = r.why;
                return r.fatal ? Got::Fatal : Got::Skip;
            }
            av_frame_unref(out);
            av_frame_move_ref(out, r.frame);
            av_frame_free(&r.frame);
            return Got::Frame;
        }
        if (stop_ || stop.load()) return Got::Stopped;
        // 予約から外れていたら入れ直す（範囲の外に出た後で戻ってきた等）
        if (!running_.count(i) && std::find(queue_.begin(), queue_.end(), i) == queue_.end()) {
            queue_.push_front(i);
            workCv_.notify_one();
        }
        doneCv_.wait_for(lock, std::chrono::milliseconds(50));   // stop を見るために時々起きる
    }
}

void SeqPrefetch::bindWorker(int k) const
{
    if (coreSplit_ < 0) return;
    bindCurrentThread(k < coreSplit_ ? CoreKind::P : CoreKind::E);
}

void SeqPrefetch::worker(AVCodecContext* ctx, int k)
{
    bindWorker(k);   // スライス並列の FFmpeg のスレッドは割り当てない（PNG などはスライス並列を使わない）
    for (;;) {
        int i;
        {
            std::unique_lock<std::mutex> lock(mu_);
            workCv_.wait(lock, [&] { return stop_ || !queue_.empty(); });
            if (stop_) return;
            i = queue_.front();
            queue_.pop_front();
            running_.insert(i);
        }
        Result r = decode_one(ctx, i);
        {
            std::lock_guard<std::mutex> lock(mu_);
            running_.erase(i);
            if (stop_ || results_.count(i)) drop(r);
            else results_[i] = std::move(r);
        }
        doneCv_.notify_all();
    }
}

// 画像 1 枚を読んでデコードする（作業スレッド）
SeqPrefetch::Result SeqPrefetch::decode_one(AVCodecContext* ctx, int i)
{
    Result r;
    const QString path = seq_.pathForFrame(i);
    QFile f(path);
    const qint64 size = f.open(QIODevice::ReadOnly) ? f.size() : -1;
    AVPacket* pkt = av_packet_alloc();
    if (!pkt || size <= 0 || size > INT_MAX - AV_INPUT_BUFFER_PADDING_SIZE || av_new_packet(pkt, int(size)) < 0
        || f.read(reinterpret_cast<char*>(pkt->data), size) != size) {
        av_packet_free(&pkt);
        r.fatal = true;   // 開いた後に消された・読めなくなった。続けても同じなので止める
        r.why = QStringLiteral("連番の画像を読み込めません（%1）").arg(QFileInfo(path).fileName());
        return r;
    }
    pkt->pts = pkt->dts = i;
    pkt->duration = 1;
    pkt->flags |= AV_PKT_FLAG_KEY;

    AVFrame* fr = av_frame_alloc();
    int ret = avcodec_send_packet(ctx, pkt);
    if (ret >= 0) {
        ret = avcodec_receive_frame(ctx, fr);
        if (ret == AVERROR(EAGAIN)) {   // 出し渋るデコーダ: 吐き出させてから戻す
            avcodec_send_packet(ctx, nullptr);
            ret = avcodec_receive_frame(ctx, fr);
            avcodec_flush_buffers(ctx);
        }
    }
    av_packet_free(&pkt);
    if (ret < 0) {
        av_frame_free(&fr);
        avcodec_flush_buffers(ctx);
        char e[AV_ERROR_MAX_STRING_SIZE] = {};
        av_strerror(ret, e, sizeof(e));
        r.why = QStringLiteral("連番の画像をデコードできません（%1: %2）").arg(QFileInfo(path).fileName()).arg(QString::fromUtf8(e));
        return r;
    }
    fr->pts = fr->best_effort_timestamp = i;
    r.frame = fr;
    return r;
}

// ==============================================================
// GPU の連番（openGpu）
// ==============================================================
void SeqPrefetch::workerGpu(int k)
{
    bindWorker(k);
    cudaSetDevice(device_);   // このスレッドの CUDA の既定の GPU（gpuimg は出力のメモリの GPU で動くが、ページ固定メモリの確保などのため）
    GpuWorker& w = gw_[size_t(k)];
    for (;;) {
        int i, slot;
        {
            std::unique_lock<std::mutex> lock(mu_);
            // 予約と空いたコマ置き場の両方がそろうまで待つ
            workCv_.wait(lock, [&] { return stop_ || (!queue_.empty() && !freeSlots_.empty()); });
            if (stop_) return;
            i = queue_.front();
            queue_.pop_front();
            slot = freeSlots_.back();
            freeSlots_.pop_back();
            running_.insert(i);
        }
        Result r = decode_one_gpu(w, i, slot);
        if (r.slot < 0) releaseSlot(slot);   // 飛ばす画像: コマ置き場はすぐ返す
        {
            std::lock_guard<std::mutex> lock(mu_);
            running_.erase(i);
            if (stop_ || results_.count(i)) drop(r);
            else results_[i] = std::move(r);
        }
        doneCv_.notify_all();
    }
}

// 2 段の作業スレッド: 展開（CPU）→ 近いコマになり、コマ置き場と作業領域が空くのを待つ → GPU の分。
//   止まらないこと: コマ置き場は near_（gate コマ）＋ 受け取り中 1 ＋ 送って持っている分だけあり、near_ から外れた結果は捨てるので、
//   near_ のコマの置き場は必ず空く。展開したまま待っているコマより近いコマが残っていれば、待つのをやめてそちらを先にする
void SeqPrefetch::workerSplit(int k)
{
    bindWorker(k);
    cudaSetDevice(device_);
    GpuWorker& w = gw_[size_t(k)];
    for (;;) {
        int i;
        {
            std::unique_lock<std::mutex> lock(mu_);
            // 最初の 1 枚ができるまでは 2 本だけ: ページ固定メモリの確保は 1 つずつしか進まず、全部で始めると 1 枚目が遅れる
            workCv_.wait(lock, [&] { return stop_ || (!queue_.empty() && (k < 2 || warmed_)); });
            if (stop_) return;
            i = queue_.front();
            queue_.pop_front();
            running_.insert(i);
        }
        Result r;
        size_t size = 0;
        bool ok = load_file(w, i, &size, r);
        if (ok) {
            const gpuimg_status hs = gpuimg_decode_host(w.dec, w.host, size, nullptr);
            if (hs == GPUIMG_ERROR_OUT_OF_MEMORY && retire(w, i)) return;   // ホストのメモリが足りない: ほかの作業スレッドに任せて抜ける
            if (hs != GPUIMG_OK) {
                r.why = gpuError(i);
                r.fatal = hs == GPUIMG_ERROR_OUT_OF_MEMORY;   // 最後の 1 本でも足りない: 飛ばし続けずに知らせて止める
                ok = false;
            }
        }
        int slot = -1, scratch = -1;
        if (ok) {
            std::unique_lock<std::mutex> lock(mu_);
            const auto isNear = [&](int j) { return near_.count(j) > 0; };
            const auto canRun = [&] { return isNear(i) && !freeSlots_.empty() && !freeScratch_.empty(); };
            workCv_.wait(lock, [&] {
                return stop_ || canRun() || !want_.count(i) || (!isNear(i) && !queue_.empty() && isNear(queue_.front()));
            });
            if (stop_ || !canRun()) {   // 範囲の外になった・もっと近いコマが先: 展開した分は捨てる
                running_.erase(i);
                if (stop_) return;
                if (want_.count(i) && std::find(queue_.begin(), queue_.end(), i) == queue_.end()) queue_.push_back(i);
                continue;
            }
            slot = freeSlots_.back();       freeSlots_.pop_back();
            scratch = freeScratch_.back();  freeScratch_.pop_back();
        }
        if (ok) {
            gpuimg_decode_params p;
            gpuimg_decode_params_init(&p);
            p.cuda_stream = w.stream;
            waitSlotRead(w, slot);
            gpuimg_status st = gpuimg_decode_device(w.dec, scratch_[size_t(scratch)], split_.bytes, slots_[size_t(slot)], slotPitch_, &p);
            if (st == GPUIMG_OK) st = gpuimg_decoder_wait(w.dec);
            else cudaStreamSynchronize(w.stream);   // 途中まで積んだ仕事が作業領域を使い終えてから返す
            if (st == GPUIMG_OK) r.slot = slot;
            else r.why = gpuError(i);
        }
        {
            std::lock_guard<std::mutex> lock(mu_);
            running_.erase(i);
            warmed_ = true;
            if (scratch >= 0) freeScratch_.push_back(scratch);
            if (slot >= 0 && r.slot < 0) freeSlots_.push_back(slot);
            if (stop_ || results_.count(i) || (r.slot >= 0 && !near_.count(i))) drop(r);
            else results_[i] = std::move(r);
        }
        workCv_.notify_all();
        doneCv_.notify_all();
    }
}

// 作業スレッドを 1 本減らす（ページ固定メモリを取れなかったとき）。コマ i は予約へ戻す。最後の 1 本なら false（抜けない）。
//   減らさないと、そのスレッドが取ったコマが毎回「読めない画像」として飛ばされる
bool SeqPrefetch::retire(GpuWorker& w, int i)
{
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (alive_ <= 1) return false;
        alive_--;
        running_.erase(i);
        if (std::find(queue_.begin(), queue_.end(), i) == queue_.end()) queue_.push_front(i);
        warmed_ = true;   // 残りを始める（始めの 2 本が両方抜けても止まらないように）
        qWarning().noquote() << QString("[seq] ホストのメモリが足りないので、作業スレッドを %1 本に減らす").arg(alive_);
    }
    gpuimg_decoder_release_buffers(w.dec);
    freeHost(w);
    workCv_.notify_all();
    return true;
}

void SeqPrefetch::waitSlotRead(GpuWorker& w, int slot)
{
    if (cudaStreamWaitEvent(w.stream, slotRead_[size_t(slot)], 0) == cudaSuccess) return;
    cudaGetLastError();
    cudaEventSynchronize(slotRead_[size_t(slot)]);   // 待ちを積めない: CPU で待つ
    cudaGetLastError();
}

void SeqPrefetch::freeHost(GpuWorker& w)
{
    if (split_.gate > 0) std::free(w.host);
    else if (w.host) cudaFreeHost(w.host);
    w.host = nullptr;
    w.hostCap = 0;
}

QString SeqPrefetch::gpuError(int i) const
{
    return QStringLiteral("%3を GPU でデコードできません（%1: %2）").arg(QFileInfo(seq_.pathForFrame(i)).fileName())
        .arg(QString::fromUtf8(gpuimg_last_error_message())).arg(seq_.still() ? QStringLiteral("画像") : QStringLiteral("連番の画像"));
}

// 画像 1 枚を読んで GPU でデコードする（作業スレッド）。戻ったときデコードは終わっている（wait 済み）
SeqPrefetch::Result SeqPrefetch::decode_one_gpu(GpuWorker& w, int i, int slot)
{
    Result r;
    size_t size = 0;
    if (!load_file(w, i, &size, r)) return r;
    gpuimg_decode_params p;
    gpuimg_decode_params_init(&p);
    p.cuda_stream = w.stream;
    waitSlotRead(w, slot);
    if (w.partial && cudaMemsetAsync(slots_[size_t(slot)], 0, slotBytes_, w.stream) != cudaSuccess) cudaGetLastError();
    gpuimg_status s = gpuimg_decode(w.dec, w.host, size, slots_[size_t(slot)] + w.offset, slotPitch_, &p, nullptr);
    if (s == GPUIMG_OK) s = gpuimg_decoder_wait(w.dec);
    if (s != GPUIMG_OK) {
        r.why = gpuError(i);
        return r;
    }
    if (seq_.still()) {   // もう使わない作業領域を返す（GPU に約 1 コマ、ページ固定のホストメモリに約 1 コマ ＋ ファイル）
        gpuimg_decoder_release_buffers(w.dec);
        freeHost(w);
    }
    r.slot = slot;
    return r;
}

bool SeqPrefetch::load_file(GpuWorker& w, int i, size_t* bytes, Result& r)
{
    const QString path = seq_.pathForFrame(i);
    const QString name = QFileInfo(path).fileName();
    const QString what = seq_.still() ? QStringLiteral("画像") : QStringLiteral("連番の画像");
    QFile f(path);
    const qint64 size = f.open(QIODevice::ReadOnly) ? f.size() : -1;
    if (size > 0 && size_t(size) > w.hostCap) {   // ファイルを読むページ固定メモリ（足りなければ取り直す。少し余裕を持つ）
        freeHost(w);
        const size_t cap = seq_.still() ? size_t(size) : size_t(size) + size_t(size) / 4;
        void* p = nullptr;
        if (split_.gate > 0) {   // 展開は CPU なので普通のメモリでよい（ページ固定は確保が遅い）
            w.host = static_cast<uint8_t*>(std::malloc(cap));
            w.hostCap = w.host ? cap : 0;
        } else if (cudaHostAlloc(&p, cap, cudaHostAllocDefault) == cudaSuccess) { w.host = static_cast<uint8_t*>(p); w.hostCap = cap; }
        else cudaGetLastError();
    }
    if (size <= 0 || !w.host || f.read(reinterpret_cast<char*>(w.host), size) != size) {
        r.fatal = true;   // 開いた後に消された・読めなくなった。続けても同じなので止める
        r.why = QStringLiteral("連番の画像を読み込めません（%1）").arg(name);
        return false;
    }
    // 中身を確かめてから（大きさ・形式が最初の画像と違うとコマ置き場からはみ出す）
    gpuimg_decode_info info{};
    info.struct_size = sizeof(info);
    const QByteArray layer = seq_.layer.value_or(QString()).toUtf8();
    const gpuimg_status ps = gpuimg_probe_layer(w.host, size_t(size), seq_.layer ? layer.constData() : nullptr, &info, nullptr);
    if (ps != GPUIMG_OK || !info.gpu_supported) {
        r.why = QStringLiteral("%3を GPU でデコードできません（%1: %2）").arg(name)
                    .arg(ps != GPUIMG_OK ? QString::fromUtf8(gpuimg_last_error_message()) : QString::fromUtf8(info.reason)).arg(what);
        return false;
    }
    // EXR: データのある範囲は画像の一部だけのことがあり、コマごとに変わる（表示の範囲の中の位置へ書く）
    w.offset  = 0;
    w.partial = false;
    if (const std::vector<ImageLayer> ls = imageLayers(w.host, size_t(size)); !ls.empty()) {
        const int k = pickLayer(ls, seq_.layer, true);
        if (k < 0) {
            r.why = QStringLiteral("%1 はデータが画像の外にはみ出しているので読めません").arg(name);
            return false;
        }
        const ImageLayer& l = ls[size_t(k)];
        w.partial   = !l.full();
        w.offset    = size_t(l.y) * slotPitch_ + size_t(l.x) * size_t(info.bytes_per_pixel);
        info.width  = l.width;
        info.height = l.height;
    }
    if (info.width != width_ || info.height != height_ || int(info.layout) != layout_ || int(info.sample) != sample_) {
        r.why = QStringLiteral("連番の画像の大きさか形式が最初の画像と違います（%1: %2x%3）").arg(name).arg(info.width).arg(info.height);
        return false;
    }
    *bytes = size_t(size);
    return true;
}
