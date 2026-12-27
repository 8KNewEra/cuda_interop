// ==============================================================
// VideoEngine のうち、ヒストグラムと波形モニター（docs/IMG_PROCESS_CORE.md 9）
//   全解像度の処理後から集計 → 読み出しの輪（ピン留めメモリ）→ 表のコマのものを item が描く。すべて GUI スレッド
// ==============================================================
#include "src/qmlui/engine/videoengine.h"
#include "cuda_kernels/waveform.h"
#include "src/main/apicheck.h"   // CUDA_OK

#include <QVariantList>
#include <algorithm>
#include <cmath>
#include <cstring>

// ---- 読み出しの輪 ----

// 枠を初めて使うときに作る
bool VideoEngine::prepareRead(HostRead& r, size_t bytes)
{
    if (!r.host && !CUDA_OK(cudaHostAlloc(reinterpret_cast<void**>(&r.host), bytes, cudaHostAllocDefault))) { r.host = nullptr; return false; }
    if (!r.done && !CUDA_OK(cudaEventCreateWithFlags(&r.done, cudaEventDisableTiming))) { r.done = nullptr; return false; }
    return true;
}

// 表のコマ（upTo）までのうち、読み出しが終わった一番新しいもの（待たない）。もう出したもの（shown）より新しくなければ nullptr
const VideoEngine::HostRead* VideoEngine::newestRead(const HostRead (&reads)[kHostReads], quint64 upTo, quint64 shown)
{
    const HostRead* best = nullptr;
    for (const HostRead& r : reads) {
        if (r.seq == 0 || r.seq > upTo || r.seq <= shown) continue;
        if (best && r.seq < best->seq) continue;
        if (cudaEventQuery(r.done) != cudaSuccess) continue;
        best = &r;
    }
    return best;
}

// 前のファイルの結果を捨てる（読み出しが終わっていない最初のコマの代わりに、前のファイルのものを出さない）
void VideoEngine::resetScopes()
{
    for (HostRead& r : histReads_) r.seq = 0;
    for (HostRead& r : waveReads_) r.seq = 0;
    shownHist_.clear();
    shownHistBins_ = 0;
    shownHistKey_ = shownWaveKey_ = 0;
    scopeBoth_ = false;
    hist_valid_ = false;
    h_hist_stats = HistStats{};
    hist_labels_.clear();
}

// 破棄（CUDA の仕事を終えてから呼ぶ）
void VideoEngine::releaseScopes()
{
    if (d_hist_) { cudaFree(d_hist_); d_hist_ = nullptr; }
    if (d_wave_) { cudaFree(d_wave_); d_wave_ = nullptr; }
    for (HostRead* reads : { histReads_, waveReads_ }) {
        for (int i = 0; i < kHostReads; ++i) {
            if (reads[i].done) cudaEventDestroy(reads[i].done);
            if (reads[i].host) cudaFreeHost(reads[i].host);
            reads[i] = HostRead{};
        }
    }
}

// ヒストグラムと波形。片方を休むコマの組には、その最後の通し番号を付ける（パネルは前のコマのものを出したまま）
void VideoEngine::scopesToBack()
{
    const bool hist = g_AppSettings.histgram_flag, wave = waveWanted() >= 0;
    const bool share = playing_ && hist && wave && waveSkipFor(displaySizeFor(turn_).height()) > 1;
    // 交互にするのは両方の結果がそろってから（出した直後・ファイルを開いた直後の 1 コマは両方）
    scopeTurn_ = !share || !scopeBoth_ ? ScopeTurn::Both
               : scopeTurn_ == ScopeTurn::Hist ? ScopeTurn::Wave : ScopeTurn::Hist;

    back_.histSeq = 0;
    if (scopeTurn_ == ScopeTurn::Wave) back_.histSeq = histSeq_;
    else if (hist) histogramToBack();
    if (scopeTurn_ == ScopeTurn::Hist) back_.waveSeq = waveSeq_;
    else waveformToBack();
    scopeBoth_ = back_.histSeq != 0 && back_.waveSeq != 0;   // 積めなかったほうがあれば、次のコマは両方やり直す
}

// ---- ヒストグラム（histogram_8bit.cu / histogram_10bit.cu）----

// 集計 → 読み出しの輪の次の枠へ読み出し → 読み出しの終わりの印。裏の組には通し番号だけ付ける。
//   統計は表に入って読み出しが終わってから（frontHistogram）
bool VideoEngine::histogramToBack()
{
    if (!d_hist_ || !frames_.valid()) return false;
    HostRead& hr = histReads_[(histSeq_ + 1) % kHostReads];
    if (!prepareRead(hr, size_t(HIST10_BINS) * 3 * sizeof(unsigned int))) return false;
    const int nb = rgba16_ ? HIST10_BINS : 256;
    // 計測（CSV の hist_gpu_ms）: 集計の前後のイベント（CSV を取っていて、upload したコマだけ）
    HostStamp* hs = (presentLog_ && curUploadSeq_ > 0) ? &hostStamps_[curUploadSeq_ % kHostStamps] : nullptr;
    if (hs) {
        for (cudaEvent_t& e : hs->histEv)
            if (!e && !CUDA_OK(cudaEventCreate(&e))) e = nullptr;
        if (hs->histEv[0] && hs->histEv[1]) CUDA_OK(cudaEventRecord(hs->histEv[0], interop_stream));
        else hs = nullptr;
    }
    perf_.histCudaBegin(interop_stream);
    bool ok = CUDA_OK(cudaMemsetAsync(d_hist_, 0, rgba16_ ? sizeof(HistData10) : sizeof(HistData), interop_stream));
    ok = ok && (hdr_    ? CUDA_IMG_Proc->calc_histgram_rgba16f(static_cast<HistData10*>(d_hist_), procPlane().tex, width_, height_, hdrProcPeak(), scenePeaks(),
                                                                  grade(), hdrLook(), interop_stream)
              : rgba16_ ? CUDA_IMG_Proc->calc_histgram_rgba16(static_cast<HistData10*>(d_hist_), procPlane().tex, width_, height_, interop_stream)
                        : CUDA_IMG_Proc->calc_histgram(static_cast<HistData*>(d_hist_), procPlane().tex, width_, height_, interop_stream));
    perf_.histCudaEnd(interop_stream);
    if (hs && ok) {
        CUDA_OK(cudaEventRecord(hs->histEv[1], interop_stream));
        hs->histTimed = true;
    }
    // HistData / HistData10 の先頭は R → G → B の順に nb 段ずつ。この枠を前に使ったコマの結果は上書きする
    //   （8 コマ前のもの。表示に使うのは読み出しが終わった一番新しいもの）
    ok = ok && CUDA_OK(cudaMemcpyAsync(hr.host, d_hist_, size_t(nb) * 3 * sizeof(unsigned int), cudaMemcpyDeviceToHost, interop_stream))
            && CUDA_OK(cudaEventRecord(hr.done, interop_stream));
    if (!ok) { hr.seq = 0; return false; }
    hr.seq  = ++histSeq_;
    hr.bins = nb;
    back_.histSeq = hr.seq;
    return true;
}

bool VideoEngine::frontHistogram(const unsigned int*& bins, int& nb, quint64& key)
{
    if (!front_.valid || front_.histSeq == 0) return false;   // OFF・コマが無い
    if (const HostRead* best = newestRead(histReads_, front_.histSeq, shownHistKey_)) {   // 新しければ写して統計を作る
        shownHist_.assign(best->host, best->host + size_t(best->bins) * 3);
        shownHistBins_ = best->bins;
        shownHistKey_  = best->seq;
        updateHistStats(shownHist_.data(), shownHistBins_);
    }
    if (shownHistKey_ == 0 || shownHist_.empty()) return false;   // まだ 1 コマも読み出せていない
    bins = shownHist_.data();
    nb   = shownHistBins_;
    key  = shownHistKey_;
    return true;
}

// 表のコマの統計（最小・最大・平均・縦軸の最大と目盛り）。描画の sync の中なので、QML への知らせは後で
void VideoEngine::updateHistStats(const unsigned int* bins, int nb)
{
    HistStats out{};
    int mins[3], maxs[3];
    double avgs[3];
    unsigned int peak = 0;
    for (int ch = 0; ch < 3; ch++) {
        const unsigned int* hc = bins + size_t(ch) * nb;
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
    num_bins     = nb;
    hist_labels_ = make_nice_y_labels(out.max_y_axis);
    hist_valid_  = out.max_y_axis > 0 && hist_labels_.size() >= 3;
    QMetaObject::invokeMethod(this, [this] { emit histogramChanged(); }, Qt::QueuedConnection);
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

// 切りのよい Y 軸ラベル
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

// ---- 波形モニター（docs/IMG_PROCESS_CORE.md 9.2。線を貼るのは waveformitem.cpp）----

// 全解像度の処理後 → 線の画像 → 読み出しの輪の次の枠へ。裏の組には通し番号だけ付ける（読み出しは待たない）
bool VideoEngine::waveformToBack()
{
    back_.waveSeq = 0;
    waveRendered_ = waveWanted();
    // 高さが 4320 を超える動画の再生中は、帯を飛ばして読む（1 コマごとに読む帯を替える）。止まっているときは全部。
    //   積めなくても先に決めておく（rerenderNeeded が、止まっている間ずっと描き直しを求めないように）
    waveSkip_ = playing_ ? waveSkipFor(displaySizeFor(turn_).height()) : 1;
    if (waveRendered_ < 0 || !frames_.valid()) return false;
    constexpr size_t kBytes = size_t(kWaveW) * kWaveH * sizeof(unsigned int);
    if (!d_wave_ && !CUDA_OK(cudaMalloc(&d_wave_, kBytes))) { d_wave_ = nullptr; return false; }
    HostRead& r = waveReads_[(waveSeq_ + 1) % kHostReads];
    if (!prepareRead(r, kBytes)) return false;

    WaveArgs a = {};
    a.tex  = procPlane().tex;
    a.srcW = width_;
    a.srcH = height_;
    a.turn = turn_;
    a.mode = waveRendered_;
    const int prim = VideoInfo.color.sdrPrim;
    a.kr = prim == HDR_PRIM_BT2020 ? 0.2627f : prim == HDR_PRIM_P3 ? 0.2290f : 0.2126f;
    a.kb = prim == HDR_PRIM_BT2020 ? 0.0593f : prim == HDR_PRIM_P3 ? 0.0793f : 0.0722f;
    a.step = std::max(2.0f, float(kWaveH - 1) / (VideoInfo.bitdepth <= 8 ? 219.0f : 876.0f));   // 2 = 平らな色の線が、縮めて貼っても薄れない太さ
    a.skip  = waveSkip_;
    a.phase = int(waveSeq_ % quint64(waveSkip_));
    a.out   = d_wave_;

    perf_.waveCudaBegin(interop_stream);
    bool ok = CUDA_IMG_Proc->waveform(a, rgba16_, hdr_, grade(), interop_stream);
    perf_.waveCudaEnd(interop_stream);
    ok = ok && CUDA_OK(cudaMemcpyAsync(r.host, d_wave_, kBytes, cudaMemcpyDeviceToHost, interop_stream))
            && CUDA_OK(cudaEventRecord(r.done, interop_stream));
    if (!ok) { r.seq = 0; return false; }
    r.seq = ++waveSeq_;
    back_.waveSeq = r.seq;
    return true;
}

bool VideoEngine::frontWaveform(QImage& img, quint64& key)
{
    if (!front_.valid || front_.waveSeq == 0) return false;
    if (const HostRead* best = newestRead(waveReads_, front_.waveSeq, shownWaveKey_)) {
        img = QImage(kWaveW, kWaveH, QImage::Format_RGBA8888_Premultiplied);   // 枠は使い回されるので写す
        if (img.isNull()) return false;
        std::memcpy(img.bits(), best->host, size_t(kWaveW) * kWaveH * sizeof(unsigned int));
        shownWaveKey_ = best->seq;
    }
    key = shownWaveKey_;
    return shownWaveKey_ != 0;
}
