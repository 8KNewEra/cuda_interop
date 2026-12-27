// VideoEngine のうち、波形モニター（docs/IMG_PROCESS_CORE.md 9.2。線を描くのは waveformitem.cpp）
#include "src/qmlui/engine/videoengine.h"
#include "cuda_kernels/waveform.h"
#include "src/main/apicheck.h"   // CUDA_OK

#include <algorithm>
#include <cstring>

// ヒストグラムと波形。片方を休むコマの組には、その最後の通し番号を付ける（パネルは前のコマのものを出したまま）
void VideoEngine::scopesToBack()
{
    const bool hist = g_AppSettings.histgram_flag, wave = waveWanted() >= 0;
    const bool share = playing_ && hist && wave && waveSkipFor(displaySize().height()) > 1;
    // 交互にするのは両方の結果がそろってから（出した直後・ファイルを開いた直後の 1 コマは両方）
    scopeTurn_ = !share || !scopeBoth_ ? ScopeTurn::Both : scopeTurn_ == ScopeTurn::Hist ? ScopeTurn::Wave : ScopeTurn::Hist;
    scopeBoth_ = hist && wave;

    back_.histSeq = 0;
    if (scopeTurn_ == ScopeTurn::Wave) back_.histSeq = histSeq_;
    else if (hist) histogramToBack();
    if (scopeTurn_ == ScopeTurn::Hist) back_.waveSeq = waveSeq_;
    else waveformToBack();
}

// 全解像度の処理後 → 線の画像 → 読み出しの輪の次の枠へ。裏の組には通し番号だけ付ける（読み出しは待たない）
bool VideoEngine::waveformToBack()
{
    back_.waveSeq = 0;
    waveRendered_ = waveWanted();
    if (waveRendered_ < 0 || !frames_.valid()) return false;
    constexpr size_t kBytes = size_t(kWaveW) * kWaveH * sizeof(unsigned int);
    if (!d_wave_ && !CUDA_OK(cudaMalloc(&d_wave_, kBytes))) { d_wave_ = nullptr; return false; }
    WaveRead& r = waveReads_[(waveSeq_ + 1) % kHistReads];
    if (!r.host && !CUDA_OK(cudaHostAlloc(reinterpret_cast<void**>(&r.host), kBytes, cudaHostAllocDefault))) { r.host = nullptr; return false; }
    if (!r.done && !CUDA_OK(cudaEventCreateWithFlags(&r.done, cudaEventDisableTiming))) { r.done = nullptr; return false; }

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
    // 高さが 4320 を超える動画の再生中は、帯を飛ばして読む（1 コマごとに読む帯を替える）。止まっているときは全部
    waveSkip_ = playing_ ? waveSkipFor(displaySize().height()) : 1;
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

// 表のコマまでのうち、読み出しが終わった一番新しいもの（待たない。frontHistogram と同じ）
bool VideoEngine::frontWaveform(QImage& img, quint64& key)
{
    if (!front_.valid || front_.waveSeq == 0) return false;
    const WaveRead* best = nullptr;
    for (const WaveRead& r : waveReads_) {
        if (r.seq == 0 || r.seq > front_.waveSeq || r.seq <= shownWaveKey_) continue;
        if (best && r.seq < best->seq) continue;
        if (cudaEventQuery(r.done) != cudaSuccess) continue;
        best = &r;
    }
    if (best) {
        img = QImage(kWaveW, kWaveH, QImage::Format_RGBA8888_Premultiplied);   // 枠は使い回されるので写す
        if (img.isNull()) return false;
        std::memcpy(img.bits(), best->host, size_t(kWaveW) * kWaveH * sizeof(unsigned int));
        shownWaveKey_ = best->seq;
    }
    key = shownWaveKey_;
    return shownWaveKey_ != 0;
}

// 破棄（CUDA の仕事を終えてから呼ぶ）
void VideoEngine::releaseWaveform()
{
    if (d_wave_) { cudaFree(d_wave_); d_wave_ = nullptr; }
    for (WaveRead& r : waveReads_) {
        if (r.done) cudaEventDestroy(r.done);
        if (r.host) cudaFreeHost(r.host);
        r = WaveRead{};
    }
}
