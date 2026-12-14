#include "src/videoprocess/tilesplitproc.h"
#include "src/main/apicheck.h"
#include "src/main/vrampolicy.h"
#include "src/main/gpuspan.h"
#include "cuda_kernels/tiles_10bit.h"

#include <QDebug>
#include <algorithm>

// cuda_kernels/xfer_compress.cu
extern "C" cudaError_t xfer_rgb_pack(const uint8_t* src, size_t pitch, int w, int h, int bps, int mode,
                                     uint8_t* dst, cudaStream_t st);
extern "C" cudaError_t xfer_rgb_unpack(const uint8_t* src, int w, int h, int bps, procgpu::Image out, int ox, int oy,
                                       cudaStream_t st);

namespace {
constexpr int kHaloMax = CUDA_ImageProcess::kMaxProcHalo;
}

// engine の変換ストリームで: 各 GPU の取り込み先を解凍して（展開先は GPU ごとに 1 面）、タイルの位置へ戻す
bool SplitResult::unpack(const procgpu::Image& out, cudaStream_t st) const
{
    bool ok = true;
    for (const Part& p : parts) {
        if (!p.codec || !p.codec->expand(ring, st)) { ok = false; continue; }
        for (size_t k = 0; k < p.tiles.size(); ++k) {
            const int q = p.tiles[k];
            ok = xfer_rgb_unpack(p.codec->packedPlane(int(k)), tileW, tileH, bps, out,
                                 (q % cols) * tileW, (q / cols) * tileH, st) == cudaSuccess && ok;
        }
    }
    return ok;
}

TileSplitProc::Rect TileSplitProc::tileRect(int q) const
{
    Rect r;
    r.x0 = (q % l_.cols) * l_.tileW;
    r.y0 = (q / l_.cols) * l_.tileH;
    r.x1 = r.x0 + l_.tileW;
    r.y1 = r.y0 + l_.tileH;
    return r;
}

TileSplitProc::Rect TileSplitProc::workRect(int q, int halo) const
{
    const Rect t = tileRect(q);
    Rect r;
    r.x0 = std::max(0, t.x0 - halo);
    r.y0 = std::max(0, t.y0 - halo);
    r.x1 = std::min(W_, t.x1 + halo);
    r.y1 = std::min(H_, t.y1 + halo);
    return r;
}

bool TileSplitProc::alloc(Buf& b, int dev, int w, int h)
{
    if (!CUDA_OK(cudaSetDevice(dev))) return false;
    if (!CUDA_OK(cudaMallocPitch(&b.ptr, &b.pitch, size_t(w) * bpp_, size_t(h)))) { b = Buf{}; return false; }
    return true;
}

// 同じ GPU の中の 2D コピー（作業画像どうし）。s は current の GPU のストリーム
bool TileSplitProc::copy2D(const Buf& dst, int dx, int dy, const Buf& src, int sx, int sy, int w, int h, cudaStream_t s) const
{
    if (w <= 0 || h <= 0) return true;
    char*       d  = static_cast<char*>(dst.ptr) + size_t(dy) * dst.pitch + size_t(dx) * bpp_;
    const char* sp = static_cast<const char*>(src.ptr) + size_t(sy) * src.pitch + size_t(sx) * bpp_;
    return CUDA_OK(cudaMemcpy2DAsync(d, dst.pitch, sp, src.pitch, size_t(w) * bpp_, size_t(h), cudaMemcpyDeviceToDevice, s));
}

bool TileSplitProc::init(const Layout& l)
{
    release();
    l_ = l;
    bpp_ = l.rgba16 ? 8 : 4;
    const int rows = (l.count + l.cols - 1) / l.cols;
    W_ = l.cols * l.tileW;
    H_ = rows * l.tileH;
    for (int q = 0; q < l.count; ++q) gpus_[l.gpu[q]].tiles.push_back(q);

    // ---- VRAM の見積もり（確保の前。足りなければ使わない: vrampolicy.h）----
    //   GPU ごと: 作業画像（タイルごと）＋ 出力 1 ＋ 処理パスの間 2 ＋ 送る側（2 組 ×（並べた面 ＋ 圧縮後の最大））
    //   表示用 GPU: さらに各 GPU からの受け取り（取り込み先 段数 ×（圧縮後の最大）＋ 展開先 1 面）
    const double work = double(l.tileW + 2 * kHaloMax) * double(l.tileH + 2 * kHaloMax) * bpp_;
    const double rgbTile = double(l.tileW) * l.tileH * 3 * (bpp_ / 4);   // 並べた 3 面（1 本）
    double recvAll = 0;
    for (auto& [g, G] : gpus_) recvAll += rgbTile * G.tiles.size() * (l.ringSlots + 1);
    std::map<int, size_t> haloSendB, haloRecvB;   // 縁の受け渡し（別の GPU の隣の分。数 MB）
    haloPlan(kHaloMax, &haloSendB, &haloRecvB);
    for (auto& [g, G] : gpus_) {
        double need = work * (double(G.tiles.size()) + 3) + 4 * rgbTile * G.tiles.size()
                    + double(haloSendB[g]) + double(haloRecvB[g]);
        if (g == l.displayDev) need += recvAll;
        size_t freeB = 0, totalB = 0;
        if (!CUDA_OK(cudaSetDevice(g)) || !CUDA_OK(cudaMemGetInfo(&freeB, &totalB))) { error_ = "VRAM を測れません"; return false; }
        if (need + vramKeepBytes(totalB) > double(freeB)) {
            error_ = QString("GPU%1 の VRAM が足りません（必要 %2 GB／空き %3 GB。1 割は残す）")
                         .arg(g).arg(need / 1e9, 0, 'f', 2).arg(freeB / 1e9, 0, 'f', 2);
            CUDA_OK(cudaSetDevice(l.displayDev));
            return false;
        }
    }

    // ---- 確保 ----
    bool ok = true;
    work_.resize(l.count);
    for (int q = 0; q < l.count && ok; ++q)
        ok = alloc(work_[q], l.gpu[q], l.tileW + 2 * kHaloMax, l.tileH + 2 * kHaloMax);
    for (auto& [g, G] : gpus_) {
        if (!ok) break;
        ok = alloc(G.out, g, l.tileW + 2 * kHaloMax, l.tileH + 2 * kHaloMax)
          && CUDA_OK(cudaStreamCreateWithFlags(&G.stream, cudaStreamNonBlocking))
          && CUDA_OK(cudaEventCreateWithFlags(&G.inReady,   cudaEventDisableTiming))
          && CUDA_OK(cudaEventCreateWithFlags(&G.convDone,  cudaEventDisableTiming))
          && CUDA_OK(cudaEventCreateWithFlags(&G.finalDone, cudaEventDisableTiming))
          && CUDA_OK(cudaEventCreateWithFlags(&G.packDone,  cudaEventDisableTiming))
          && CUDA_OK(cudaEventCreateWithFlags(&G.haloSent,  cudaEventDisableTiming));
        // 受け渡し（ANS。表示用 GPU のタイルも同じ形で、メインメモリは通さない）
        if (ok) {
            std::vector<int> tw(G.tiles.size(), l.tileW), th(G.tiles.size(), l.tileH);
            G.codec = std::make_shared<XferCodec>();
            G.codec->setTag("split");
            ok = G.codec->initRgb(g, l.displayDev, XferCodec::ANS, bpp_ / 4, tw, th, kStage, l.ringSlots);
        }
        if (ok) {
            CUDA_OK(cudaSetDevice(l.displayDev));   // 枠の取り込みの終わりは表示用 GPU のストリームで記録する
            for (cudaEvent_t& e : G.stageFree) ok = ok && CUDA_OK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        }
    }
    ok = ok && haloAlloc();
    if (ok) ok = CUDA_OK(cudaSetDevice(l.displayDev)) && CUDA_OK(cudaStreamCreateWithFlags(&dispStream_, cudaStreamNonBlocking));
    done_.assign(l.ringSlots, nullptr);
    consumed_.assign(l.ringSlots, nullptr);
    for (int s = 0; s < l.ringSlots && ok; ++s) {
        ok = CUDA_OK(cudaEventCreateWithFlags(&done_[s],     cudaEventDisableTiming))
          && CUDA_OK(cudaEventCreateWithFlags(&consumed_[s], cudaEventDisableTiming));
    }
    CUDA_OK(cudaSetDevice(l.displayDev));
    if (!ok) {
        error_ = "作業画像・受け渡しを確保できません";
        release();
        return false;
    }
    ready_ = true;
    probeOn_ = qEnvironmentVariableIntValue("CUDA_VIEWER_XFER_PROBE") == 1;
    if (probeOn_) {
        probe_.setup(l.tileW, l.tileH, bpp_ / 4);
        qInfo().noquote() << "[probe] 処理後の RGB の縮み方を測る（CUDA_VIEWER_XFER_PROBE。1 コマに 1 本・結果を待つので遅くなる）";
    }
    qInfo().noquote() << QString("[split] 各 GPU で処理して圧縮して送る（CUDA_VIEWER_PROC_SPLIT）: タイル %1 本 %2x%3 %4、GPU %5 台、"
                                 "表示用 GPU の受け取り 約 %6 GB")
                             .arg(l.count).arg(l.tileW).arg(l.tileH).arg(l.rgba16 ? "RGBA16" : "RGBA8")
                             .arg(gpus_.size()).arg(recvAll / 1e9, 0, 'f', 2);
    return true;
}

bool TileSplitProc::run(const std::vector<TileIn>& in, const ProcSnapshot& snap, int slot, Result& out)
{
    if (!ready_ || slot < 0 || slot >= l_.ringSlots || (int)in.size() < l_.count) return false;
    const ProcParams& p = snap.params;
    if (CUDA_ImageProcess::proc_is_identity(p)) return false;
    const int halo = CUDA_ImageProcess::proc_halo(p);
    const int s = stage_;
    stage_ = (stage_ + 1) % kStage;
    bool ok = true;

    // ---- 1. 変換: 各 GPU が自分のタイルを作業画像の内側へ。続けて、別の GPU へ渡す縁をメインメモリへ送る ----
    //   前のコマの全 GPU の仕事（縁の取り込み = メインメモリの縁の領域を読む、を含む）が終わってから書き直す
    const std::vector<HaloSeg> segs = haloPlan(halo, nullptr, nullptr);
    const long long spanId = (long long)statFrames_ + 1;   // 診断（RENDER_DEBUG の render_gpu.csv。GpuSpan）
    std::map<int, void*> spConv, spProc;
    GpuSpan::cpuMark("cpu_split_issue", spanId);   // 診断: デコードのスレッドがこのコマを積み始めた時刻
    for (auto& [g, G] : gpus_) {
        ok = ok && CUDA_OK(cudaSetDevice(g));
        for (auto& [h, H] : gpus_)
            if (H.used) ok = ok && CUDA_OK(cudaStreamWaitEvent(G.stream, H.finalDone, 0));
        bool first = true;
        for (int q : G.tiles) {
            // cuvid の出力コピー（in[q].ready のストリーム）の後から読む
            GpuSpan::mark(in[q].ready, "cuvid_ready", g, spanId);   // 診断: cuvid の出力コピーが済んだ時刻
            ok = ok && CUDA_OK(cudaEventRecord(G.inReady, in[q].ready))
                    && CUDA_OK(cudaStreamWaitEvent(G.stream, G.inReady, 0));
            if (first) {
                spConv[g] = GpuSpan::begin(G.stream, "split_conv", g, spanId);
                first = false;
            }
            const Rect t = tileRect(q), e = workRect(q, halo);
            P010Tiles tiles = {};
            tiles.count = 1; tiles.cols = 1;
            tiles.srcW = l_.tileW; tiles.srcH = l_.tileH;
            tiles.y[0] = in[q].y;   tiles.yp[0]  = in[q].yp;
            tiles.uv[0] = in[q].uv; tiles.uvp[0] = in[q].uvp;
            ok = ok && procs_.at(g).decode_rows_to_linear(work_[q].ptr, work_[q].pitch, t.x0 - e.x0, t.y0 - e.y0,
                                                          tiles, l_.rgba16, G.stream);
        }
        ok = ok && CUDA_OK(cudaEventRecord(G.convDone, G.stream))
                && haloSend(g, G, segs, halo)
                && CUDA_OK(cudaEventRecord(G.haloSent, G.stream));
        GpuSpan::end(G.stream, spConv[g]);
        // 以降の cuvid の出力コピーが、変換が読み終える前にこの面を上書きしないための保険（XferCodec と同じ）
        for (int q : G.tiles) ok = ok && CUDA_OK(cudaStreamWaitEvent(in[q].ready, G.convDone, 0));
    }

    // ---- 2・3. 縁を写して処理し、内側を並べて圧縮する ----
    for (auto& [g, G] : gpus_) {
        ok = ok && CUDA_OK(cudaSetDevice(g));
        for (auto& [h, H] : gpus_)
            if (h != g) ok = ok && CUDA_OK(cudaStreamWaitEvent(G.stream, H.haloSent, 0));   // 縁がメインメモリに届いた
        // 送る側の組（並べた面）を前回使い終えてから書く
        cudaEvent_t reuse = nullptr;
        uint8_t* tight = G.codec->nextTight(&reuse);
        if (reuse) ok = ok && CUDA_OK(cudaStreamWaitEvent(G.stream, reuse, 0));
        spProc[g] = GpuSpan::begin(G.stream, "split_proc", g, spanId);
        CUDA_ImageProcess& proc = procs_.at(g);
        for (size_t k = 0; k < G.tiles.size() && ok; ++k) {
            const int q = G.tiles[k];
            const Rect t = tileRect(q), e = workRect(q, halo);
            // 縁: 作業画像の範囲に入る隣のタイルの内側。同じ GPU のタイルからは直接、別の GPU のタイルからはメインメモリ経由
            for (int n = 0; n < l_.count && ok; ++n) {
                if (n == q || l_.gpu[n] != g) continue;
                const Rect tn = tileRect(n), en = workRect(n, halo);
                const int x0 = std::max(e.x0, tn.x0), y0 = std::max(e.y0, tn.y0);
                const int x1 = std::min(e.x1, tn.x1), y1 = std::min(e.y1, tn.y1);
                if (x1 <= x0 || y1 <= y0) continue;
                ok = copy2D(work_[q], x0 - e.x0, y0 - e.y0, work_[n], x0 - en.x0, y0 - en.y0, x1 - x0, y1 - y0, G.stream);
            }
            ok = ok && haloRecv(g, G, segs, q, halo);
            procgpu::Image src, dst;
            src.ptr = work_[q].ptr; src.pitch = work_[q].pitch;
            dst.ptr = G.out.ptr;    dst.pitch = G.out.pitch;
            if (ok && !proc.proc_run(src, dst, e.w(), e.h(), l_.rgba16, p, G.stream)) {
                if (!proc.proc_vram_shortage().isEmpty() && !warnedShort_) {
                    warnedShort_ = true;   // 毎コマ出さない（このコマは engine が表示用 GPU で処理する）
                    qWarning().noquote() << "[split] GPU" << g << "の処理パスの VRAM が足りない（" + proc.proc_vram_shortage() + "）";
                }
                ok = false;
            }
            const char* inner = static_cast<const char*>(G.out.ptr) + size_t(t.y0 - e.y0) * G.out.pitch + size_t(t.x0 - e.x0) * bpp_;
            // 3-4a: 処理後の内側の縮み方を測る（このタイルの番のときだけ。出力を次のタイルが上書きする前に積む）
            if (ok && probeOn_ && q == probeNext_) probe_.measure(g, G.stream, inner, G.out.pitch);
            ok = ok && xfer_rgb_pack(reinterpret_cast<const uint8_t*>(inner), G.out.pitch, t.w(), t.h(), bpp_ / 4, 1,
                                     tight + G.codec->planeOffset(int(k)), G.stream) == cudaSuccess;
        }
        ok = ok && CUDA_OK(cudaEventRecord(G.packDone, G.stream))
                && CUDA_OK(cudaEventRecord(G.finalDone, G.stream));
        GpuSpan::end(G.stream, spProc[g]);
        G.used = true;
        // この枠の前回の結果（待たない）: 圧縮後の大きさは次の取り込みの見込みにも使われる（XferCodec::takeStats）
        XferCodec::Stats st;
        if (G.codec->takeStats(s, st)) {
            statRaw_ += st.rawBytes; statComp_ += st.compBytes; statCmpMs_ = std::max(statCmpMs_, st.compressMs);
            statFetchMs_ += st.fetchMs >= 0 ? st.fetchMs : st.expandMs; ++statFetchN_;
        }
        // 圧縮して枠 s へ（戻るときは表示用 GPU が current）
        ok = ok && G.codec->compressPacked(s, G.packDone, G.stageUsed[s] ? G.stageFree[s] : nullptr);
    }

    // ---- 表示用 GPU: 各 GPU の枠 s をリングの段 slot の取り込み先へ ----
    ok = CUDA_OK(cudaSetDevice(l_.displayDev)) && ok;
    ok = ok && CUDA_OK(cudaStreamWaitEvent(dispStream_, consumed_[slot], 0));   // engine がこの段の前のコマを戻し終えてから
    auto res = std::make_shared<SplitResult>();
    res->serial = ++serial_;
    res->ring = slot; res->cols = l_.cols; res->tileW = l_.tileW; res->tileH = l_.tileH; res->bps = bpp_ / 4;
    for (auto& [g, G] : gpus_) {
        ok = ok && CUDA_OK(cudaStreamWaitEvent(dispStream_, G.codec->compressedEvent(s), 0))
                && G.codec->fetch(s, slot, dispStream_)
                && CUDA_OK(cudaEventRecord(G.stageFree[s], dispStream_));
        G.stageUsed[s] = true;
        res->parts.push_back({ G.codec, G.tiles });
    }
    ok = ok && CUDA_OK(cudaEventRecord(done_[slot], dispStream_));
    if (probeOn_) {
        probe_.collect();   // 測った分を待って数える（デコードのスレッドが止まる）
        probeNext_ = (probeNext_ + 1) % l_.count;
        CUDA_OK(cudaSetDevice(l_.displayDev));
    }
    if (++statFrames_ % 240 == 0 && statRaw_ > 0) {
        qInfo().noquote() << QString("[split] 送った量: 1 コマ 平均 %1 MB（元の 1/%2）・圧縮 最大 %3 ms・取り込み 平均 %4 ms"
                                     "（GPU 1 台分。直近 240 コマ）")
                                 .arg(statComp_ / 240 / 1e6, 0, 'f', 1).arg(statRaw_ / statComp_, 0, 'f', 2)
                                 .arg(statCmpMs_, 0, 'f', 2).arg(statFetchN_ ? statFetchMs_ / statFetchN_ : 0, 0, 'f', 2);
        statRaw_ = statComp_ = statCmpMs_ = statFetchMs_ = 0;
        statFetchN_ = 0;
    }
    if (!ok) return false;
    out.split = std::move(res);
    out.done = done_[slot];
    out.consumed = consumed_[slot];
    return true;
}

void TileSplitProc::release()
{
    probe_.release();
    // 各 GPU の仕事を終えてから放す
    for (auto& [g, G] : gpus_) {
        if (cudaSetDevice(g) != cudaSuccess) { cudaGetLastError(); continue; }
        if (G.stream) CUDA_OK(cudaStreamSynchronize(G.stream));
    }
    if (dispStream_) { CUDA_OK(cudaSetDevice(l_.displayDev)); CUDA_OK(cudaStreamSynchronize(dispStream_)); }
    procs_.releaseAll();
    haloRelease();
    for (size_t q = 0; q < work_.size(); ++q) {
        if (!work_[q].ptr) continue;
        CUDA_OK(cudaSetDevice(l_.gpu[q]));
        CUDA_OK(cudaFree(work_[q].ptr));
    }
    work_.clear();
    for (auto& [g, G] : gpus_) {
        // 受け渡しは、まだ戻していないコマ（VideoFrame::split）が持っていれば、そのコマが消えるまで残る
        G.codec.reset();
        if (cudaSetDevice(g) != cudaSuccess) { cudaGetLastError(); continue; }
        if (G.out.ptr)    CUDA_OK(cudaFree(G.out.ptr));
        if (G.stream)     CUDA_OK(cudaStreamDestroy(G.stream));
        if (G.inReady)    CUDA_OK(cudaEventDestroy(G.inReady));
        if (G.convDone)   CUDA_OK(cudaEventDestroy(G.convDone));
        if (G.finalDone)  CUDA_OK(cudaEventDestroy(G.finalDone));
        if (G.packDone)   CUDA_OK(cudaEventDestroy(G.packDone));
        if (G.haloSent)   CUDA_OK(cudaEventDestroy(G.haloSent));
    }
    if (!gpus_.empty() || dispStream_) {
        CUDA_OK(cudaSetDevice(l_.displayDev));
        for (auto& [g, G] : gpus_) for (cudaEvent_t e : G.stageFree) if (e) CUDA_OK(cudaEventDestroy(e));
        if (dispStream_) { CUDA_OK(cudaStreamDestroy(dispStream_)); dispStream_ = nullptr; }
        for (cudaEvent_t e : done_)     if (e) CUDA_OK(cudaEventDestroy(e));
        for (cudaEvent_t e : consumed_) if (e) CUDA_OK(cudaEventDestroy(e));
    }
    gpus_.clear();
    done_.clear(); consumed_.clear();
    stage_ = 0;
    ready_ = false;
}
