#include "src/videoprocess/tilesplitproc.h"
#include "src/main/apicheck.h"
#include "src/main/vrampolicy.h"
#include "cuda_kernels/tiles_10bit.h"

#include <QDebug>
#include <algorithm>

namespace {
constexpr int kHaloMax = CUDA_ImageProcess::kMaxProcHalo;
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

// 同じ GPU なら普通の 2D コピー、別の GPU なら GPU 間のコピー（P2P が無ければドライバがメインメモリを通す）。
//   s は current の GPU のストリーム
bool TileSplitProc::copy2D(const Buf& dst, int dstDev, int dx, int dy, const Buf& src, int srcDev, int sx, int sy,
                           int w, int h, cudaStream_t s) const
{
    if (w <= 0 || h <= 0) return true;
    char*       d  = static_cast<char*>(dst.ptr) + size_t(dy) * dst.pitch + size_t(dx) * bpp_;
    const char* sp = static_cast<const char*>(src.ptr) + size_t(sy) * src.pitch + size_t(sx) * bpp_;
    if (dstDev == srcDev)
        return CUDA_OK(cudaMemcpy2DAsync(d, dst.pitch, sp, src.pitch, size_t(w) * bpp_, size_t(h), cudaMemcpyDeviceToDevice, s));
    cudaMemcpy3DPeerParms p = {};
    p.srcPtr    = make_cudaPitchedPtr(const_cast<char*>(sp), src.pitch, size_t(w) * bpp_, size_t(h));
    p.srcDevice = srcDev;
    p.dstPtr    = make_cudaPitchedPtr(d, dst.pitch, size_t(w) * bpp_, size_t(h));
    p.dstDevice = dstDev;
    p.extent    = make_cudaExtent(size_t(w) * bpp_, size_t(h), 1);
    return CUDA_OK(cudaMemcpy3DPeerAsync(&p, s));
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
    const double work = double(l.tileW + 2 * kHaloMax) * double(l.tileH + 2 * kHaloMax) * bpp_;
    for (auto& [g, G] : gpus_) {
        // 作業画像（タイルごと）＋ 出力 1 ＋ 処理パスの間 2（CUDA_ImageProcess）
        double need = work * (double(G.tiles.size()) + 3);
        if (g == l.displayDev) need += double(l.ringSlots) * W_ * H_ * bpp_;   // 結果（段ごと）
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
          && CUDA_OK(cudaEventCreateWithFlags(&G.finalDone, cudaEventDisableTiming));
    }
    if (ok) ok = CUDA_OK(cudaSetDevice(l.displayDev)) && CUDA_OK(cudaStreamCreateWithFlags(&dispStream_, cudaStreamNonBlocking));
    result_.resize(l.ringSlots);
    done_.assign(l.ringSlots, nullptr);
    consumed_.assign(l.ringSlots, nullptr);
    for (int s = 0; s < l.ringSlots && ok; ++s) {
        ok = alloc(result_[s], l.displayDev, W_, H_)
          && CUDA_OK(cudaEventCreateWithFlags(&done_[s],     cudaEventDisableTiming))
          && CUDA_OK(cudaEventCreateWithFlags(&consumed_[s], cudaEventDisableTiming));
    }
    CUDA_OK(cudaSetDevice(l.displayDev));
    if (!ok) {
        error_ = "作業画像・結果を確保できません";
        release();
        return false;
    }
    ready_ = true;
    probeOn_ = qEnvironmentVariableIntValue("CUDA_VIEWER_XFER_PROBE") == 1;
    if (probeOn_) {
        probe_.setup(l.tileW, l.tileH, bpp_ / 4);
        qInfo().noquote() << "[probe] 処理後の RGB の縮み方を測る（CUDA_VIEWER_XFER_PROBE。1 コマに 1 本・結果を待つので遅くなる）";
    }
    qInfo().noquote() << QString("[split] 各 GPU で処理する（CUDA_VIEWER_PROC_SPLIT）: タイル %1 本 %2x%3 %4、GPU %5 台、"
                                 "結果 %6 段 × %7 GB（表示用 GPU）")
                             .arg(l.count).arg(l.tileW).arg(l.tileH).arg(l.rgba16 ? "RGBA16" : "RGBA8")
                             .arg(gpus_.size()).arg(l.ringSlots).arg(double(W_) * H_ * bpp_ / 1e9, 0, 'f', 2);
    return true;
}

bool TileSplitProc::run(const std::vector<TileIn>& in, const ProcSnapshot& snap, int slot, Result& out)
{
    if (!ready_ || slot < 0 || slot >= l_.ringSlots || (int)in.size() < l_.count) return false;
    const ProcParams& p = snap.params;
    if (CUDA_ImageProcess::proc_is_identity(p)) return false;
    const int halo = CUDA_ImageProcess::proc_halo(p);
    bool ok = true;

    // ---- 1. 変換: 各 GPU が自分のタイルを作業画像の内側へ ----
    //   前のコマの縁の写し（ほかの GPU がこの GPU の作業画像を読む）が終わってから書き直す
    for (auto& [g, G] : gpus_) {
        ok = ok && CUDA_OK(cudaSetDevice(g));
        for (auto& [h, H] : gpus_)
            if (H.used) ok = ok && CUDA_OK(cudaStreamWaitEvent(G.stream, H.finalDone, 0));
        for (int q : G.tiles) {
            // cuvid の出力コピー（in[q].ready のストリーム）の後から読む
            ok = ok && CUDA_OK(cudaEventRecord(G.inReady, in[q].ready))
                    && CUDA_OK(cudaStreamWaitEvent(G.stream, G.inReady, 0));
            const Rect t = tileRect(q), e = workRect(q, halo);
            P010Tiles tiles = {};
            tiles.count = 1; tiles.cols = 1;
            tiles.srcW = l_.tileW; tiles.srcH = l_.tileH;
            tiles.y[0] = in[q].y;   tiles.yp[0]  = in[q].yp;
            tiles.uv[0] = in[q].uv; tiles.uvp[0] = in[q].uvp;
            ok = ok && procs_.at(g).decode_rows_to_linear(work_[q].ptr, work_[q].pitch, t.x0 - e.x0, t.y0 - e.y0,
                                                          tiles, l_.rgba16, G.stream);
        }
        ok = ok && CUDA_OK(cudaEventRecord(G.convDone, G.stream));
        // 以降の cuvid の出力コピーが、変換が読み終える前にこの面を上書きしないための保険（XferCodec と同じ）
        for (int q : G.tiles) ok = ok && CUDA_OK(cudaStreamWaitEvent(in[q].ready, G.convDone, 0));
    }

    // ---- 2・3. 縁を写して処理し、内側を表示用 GPU の結果へ ----
    for (auto& [g, G] : gpus_) {
        ok = ok && CUDA_OK(cudaSetDevice(g));
        for (auto& [h, H] : gpus_)
            if (h != g) ok = ok && CUDA_OK(cudaStreamWaitEvent(G.stream, H.convDone, 0));
        ok = ok && CUDA_OK(cudaStreamWaitEvent(G.stream, consumed_[slot], 0));   // engine がこの段の前の結果を読み終えてから
        CUDA_ImageProcess& proc = procs_.at(g);
        for (int q : G.tiles) {
            const Rect t = tileRect(q), e = workRect(q, halo);
            // 縁: 作業画像の範囲に入る隣のタイルの内側
            for (int n = 0; n < l_.count && ok; ++n) {
                if (n == q) continue;
                const Rect tn = tileRect(n), en = workRect(n, halo);
                const int x0 = std::max(e.x0, tn.x0), y0 = std::max(e.y0, tn.y0);
                const int x1 = std::min(e.x1, tn.x1), y1 = std::min(e.y1, tn.y1);
                if (x1 <= x0 || y1 <= y0) continue;
                ok = copy2D(work_[q], g, x0 - e.x0, y0 - e.y0, work_[n], l_.gpu[n], x0 - en.x0, y0 - en.y0,
                            x1 - x0, y1 - y0, G.stream);
            }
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
            // 3-4a: 処理後の内側の縮み方を測る（このタイルの番のときだけ。出力を次のタイルが上書きする前に積む）
            if (ok && probeOn_ && q == probeNext_) {
                const char* in = static_cast<const char*>(G.out.ptr) + size_t(t.y0 - e.y0) * G.out.pitch + size_t(t.x0 - e.x0) * bpp_;
                probe_.measure(g, G.stream, in, G.out.pitch);
            }
            ok = ok && copy2D(result_[slot], l_.displayDev, t.x0, t.y0, G.out, g, t.x0 - e.x0, t.y0 - e.y0,
                              t.w(), t.h(), G.stream);
        }
        ok = ok && CUDA_OK(cudaEventRecord(G.finalDone, G.stream));
        G.used = true;
    }

    // ---- 表示用 GPU: 全 GPU の写しの完了をまとめる ----
    ok = CUDA_OK(cudaSetDevice(l_.displayDev)) && ok;
    for (auto& [g, G] : gpus_) ok = ok && CUDA_OK(cudaStreamWaitEvent(dispStream_, G.finalDone, 0));
    ok = ok && CUDA_OK(cudaEventRecord(done_[slot], dispStream_));
    if (probeOn_) {
        probe_.collect();   // 測った分を待って数える（デコードのスレッドが止まる）
        probeNext_ = (probeNext_ + 1) % l_.count;
        CUDA_OK(cudaSetDevice(l_.displayDev));
    }
    if (!ok) return false;
    out.ptr = result_[slot].ptr;
    out.pitch = result_[slot].pitch;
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
    procs_.releaseAll();
    for (size_t q = 0; q < work_.size(); ++q) {
        if (!work_[q].ptr) continue;
        CUDA_OK(cudaSetDevice(l_.gpu[q]));
        CUDA_OK(cudaFree(work_[q].ptr));
    }
    work_.clear();
    for (auto& [g, G] : gpus_) {
        if (cudaSetDevice(g) != cudaSuccess) { cudaGetLastError(); continue; }
        if (G.out.ptr)    CUDA_OK(cudaFree(G.out.ptr));
        if (G.stream)     CUDA_OK(cudaStreamDestroy(G.stream));
        if (G.inReady)    CUDA_OK(cudaEventDestroy(G.inReady));
        if (G.convDone)   CUDA_OK(cudaEventDestroy(G.convDone));
        if (G.finalDone)  CUDA_OK(cudaEventDestroy(G.finalDone));
    }
    gpus_.clear();
    if (!result_.empty() || dispStream_) {
        CUDA_OK(cudaSetDevice(l_.displayDev));
        if (dispStream_) { CUDA_OK(cudaStreamSynchronize(dispStream_)); CUDA_OK(cudaStreamDestroy(dispStream_)); dispStream_ = nullptr; }
        for (Buf& b : result_) if (b.ptr) CUDA_OK(cudaFree(b.ptr));
        for (cudaEvent_t e : done_)     if (e) CUDA_OK(cudaEventDestroy(e));
        for (cudaEvent_t e : consumed_) if (e) CUDA_OK(cudaEventDestroy(e));
    }
    result_.clear(); done_.clear(); consumed_.clear();
    ready_ = false;
}
