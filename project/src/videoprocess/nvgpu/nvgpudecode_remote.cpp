// nvgpudecode のうち、別の GPU でデコードしたタイルの転送（docs/DECODE_CORE.md 8.5）
#include "src/videoprocess/nvgpu/nvgpudecode.h"
#include "src/videoprocess/nvgpu/decode_gpu_map.h"
#include "src/videoprocess/nvgpu/nvdec_probe.h"
#include "src/videoprocess/cpu/pixfmt_layout.h"
#include "src/main/gpuworklog.h"
#include "src/main/apicheck.h"

#include <QStringList>
#include <QElapsedTimer>
#include <QVariantMap>
#include <algorithm>
#include <cmath>
#include <cstdlib>   // std::llabs

extern "C" {
#include <libavutil/hwcontext_cuda.h>
#include <libavutil/pixdesc.h>
}

// ==============================================================
// マルチ GPU デコード: 別 GPU のタイルの転送（docs/DECODE_CORE.md 8.5）
// ==============================================================
AVBufferRef* nvgpudecode::remote_hw_ctx(int gpu)
{
    auto it = remote_ctx_.find(gpu);
    if (it != remote_ctx_.end()) return it->second;

    AVBufferRef* ctx = nullptr;
    AVDictionary* opts = nullptr;
    av_dict_set(&opts, "primary_ctx", "1", 0);   // Runtime API と同じコンテキスト（イベントで順序を取るため）
    const int ret = av_hwdevice_ctx_create(&ctx, AV_HWDEVICE_TYPE_CUDA,
                                           QString::number(gpu).toUtf8().constData(), opts, 0);
    av_dict_free(&opts);
    if (ret < 0) {
        qWarning() << "[nvgpudecode] GPU" << gpu << "のデバイスコンテキストを作れません:" << ffmpegErrStr(ret);
        return nullptr;
    }
    remote_ctx_[gpu] = ctx;
    return ctx;
}

bool nvgpudecode::init_remote()
{
    if (remote_init_) return true;
    if (!CUDA_OK(cudaSetDevice(g_openglDeviceID))) return false;
    if (cudaStreamCreateWithFlags(&xfer_stream_, cudaStreamNonBlocking) != cudaSuccess) return false;
    bool ok = true;
    auto ck = [&](cudaError_t e) { if (e != cudaSuccess) ok = false; };
    for (int s = 0; s < kStage; s++) {
        ck(cudaEventCreateWithFlags(&local_ev_[s], cudaEventDisableTiming));
        ck(cudaEventCreate(&h2d_beg_[s]));   // 時間を測るので DisableTiming なし（h2d_ev_ と RemoteGpu も）
        ck(cudaEventCreate(&h2d_ev_[s]));
    }
    for (auto& [g, ctx] : remote_ctx_) {
        Q_UNUSED(ctx);
        ck(cudaSetDevice(g));
        RemoteGpu& r = remote_[g];
        for (int s = 0; s < kStage; s++) {
            ck(cudaEventCreate(&r.beg[s]));
            ck(cudaEventCreate(&r.end[s]));
        }
    }
    ck(cudaSetDevice(g_openglDeviceID));
    if (!ok) qWarning() << "[nvgpudecode] 転送の準備（ストリーム・イベント）に失敗:" << cudaGetErrorString(cudaGetLastError());
    cudaGetLastError();
    remote_init_ = ok;
    return remote_init_;
}

// 圧縮転送のタイルを詰めたまま GUI に渡せるか（1 行が 16 バイトの倍数・高さ偶数）。
//   渡せるなら差分は GUI の変換カーネル（decode_rows.cuh）が戻すので、転送先リング（VideoDecorder::ring）は要らない
bool nvgpudecode::packed_eligible(const AVFrame* f) const
{
    const int bps = VideoInfo.bitdepth > 8 ? 2 : 1;
    return xferAlgo_ != XferCodec::None && (f->width * bps) % 16 == 0 && f->height % 2 == 0;
}

// 転送先リング（詰めたまま渡すときは不要）と、圧縮しない転送の中継（圧縮するときは不要）
bool nvgpudecode::alloc_remote_tile(int i, AVFrame* f)
{
    VideoDecorder& d = vd[i];
    const bool needRing  = !packed_eligible(f) && d.ring[0].empty();
    const bool needStage = xferAlgo_ == XferCodec::None && d.stage[0].empty();
    if (!needRing && !needStage) return true;
    const int    bps    = VideoInfo.bitdepth > 8 ? 2 : 1;   // P010 は 2 バイト
    const size_t wBytes = size_t(f->width) * bps;            // 色差の面も同じ（幅は偶数）
    const int    h      = f->height;
    const int    planes = chromaPlanes(chroma_);

    if (!CUDA_OK(cudaSetDevice(g_openglDeviceID))) return false;
    if (needRing) {
        // 転送先（表示用 GPU。hw_frames と同じ段数）
        for (int k = 0; k < planes; k++) {
            d.ring[k].assign(ringSize, nullptr);
            for (uint8_t*& p : d.ring[k]) {
                if (cudaMallocPitch((void**)&p, &d.ringPitch[k], wBytes, planeRows(chroma_, k, h)) == cudaSuccess) continue;
                cudaGetLastError();
                qWarning() << "[nvgpudecode] 転送先の確保に失敗 tile" << i;
                return false;
            }
        }
    }
    if (needStage) {
        // 中継（ページ固定。Portable = どの GPU からも非同期コピーできる）
        for (int k = 0; k < planes; k++) {
            d.stage[k].assign(kStage, nullptr);
            for (uint8_t*& p : d.stage[k]) {
                if (cudaHostAlloc((void**)&p, wBytes * planeRows(chroma_, k, h), cudaHostAllocPortable) == cudaSuccess) continue;
                cudaGetLastError();
                qWarning() << "[nvgpudecode] 中継バッファ（ページ固定メモリ）の確保に失敗 tile" << i;
                return false;
            }
        }
        d.stageRowBytes = wBytes;
        d.stageRows     = h;
        qDebug().noquote() << QString("[nvgpudecode] tile%1: GPU%2 → メインメモリ → GPU%3 で転送（1 枚 %4 MB）")
                                  .arg(i).arg(d.gpu).arg(g_openglDeviceID).arg(wBytes * h * chromaElemsPerPixel(chroma_) / 1e6, 0, 'f', 1);
    }
    return true;
}

// リングの今の枠（ringNo）の前のコマを engine が読み終えるのを、stream の後の作業に待たせる（GPU 側。CPU は待たない）
//   印は engine が変換の後に interop_stream へ記録する（VideoFrame::consumed）。upload しなかったコマ（表示のペースで捨てた）は
//   記録されないので、さらに前の記録（とっくに終わっている）を待つだけになる
void nvgpudecode::wait_slot_consumed(cudaStream_t stream)
{
    if (ringNo < 0 || ringNo >= (int)consumed_ev.size() || !consumed_ev[ringNo]) return;
    int cur = -1;
    if (cudaGetDevice(&cur) != cudaSuccess || cur != g_openglDeviceID) { cudaGetLastError(); return; }   // 印は表示用 GPU のもの
    if (cudaStreamWaitEvent(stream, consumed_ev[ringNo], 0) != cudaSuccess) cudaGetLastError();
}

// xfer_stream_ に積んだ転送の完了を decode_ready にする（GUI はこれだけ待つ）
void nvgpudecode::record_decode_ready()
{
    if (dec_sync_by_event && ringNo < (int)decode_ready_ev.size() && decode_ready_ev[ringNo]
        && cudaEventRecord(decode_ready_ev[ringNo], xfer_stream_) == cudaSuccess) {
        Frame.decode_ready = decode_ready_ev[ringNo];
        // 揃った時刻（can_skip_for_display の見込みに使う）。前にこの段で測った分は先に拾う
        if (!readyStamps_) readyStamps_.reset(new ReadyStamp[ringSize]);
        harvestDataLatency();
        ReadyStamp& st = readyStamps_[ringNo];
        st.readyNs.store(0);
        st.publishNs.store(mono_now_ns());
        if (cudaLaunchHostFunc(xfer_stream_, [](void* p) { static_cast<std::atomic<int64_t>*>(p)->store(mono_now_ns()); },
                               &st.readyNs) != cudaSuccess) {
            cudaGetLastError();
            st.publishNs.store(0);
        }
    } else {
        cudaGetLastError();
        CUDA_OK(cudaStreamSynchronize(xfer_stream_));   // 印を付けられなければ転送の終わりを待ってから渡す
        Frame.decode_ready = nullptr;
    }
}

void nvgpudecode::mark_expand_start()
{
    if (!GpuWorkLog::enabled()) return;
    if (!readyStamps_) readyStamps_.reset(new ReadyStamp[ringSize]);
    harvestDataLatency();   // この段の前の周回の分を先に書く
    ReadyStamp& st = readyStamps_[ringNo];
    if (cudaLaunchHostFunc(xfer_stream_, [](void* p) { static_cast<std::atomic<int64_t>*>(p)->store(mono_now_ns()); },
                           &st.expandStartNs) != cudaSuccess)
        cudaGetLastError();
}

// 詰めたまま渡すコマの解凍（VideoFrame::pending_expand）。engine が upload で変換ストリームに積む。
//   XferCodec は共有で持つ（デコーダが片付けても、このコマが残っていれば解凍できる）。
//   取り込み先はリングの ring 段: デコーダが次にこの段へ取り込む前に、engine がこの段を読み終えた印（consumed。
//   変換の後に記録する = 解凍の後）を GPU 側で待つ（wait_slot_consumed）ので、解凍の前に上書きされない。
//   展開先は 1 面（XferCodec）: 解凍と変換を同じ変換ストリームに積むので、次のコマの解凍は前のコマの変換の後になる
struct RingExpand : PendingExpand {
    std::vector<std::shared_ptr<XferCodec>> codecs;
    int ring = 0;
    bool run(cudaStream_t stream) override
    {
        bool ok = true;
        for (const auto& c : codecs) ok = c->expand(ring, stream) && ok;
        return ok;
    }
};

// 別 GPU のタイルを表示用 GPU のリング（ring の ringNo 段）へ送る
bool nvgpudecode::transfer_remote(const std::vector<int>& tiles)
{
    Frame.pending_expand.reset();   // 解凍が要るのは圧縮転送で詰めたまま渡すときだけ（transfer_compressed が付け直す）
    if (!init_remote()) { qWarning() << "[nvgpudecode] 転送の準備に失敗"; return false; }
    const int s = stage_;
    stage_ = (stage_ + 1) % kStage;

    // 圧縮転送。失敗したらこのコマは前フレームを再送。準備に失敗したときは xferAlgo_ が None になり、
    //   次のコマから（バッファを確保し直して）下の 2 段コピー
    if (xferAlgo_ != XferCodec::None) return transfer_compressed(tiles, s);

    // 1 段目: その GPU の既定ストリーム（cuvid の出力コピーの後）で → メインメモリ
    std::vector<int> gpus;
    for (int i : tiles) if (std::find(gpus.begin(), gpus.end(), vd[i].gpu) == gpus.end()) gpus.push_back(vd[i].gpu);
    // 性能 HUD: この枠の前回の時間（終わっていれば。待たない）。送る側は GPU ごとに並行なので最大、受け取る側は 1 本のストリーム
    double doneMs = 0, doneBytes = 0;
    if (float ms = 0; h2d_used_[s] && cudaEventQuery(h2d_ev_[s]) == cudaSuccess
                      && cudaEventElapsedTime(&ms, h2d_beg_[s], h2d_ev_[s]) == cudaSuccess) doneMs = ms;
    cudaGetLastError();   // 「まだ」（cudaErrorNotReady）を持ち越さない
    const int planes = chromaPlanes(chroma_);
    bool ok = true;
    for (int g : gpus) {
        RemoteGpu& r = remote_[g];
        if (cudaSetDevice(g) != cudaSuccess) ok = false;   // 前の GPU で失敗していても切り替えは必ず行う
        if (r.used[s] && cudaEventQuery(r.end[s]) == cudaSuccess) {
            float ms = 0;
            if (cudaEventElapsedTime(&ms, r.beg[s], r.end[s]) == cudaSuccess) { doneMs = (std::max)(doneMs, double(ms)); doneBytes += r.bytes[s]; }
        }
        cudaGetLastError();
        if (h2d_used_[s]) ok = ok && cudaStreamWaitEvent(0, h2d_ev_[s], 0) == cudaSuccess;
        ok = ok && cudaEventRecord(r.beg[s], 0) == cudaSuccess;
        double bytes = 0;
        for (int i : tiles) {
            if (vd[i].gpu != g) continue;
            const VideoDecorder& d = vd[i];
            const AVFrame* f = d.hw_frames[ringNo];
            for (int k = 0; k < planes; k++)
                ok = ok && cudaMemcpy2DAsync(d.stage[k][s], d.stageRowBytes, f->data[k], size_t(f->linesize[k]),
                                             d.stageRowBytes, planeRows(chroma_, k, d.stageRows), cudaMemcpyDeviceToHost, 0) == cudaSuccess;
            bytes += double(d.stageRowBytes) * d.stageRows * chromaElemsPerPixel(chroma_);
        }
        // 終わりの印は失敗しても記録する（待つ側が止まらないように）
        if (cudaEventRecord(r.end[s], 0) != cudaSuccess) ok = false;
        r.used[s]  = true;
        r.bytes[s] = bytes;
    }
    if (!CUDA_OK(cudaSetDevice(g_openglDeviceID))) ok = false;
    if (doneMs > 0 && doneBytes > 0) emit transfer_time_ms(doneMs, doneBytes / (doneMs * 1e6));

    // 2 段目: 表示用 GPU のタイルと D2H の完了を待って → 表示用 GPU
    ok = ok && cudaEventRecord(local_ev_[s], dec_stream) == cudaSuccess
            && cudaStreamWaitEvent(xfer_stream_, local_ev_[s], 0) == cudaSuccess;
    wait_slot_consumed(xfer_stream_);   // 転送先（リングの ringNo 段）の前のコマを engine が読み終えてから書く
    for (int g : gpus) ok = ok && cudaStreamWaitEvent(xfer_stream_, remote_[g].end[s], 0) == cudaSuccess;
    mark_expand_start();
    ok = ok && cudaEventRecord(h2d_beg_[s], xfer_stream_) == cudaSuccess;
    for (int i : tiles) {
        const VideoDecorder& d = vd[i];
        for (int k = 0; k < planes; k++)
            ok = ok && cudaMemcpy2DAsync(d.ring[k][ringNo], d.ringPitch[k], d.stage[k][s], d.stageRowBytes,
                                         d.stageRowBytes, planeRows(chroma_, k, d.stageRows), cudaMemcpyHostToDevice, xfer_stream_) == cudaSuccess;
    }
    if (cudaEventRecord(h2d_ev_[s], xfer_stream_) != cudaSuccess) ok = false;
    h2d_used_[s] = true;
    if (!ok) {
        qWarning() << "[nvgpudecode] タイルの転送に失敗:" << cudaGetErrorString(cudaGetLastError());
        return false;
    }
    record_decode_ready();
    return true;
}

// 圧縮転送（XferCodec は 1 枚の別 GPU のタイルをまとめて扱う）。順序の取り方は 2 段コピーと同じ
bool nvgpudecode::transfer_compressed(const std::vector<int>& tiles, int s)
{
    std::map<int, std::vector<int>> byGpu;
    for (int i : tiles) byGpu[vd[i].gpu].push_back(i);

    const int bps = VideoInfo.bitdepth > 8 ? 2 : 1;
    // 性能 HUD: 圧縮・送出は GPU ごとに並行なので最大、展開は xfer_stream_ で順に進むので合計
    double cmpMs = 0, sendMs = 0, decMs = 0, raw = 0, comp = 0;
    double fetchMs = 0, decompMs = 0, invMs = 0;
    bool haveStats = false, ok = true;
    for (auto& [g, idx] : byGpu) {
        std::shared_ptr<XferCodec>& c = codecs_[g];
        if (!c) {
            std::vector<int> w, h;
            for (int i : idx) { w.push_back(vd[i].hw_frames[ringNo]->width); h.push_back(vd[i].hw_frames[ringNo]->height); }
            c = std::make_shared<XferCodec>();
            const bool pack = packed_eligible(vd[idx[0]].hw_frames[ringNo]);   // 詰めたまま GUI へ（差分は変換で戻す）
            if (!c->init(g, g_openglDeviceID, xferAlgo_, xferDelta_, bps, chroma_, w, h, kStage, pack ? ringSize : 0)) {
                qWarning() << "[nvgpudecode] 圧縮転送を使えないので、圧縮しない転送に戻します";
                codecs_.clear();
                CUDA_OK(cudaSetDevice(g_openglDeviceID));
                xferAlgo_ = XferCodec::None;
                emit transfer_uncompressed();
                return false;
            }
        }
        XferCodec::Stats st;   // この枠の前回の結果（待たない）
        if (c->takeStats(s, st)) {
            cmpMs  = (std::max)(cmpMs, st.compressMs);
            sendMs = (std::max)(sendMs, st.sendMs);
            decMs    += st.expandMs;
            fetchMs  += (std::max)(0.0, st.fetchMs);
            decompMs += (std::max)(0.0, st.decompMs);
            invMs    += (std::max)(0.0, st.invMs);
            raw += st.rawBytes; comp += st.compBytes; haveStats = true;
        }
        // GPU 上の失敗（nvCOMP のチャンク・ヘッダの破損）は数フレーム遅れて分かる。表示なのでログだけ（xfer_codec.h）
        c->deviceError(true);
        std::vector<const AVFrame*> frames;
        for (int i : idx) frames.push_back(vd[i].hw_frames[ringNo]);
        ok = ok && c->compress(s, frames, h2d_used_[s] ? h2d_ev_[s] : nullptr);
    }
    if (!CUDA_OK(cudaSetDevice(g_openglDeviceID))) ok = false;
    if (haveStats && cmpMs + sendMs > 0) {
        // 実効速度 = 元の大きさ ÷ 圧縮と送出の遅い方（2 組を交互に使って重ねているため）
        emit transfer_time_ms(sendMs, raw / ((std::max)(cmpMs, sendMs) * 1e6));
        emit transfer_codec_stats(comp > 0 ? raw / comp : 0.0, cmpMs, decMs);
        emit transfer_expand_parts(fetchMs, decompMs, invMs);
    }

    // 表示用 GPU: 表示用 GPU のタイルと各 GPU の圧縮の完了を待って取り込む（詰めたまま渡すときは解凍しない: RingExpand）
    ok = ok && cudaEventRecord(local_ev_[s], dec_stream) == cudaSuccess
            && cudaStreamWaitEvent(xfer_stream_, local_ev_[s], 0) == cudaSuccess;
    wait_slot_consumed(xfer_stream_);   // 展開先（リングの ringNo 段）の前のコマを engine が読み終えてから書く
    for (auto& [g, idx] : byGpu) ok = ok && cudaStreamWaitEvent(xfer_stream_, codecs_[g]->compressedEvent(s), 0) == cudaSuccess;
    mark_expand_start();
    auto pending = std::make_shared<RingExpand>();
    pending->ring = ringNo;
    for (auto& [g, idx] : byGpu) {
        XferCodec& c = *codecs_[g];
        if (!c.packed()) {
            std::vector<XferCodec::Dst> dst;
            for (int i : idx) {
                XferCodec::Dst d = {};
                for (int k = 0; k < c.planesPerTile(); k++) { d.p[k] = vd[i].ring[k][ringNo]; d.pitch[k] = vd[i].ringPitch[k]; }
                dst.push_back(d);
            }
            ok = ok && c.decompress(s, xfer_stream_, dst);
        } else {
            // 詰めたまま渡す: 取り込みだけ。解凍は engine が upload で変換の直前に行う（出すコマだけ・Present の直後だけ。
            //   ここで送ったコマを全部解凍すると、出さないコマの解凍が描画・画面合成の時間帯に重なり、描画が vblank に遅れる。
            //   docs/DECODE_CORE.md 8.5.3）
            ok = ok && c.fetch(s, ringNo, xfer_stream_);
            pending->codecs.push_back(codecs_[g]);
            // Frame のタイルを展開先（1 面。解凍は upload で変換の直前）に向ける
            for (size_t t = 0; t < idx.size(); t++) {
                const int i = idx[t], planes = c.planesPerTile();
                for (int k = 0; k < planes; k++) {
                    Frame.tile_data [i][k] = c.packedPlane(int(t) * planes + k);
                    Frame.tile_pitch[i][k] = c.planeRowBytes(int(t) * planes + k);
                }
                Frame.tile_packed[i] = 1;
            }
            Frame.packed_delta = xferDelta_ ? 1 : 0;
        }
    }
    if (!CUDA_OK(cudaSetDevice(g_openglDeviceID))) ok = false;
    if (cudaEventRecord(h2d_ev_[s], xfer_stream_) != cudaSuccess) ok = false;   // メインメモリの枠 s は取り込みで空く
    h2d_used_[s] = true;
    if (!ok) {
        qWarning() << "[nvgpudecode] 圧縮転送に失敗:" << cudaGetErrorString(cudaGetLastError());
        return false;
    }
    Frame.pending_expand = pending->codecs.empty() ? nullptr : pending;
    xferDeferred_ = bool(Frame.pending_expand);
    record_decode_ready();
    return true;
}

void nvgpudecode::release_remote()
{
    codecs_.clear();   // 中で各 GPU を待ってから解放する
    for (auto& [g, r] : remote_) {
        CUDA_OK(cudaSetDevice(g));
        CUDA_OK(cudaDeviceSynchronize());
        for (int s = 0; s < kStage; s++) {
            if (r.beg[s]) cudaEventDestroy(r.beg[s]);
            if (r.end[s]) cudaEventDestroy(r.end[s]);
        }
    }
    remote_.clear();
    CUDA_OK(cudaSetDevice(g_openglDeviceID));
    if (xfer_stream_) { cudaStreamSynchronize(xfer_stream_); cudaStreamDestroy(xfer_stream_); xfer_stream_ = nullptr; }
    for (int s = 0; s < kStage; s++) {
        if (local_ev_[s]) { cudaEventDestroy(local_ev_[s]); local_ev_[s] = nullptr; }
        if (h2d_ev_[s])   { cudaEventDestroy(h2d_ev_[s]);   h2d_ev_[s] = nullptr; }
        if (h2d_beg_[s])  { cudaEventDestroy(h2d_beg_[s]);  h2d_beg_[s] = nullptr; }
    }
    remote_init_ = false;
    for (VideoDecorder& d : vd) {
        for (int k = 0; k < 3; k++) {
            for (uint8_t* p : d.ring[k])  if (p) cudaFree(p);
            for (uint8_t* p : d.stage[k]) if (p) cudaFreeHost(p);
            d.ring[k].clear(); d.stage[k].clear();
        }
    }
    // デコーダ（codec_ctx）も参照を持っているので、ここで外しても先には壊れない
    for (auto& [g, ctx] : remote_ctx_) if (ctx) av_buffer_unref(&ctx);
    remote_ctx_.clear();
}
