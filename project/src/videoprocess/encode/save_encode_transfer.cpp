// save_encode のうち、別の GPU でエンコードするタイルの転送（docs/ENCODE_CORE.md 6）
#include "src/videoprocess/encode/save_encode.h"
#include "src/videoprocess/encode/save_encode_common.h"
#include <QDebug>
#include <cmath>

// ==============================================================
// 別 GPU への転送（メインメモリ経由。VideoEncoder::remoteXfer。docs/ENCODE_CORE.md 6）
//   圧縮なし（2 段コピー）
//     表示用 GPU e.st : (変換完了 ev 待ち。呼び出し側) → (h2d_ev[s] 待ち) → D2H → h_y/h_uv/h_v[s] → d2h_ev[s]
//     別 GPU   e.rst  : (d2h_ev[s] 待ち) → H2D → AVFrame → h2d_ev[s]、fs.ready
//   圧縮あり（XferCodec。デコードの圧縮転送と同じもので、向きが逆）
//     表示用 GPU（codec の組のストリーム）: (ev 待ち) → 圧縮 → (h2d_ev[s] 待ち) → メインメモリの枠 s
//       前処理（差分・詰めた並び）は変換カーネルが済ませている（encodeRowsTiles → compressPacked）
//     別 GPU   e.rst : (compressedEvent(s) 待ち) → 取り込み・展開・差分戻し → AVFrame → h2d_ev[s]、fs.ready
//   PCIe は上り下りが独立なので、表示用 GPU の書き出しと別 GPU の読み込みは重なる。
//   枠 s の再利用は前回の読み込み完了（h2d_ev[s]）を待つ。AVFrame と中継の再利用は wait_slot_free が守る
// ==============================================================
bool save_encode::init_remote_xfer(VideoEncoder& e)
{
    const TileSize ts = tileSize();
    bool ok = true;

    e.d2h_ev.assign(kXferStage, nullptr);
    e.h2d_ev.assign(kXferStage, nullptr);
    for (int s = 0; s < kXferStage && ok; s++)
        ok = cudaEventCreateWithFlags(&e.d2h_ev[s], cudaEventDisableTiming) == cudaSuccess;
    if (ok) {
        ok = cudaSetDevice(e.dev) == cudaSuccess
          && cudaStreamCreateWithFlags(&e.rst, cudaStreamNonBlocking) == cudaSuccess;
        for (int s = 0; s < kXferStage && ok; s++)
            ok = cudaEventCreateWithFlags(&e.h2d_ev[s], cudaEventDisableTiming) == cudaSuccess;
        if (cudaSetDevice(g_openglDeviceID) != cudaSuccess) ok = false;
    }

    // 圧縮（設定 xfer_codec）。初期化できなければ圧縮なし
    const XferCodec::Algo algo = XferCodec::parse(encodeSettings.xfer_codec);
    if (ok && algo != XferCodec::None) {
        e.codec = std::make_unique<XferCodec>();
        if (!e.codec->init(g_openglDeviceID, e.dev, algo, encodeSettings.xfer_delta, out10 ? 2 : 1, chroma,
                           { ts.w }, { ts.h }, kXferStage)) {
            qWarning() << "[save_encode] GPU" << e.dev << "圧縮転送の準備に失敗したので圧縮なし";
            e.codec.reset();
        }
        if (cudaSetDevice(g_openglDeviceID) != cudaSuccess) ok = false;
    }

    // 圧縮なしの中継（ページ固定・Portable）
    if (ok && !e.codec) {
        e.h_y.assign(kXferStage, nullptr);
        e.h_uv.assign(kXferStage, nullptr);
        if (chroma == CHROMA_444) e.h_v.assign(kXferStage, nullptr);
        for (int s = 0; s < kXferStage && ok; s++) {
            ok = cudaHostAlloc((void**)&e.h_y[s],  ts.yBytes  * ts.h,       cudaHostAllocPortable) == cudaSuccess
              && cudaHostAlloc((void**)&e.h_uv[s], ts.uvBytes * ts.uvRows, cudaHostAllocPortable) == cudaSuccess
              && (e.h_v.empty() || cudaHostAlloc((void**)&e.h_v[s], ts.uvBytes * ts.uvRows, cudaHostAllocPortable) == cudaSuccess);
        }
    }
    if (!ok) {
        qWarning() << "[save_encode] GPU" << e.dev << "メインメモリ経由の転送の準備に失敗したのでデバイス間コピーで送る";
        cudaGetLastError();
        release_remote_xfer(e);
        return false;
    }
    if (!e.codec)
        qDebug() << "[save_encode] GPU" << e.dev << "メインメモリ経由の 2 段コピー（"
                 << kXferStage << "枠 ×" << (ts.yBytes * ts.h + ts.uvBytes * ts.uvRows * (chroma == CHROMA_444 ? 2 : 1)) / (1024 * 1024) << "MB）";
    return true;
}

void save_encode::release_remote_xfer(VideoEncoder& e)
{
    e.codec.reset();   // 中で両方の GPU を同期してから解放する
    if (e.rst || !e.h2d_ev.empty()) {
        cudaSetDevice(e.dev);
        if (e.rst) { cudaStreamSynchronize(e.rst); cudaStreamDestroy(e.rst); e.rst = nullptr; }
        for (auto& ev : e.h2d_ev) if (ev) { cudaEventDestroy(ev); ev = nullptr; }
    }
    cudaSetDevice(g_openglDeviceID);
    for (auto& ev : e.d2h_ev) if (ev) { cudaEventDestroy(ev); ev = nullptr; }
    for (auto& p : e.h_y)  if (p) { cudaFreeHost(p); p = nullptr; }
    for (auto& p : e.h_uv) if (p) { cudaFreeHost(p); p = nullptr; }
    for (auto& p : e.h_v)  if (p) { cudaFreeHost(p); p = nullptr; }
    e.h_y.clear(); e.h_uv.clear(); e.h_v.clear(); e.d2h_ev.clear(); e.h2d_ev.clear();
    e.remoteXfer = false;
}

void save_encode::transfer_remote(VideoEncoder& e, FrameSlot& fs, int s)
{
    const TileSize ts = tileSize();
    AVFrame* out = fs.frame;

    if (e.codec) {
        // 枠 s の前回（3 フレーム前）の計測。終わっていなければ飛ばす（log_xfer_stats）
        XferCodec::Stats r;
        if (e.codec->takeStats(s, r)) {
            xferFrame_.compressMs = (std::max)(xferFrame_.compressMs, r.compressMs);
            xferFrame_.sendMs     = (std::max)(xferFrame_.sendMs, r.sendMs);
            xferFrame_.expandMs   = (std::max)(xferFrame_.expandMs, r.expandMs);
            xferFrame_.rawBytes  += r.rawBytes;
            xferFrame_.compBytes += r.compBytes;
        }
        // 表示用 GPU: 圧縮 → メインメモリの枠 s（変換完了 ev の後。枠 s は前回の読み込み完了の後）
        //   戻り値は起動と CUDA API の失敗。GPU 上の失敗（nvCOMP のチャンク等）は deviceError で数フレーム遅れて分かる
        const bool enc = e.codec->compressPacked(s, ev, e.h2d_ev[s]);
        // 別 GPU: 取り込み・展開・差分戻し → AVFrame
        bool ok = ck(cudaSetDevice(e.dev), "GPU の選択")
               && ck(cudaStreamWaitEvent(e.rst, e.codec->compressedEvent(s), 0), "圧縮の完了待ち");
        const bool dec = ok && enc && e.codec->decompress(s, 0, e.rst,
            { { { out->data[0], out->data[1], out->data[2] },
                { size_t(out->linesize[0]), size_t(out->linesize[1]), size_t(out->linesize[2]) } } });
        if (!dec) fail(QStringLiteral("GPU %1 への圧縮転送に失敗（フレーム %2）").arg(e.dev).arg(frame_index));
        if (e.codec->deviceError()) fail(QStringLiteral("GPU %1 への圧縮転送で GPU 上のエラー（nvCOMP）").arg(e.dev));
        // 終わりの印は失敗しても記録する（待つ側が止まらないように）
        ck(cudaEventRecord(e.h2d_ev[s], e.rst), "転送の完了の記録");
        ck(cudaEventRecord(fs.ready, e.rst), "フレームの完了の記録");
        ck(cudaSetDevice(g_openglDeviceID), "GPU の選択");
        return;
    }

    // 表示用 GPU: D2H（e.st は呼び出し側で変換完了を待たせてある）
    ck(cudaStreamWaitEvent(e.st, e.h2d_ev[s], 0), "転送の枠の空き待ち");
    ck(cudaMemcpy2DAsync(e.h_y[s],  ts.yBytes,  fs.d_y,  fs.y_pitch,  ts.yBytes,  ts.h,     cudaMemcpyDeviceToHost, e.st), "転送（GPU → メインメモリ）");
    ck(cudaMemcpy2DAsync(e.h_uv[s], ts.uvBytes, fs.d_uv, fs.uv_pitch, ts.uvBytes, ts.uvRows, cudaMemcpyDeviceToHost, e.st), "転送（GPU → メインメモリ）");
    if (chroma == CHROMA_444)
        ck(cudaMemcpy2DAsync(e.h_v[s], ts.uvBytes, fs.d_v, fs.v_pitch, ts.uvBytes, ts.uvRows, cudaMemcpyDeviceToHost, e.st), "転送（GPU → メインメモリ）");
    ck(cudaEventRecord(e.d2h_ev[s], e.st), "転送の完了の記録");

    // 別 GPU: H2D → AVFrame
    ck(cudaSetDevice(e.dev), "GPU の選択");
    ck(cudaStreamWaitEvent(e.rst, e.d2h_ev[s], 0), "転送の完了待ち");
    ck(cudaMemcpy2DAsync(out->data[0], out->linesize[0], e.h_y[s],  ts.yBytes,  ts.yBytes,  ts.h,     cudaMemcpyHostToDevice, e.rst), "転送（メインメモリ → GPU）");
    ck(cudaMemcpy2DAsync(out->data[1], out->linesize[1], e.h_uv[s], ts.uvBytes, ts.uvBytes, ts.uvRows, cudaMemcpyHostToDevice, e.rst), "転送（メインメモリ → GPU）");
    if (chroma == CHROMA_444)
        ck(cudaMemcpy2DAsync(out->data[2], out->linesize[2], e.h_v[s], ts.uvBytes, ts.uvBytes, ts.uvRows, cudaMemcpyHostToDevice, e.rst), "転送（メインメモリ → GPU）");
    ck(cudaEventRecord(e.h2d_ev[s], e.rst), "転送の完了の記録");
    ck(cudaEventRecord(fs.ready, e.rst), "フレームの完了の記録");
    ck(cudaSetDevice(g_openglDeviceID), "GPU の選択");
}

// メインメモリ経由の準備に失敗したとき（primary_ctx で開けない等）: デバイスをまたぐコピー
//   P2P が無い環境ではドライバがメインメモリ経由で処理し、遅い（16K で約 2.4GB/s 程度）
void save_encode::transfer_peer(VideoEncoder& e, FrameSlot& fs)
{
    const TileSize ts = tileSize();
    AVFrame* out = fs.frame;
    ck(cudaMemcpy2DAsync(out->data[0], out->linesize[0], fs.d_y,  fs.y_pitch,  ts.yBytes,  ts.h,     cudaMemcpyDeviceToDevice, e.st), "転送（デバイス間）");
    ck(cudaMemcpy2DAsync(out->data[1], out->linesize[1], fs.d_uv, fs.uv_pitch, ts.uvBytes, ts.uvRows, cudaMemcpyDeviceToDevice, e.st), "転送（デバイス間）");
    if (chroma == CHROMA_444)
        ck(cudaMemcpy2DAsync(out->data[2], out->linesize[2], fs.d_v, fs.v_pitch, ts.uvBytes, ts.uvRows, cudaMemcpyDeviceToDevice, e.st), "転送（デバイス間）");
    ck(cudaEventRecord(fs.ready, e.st), "フレームの完了の記録");
}

// 圧縮転送の計測（1 フレーム分 = タイルの最大）を積み、kXferLogFrames フレームごとに平均をログへ
void save_encode::log_xfer_stats()
{
    if (xferFrame_.compBytes <= 0) return;
    xferSum_.compressMs += xferFrame_.compressMs;
    xferSum_.sendMs     += xferFrame_.sendMs;
    xferSum_.expandMs   += xferFrame_.expandMs;
    xferSum_.rawBytes   += xferFrame_.rawBytes;
    xferSum_.compBytes  += xferFrame_.compBytes;
    xferFrame_ = {};
    if (++xferFrames_ < kXferLogFrames) return;
    qDebug().noquote() << QString("[save_encode] 圧縮転送（%1 フレーム平均、タイルの最大）: 圧縮 %2 ms / 送出 %3 ms / 展開 %4 ms、圧縮率 %5")
                              .arg(xferFrames_)
                              .arg(xferSum_.compressMs / xferFrames_, 0, 'f', 2)
                              .arg(xferSum_.sendMs / xferFrames_, 0, 'f', 2)
                              .arg(xferSum_.expandMs / xferFrames_, 0, 'f', 2)
                              .arg(xferSum_.rawBytes / xferSum_.compBytes, 0, 'f', 2);
    xferSum_ = {};
    xferFrames_ = 0;
}
