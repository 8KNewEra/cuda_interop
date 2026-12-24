// save_encode のうち、映像のエンコーダのスレッド（NVENC へ渡して書き込む）と、枠の空き待ち
#include "src/videoprocess/encode/save_encode.h"
#include "src/videoprocess/encode/save_encode_common.h"
#include <QDebug>
#include <cmath>

// ==============================================================
// エンコーダスレッド
// ==============================================================
void save_encode::start_encoder_threads()
{
    for (int i = 0; i < (int)ve.size(); i++) {
        ve[i]->th = std::thread(&save_encode::encoder_loop, this, i);
    }
}

void save_encode::stop_encoder_threads()
{
    // キューの末尾に eos を積む（投入済みフレームは全部処理されてから終わる）
    for (auto& e : ve) {
        if (!e->th.joinable()) continue;
        {
            std::lock_guard<std::mutex> lk(e->mtx);
            EncodeJob j;
            j.eos = true;
            e->jobs.push(j);
        }
        e->job_cv.notify_one();
    }

    for (auto& e : ve) {
        if (e->th.joinable()) e->th.join();
    }

    qDebug() << "[save_encode] encoder threads joined";
}

void save_encode::encoder_loop(int idx)
{
    ck(cudaSetDevice(g_openglDeviceID), "GPU の選択");   // event / stream は全て primary 側に作ってある

    // ==========================================================
    // ★ フォアグラウンド依存を切る
    //    Windows のフォアグラウンドブーストに左右されないよう、
    //    スレッド優先度を明示的に固定し MMCSS に登録する。
    //    （これが無いと別ウィンドウを前面に出したとき fps が落ちる）
    // ==========================================================
#ifdef _WIN32
    SetThreadPriority(GetCurrentThread(), kEncoderThreadPriority);
    MmcssScope mmcss(L"Pro Audio", AVRT_PRIORITY_HIGH);
#endif

    VideoEncoder& enc = *ve[idx];

    for (;;)
    {
        EncodeJob job;
        {
            std::unique_lock<std::mutex> lk(enc.mtx);
            enc.job_cv.wait(lk, [&]{ return !enc.jobs.empty(); });
            job = enc.jobs.front();
            enc.jobs.pop();
        }

        // ---------------- 終了処理 ----------------
        if (job.eos) {
            int ret = avcodec_send_frame(enc.codec_ctx, nullptr);
            if (ret < 0 && ret != AVERROR_EOF)
                fail(QStringLiteral("GPU %1: エンコーダのエラー（%2）").arg(enc.dev).arg(av_err_text(ret)));
            drain_video_encoder(enc);          // EOF まで吐き切る
            break;
        }

        FrameSlot& fs = enc.hw_frames[job.slot];

        // ---------------- GPUコピー完了待ち ----------------
        // ★ここが各エンコーダ並列。メインスレッドは既に次フレームの変換に入っている。
        const cudaError_t syncErr = cudaEventSynchronize(fs.ready);
        if (syncErr != cudaSuccess)
            fail(QStringLiteral("GPU %1: 処理エラー（%2）").arg(enc.dev).arg(QString::fromUtf8(cudaGetErrorString(syncErr))));

        AVFrame* f = fs.frame;
        f->pts = job.pts;

        // ---------------- NVENC へ投入 ----------------
        bool sent = false;
        int  spin = 0;
        for (;;)
        {
            int ret = avcodec_send_frame(enc.codec_ctx, f);

            if (ret == 0) { sent = true; break; }

            if (ret == AVERROR(EAGAIN)) {
                // NVENC の入力サーフェスが埋まっている → packet を回収して空ける
                drain_video_encoder(enc);
                if (++spin > 64) {
                    std::this_thread::sleep_for(std::chrono::microseconds(200));
                    spin = 0;
                }
                continue;
            }

            qDebug() << "[enc" << idx << "] send_frame error:" << ret;
            fail(QStringLiteral("GPU %1: エンコーダのエラー（%2）").arg(enc.dev).arg(av_err_text(ret)));
            break;
        }

        // ---------------- slot をワーカーの手から離す ----------------
        // ★ 送出の成否にかかわらずここで落とす。
        //   以降その slot を守るのは AVFrame の参照カウントだけ。
        //   送出できなかった場合は ref を取られていないので即座に空きになる。
        {
            std::lock_guard<std::mutex> lk(enc.mtx);
            enc.hw_frames[job.slot].submitted_to_worker = false;
        }
        enc.slot_cv.notify_all();

        if (!sent)
            continue;

        // ---------------- 出せる packet を回収 ----------------
        drain_video_encoder(enc);
    }
}

//映像フレームドレイン（ワーカースレッド内でのみ呼ぶ）
void save_encode::drain_video_encoder(VideoEncoder& enc)
{
    AVPacket* pkt = enc.pkt;

    for (;;) {
        int ret = avcodec_receive_packet(enc.codec_ctx, pkt);

        if (ret == 0) {
            av_packet_rescale_ts(pkt,
                                 enc.codec_ctx->time_base,
                                 enc.stream->time_base);

            pkt->stream_index = enc.stream->index;

            {
                // ★ 自分のファイルへ書く。1 ファイル構成では全タイルが
                //   同じものを指すので、ロックは共通で取る。
                QMutexLocker locker(&muxMutex);
                int wret = av_interleaved_write_frame(enc.fmt, pkt);
                if (wret < 0) {
                    qDebug() << "write_frame error:" << wret << av_err_text(wret);
                    fail(write_error_text(wret));   // ディスクの空き不足など。呼び出し側が止める
                }
            }

            av_packet_unref(pkt);

            // ★ packet が出た = NVENC が入力フレームの参照を離した
            //    → その slot を1つ解放してメインスレッドに通知
            release_slot(enc);
            continue;
        }

        if (ret == AVERROR(EAGAIN) || ret == AVERROR_EOF) {
            av_packet_unref(pkt);
            break;
        }

        qDebug() << "receive_packet error:" << ret;
        fail(QStringLiteral("GPU %1: エンコーダのエラー（%2）").arg(enc.dev).arg(av_err_text(ret)));
        av_packet_unref(pkt);
        break;
    }
}

// ==============================================================
// slot 占有制御（★前フレーム上書き防止の中核）
//
//   この slot が空いている条件は次の2つ。両方満たすまで待つ。
//     1) ワーカーがこの slot を送出済み
//        （= cudaEventSynchronize(ready) を抜けて send_frame を終えた）
//     2) NVENC がこの AVFrame の参照を離した（ref_count == 1）
//   出力パケットの順・1 フレーム = 1 パケットを仮定しないので、B フレームや複数パケットでも崩れない
// ==============================================================
void save_encode::wait_slot_free(VideoEncoder& enc, int slot)
{
    std::unique_lock<std::mutex> lk(enc.mtx);

    const auto slot_free = [&]{
        FrameSlot& fs = enc.hw_frames[slot];
        if (fs.submitted_to_worker) return false;
        return frame_is_unreferenced(fs.frame);
    };

    // 取りこぼし通知があっても進まないよう、待ち続けつつ定期的に警告する。
    // （ここで打ち切って進むと画が壊れるので、絶対に抜けない）
    //
    // ★ 詰まったときにどちらの条件で止まっているか分かるようログを出す。
    //     in_worker=true  -> ワーカーが送出前（GPUコピー待ち等）
    //     refcnt   >1     -> NVENC がまだ入力を掴んでいる
    //                        （= ring が hold_max に対して小さい）
    while (!enc.slot_cv.wait_for(lk, std::chrono::seconds(5), slot_free)) {
        const FrameSlot& fs = enc.hw_frames[slot];
        const int refcnt = (fs.frame && fs.frame->buf[0])
                               ? av_buffer_get_ref_count(fs.frame->buf[0]) : -1;

        qWarning() << "[save_encode] wait_slot_free still waiting."
                   << " slot ="      << slot
                   << " in_worker =" << fs.submitted_to_worker
                   << " refcnt ="    << refcnt
                   << " b_frames ="  << b_frames_
                   << " async ="     << async_depth_
                   << " surfaces ="  << nvenc_surfaces_
                   << " ring ="      << encodeRingSize
                   << " submitted =" << (qulonglong)enc.submitted
                   << " completed =" << (qulonglong)enc.completed;

        if (enc.completed == 0) {
            qWarning() << "   -> packet が1本も出ていない。原因は2つのどちらか:"
                       << "\n      (1) ring <= NVENC の入力サーフェス数"
                          " -> コンストラクタの nvenc_surfaces_ の式"
                          " (3 * frameIntervalP + 12) の係数/切片を上げる"
                       << "\n      (2) b_frames が NVENC の上限を超えている"
                          " -> nvenc_max_bframes() の表を下げる"
                          " (av1=7 / hevc=5 / h264=4)";
        }
    }
}

void save_encode::submit_job(VideoEncoder& enc, int slot, int64_t pts)
{
    {
        std::lock_guard<std::mutex> lk(enc.mtx);
        EncodeJob j;
        j.slot = slot;
        j.pts  = pts;
        j.eos  = false;
        enc.jobs.push(j);
        enc.hw_frames[slot].submitted_to_worker = true;   // ★
        enc.submitted++;
    }
    enc.job_cv.notify_one();
}

// パケットを1本回収した＝NVENCが入力refを離した可能性がある、の通知
void save_encode::release_slot(VideoEncoder& enc)
{
    {
        std::lock_guard<std::mutex> lk(enc.mtx);
        enc.completed++;                 // 統計用
    }
    enc.slot_cv.notify_all();            // ★ ref_count が下がったので再評価させる
}
