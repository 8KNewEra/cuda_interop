// nvgpudecode のうち、シーク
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

//高精度シーク: 1 本は decode_thread（CPU デコードと共通）、タイル分割はここ（目標を範囲に収める・UI を止めるのは decode_thread::high_res_seek_frame）
void nvgpudecode::seek_to(int targetFrameNo)
{
    if (vd.size() > 1) high_res_seek_frame_multi(targetFrameNo);
    else decode_thread::seek_to(targetFrameNo);
}

//高精度シークマルチストリーム
void nvgpudecode::high_res_seek_frame_multi(int targetFrameNo, bool allowCommonRetry){
    const int N = (int)vd.size();
    if ((int)pending_.size() != N) pending_.resize(N);
    // タイルごとに、このシークで出てきたコマの番号（終端でタイルのコマがそろわないとき、全タイルにある一番後ろを探す）
    std::vector<QSet<int>> seen(N);
    auto note = [&](int i, int64_t p) {
        if (p != AV_NOPTS_VALUE && VideoInfo.pts_per_frame > 0.0) seen[i].insert(pts_to_frame(p));
    };

    flush_decoders();
    begin_seek_audio();
    seek_file(vd[0].stream_index, frame_to_pts(targetFrameNo), AVSEEK_FLAG_BACKWARD);

    // 1 つ手前のコマ（コマ戻し用。最初は目標の 1 つ前）
    int FrameNo = std::max(0, targetFrameNo - 1);

    while(!thread_stop_flag){
        std::vector<bool>    got_frame(N, false);
        std::vector<int64_t> pts(N, AV_NOPTS_VALUE);
        int got_count = 0;
        const bool eof = collect_tile_frames(got_frame, pts, got_count);
        for (int i = 0; i < N; i++) if (got_frame[i]) note(i, pts[i]);

        // -------------------------------------------------------------
        // ★ 終端では各デコーダが出力遅延ぶんのコマを抱えている
        //
        //   ファイルを読み切っても、*_cuvid の中には最後の数コマが残って
        //   いる（実測 3 コマ）。1 枚だけ受け取って終わると、そのぶん手前で
        //   止まる（実測: target=433 に対して全タイル 430 で停止）。
        //   ここで各タイルを「目標に届く」か「空になる」まで引き切る。
        //
        //   ★ 外側のループで少しずつ引き出す形にしてはいけない。
        //     リングの段は publish_decode_frame() でしか進まないので、
        //     全タイルが揃わないラウンドが 1 度でも挟まると、先に空へ
        //     なったタイルだけ古い絵が残って pts が食い違う。結果、
        //     1 ラウンドで止めるより手前へ戻る（実測: 2355 -> 2350）。
        //     引き切るのはこの 1 箇所で完結させること。
        //
        //   ★ 取得済みのタイルも対象にしてよい。receive_into_slot() は
        //     失敗時にリングを触らないので、空振りしても壊れない。
        // -------------------------------------------------------------
        //   ★ ここで一度に数コマ進むため、1 コマ戻しの行き先を
        //     「前ラウンドの番号」で済ませられない。タイル 0 が実際に
        //     通過したコマを控えておく（実測: 433 まで引き切ったのに
        //     戻し先が 429 のまま残っていた）。
        bool drain_tracked_back = false;
        if (eof) {
            // ★ 番号の算出は pts_to_frame() に通す。全タイルが同じ
            //   pts_per_frame を通るので、タイル間の関係は崩れない。
            const double ppf = VideoInfo.pts_per_frame;
            for (int i = 0; i < N; i++) {
                // 目標に届いているならそれ以上進めない（行き過ぎ防止）
                auto reached = [&] {
                    return got_frame[i] && ppf > 0.0 && pts[i] != AV_NOPTS_VALUE && pts_to_frame(pts[i]) >= targetFrameNo;
                };
                auto took = [&](int64_t before) {               // 1 コマ受け取った（before = 上書き前の位置）
                    note(i, pts[i]);
                    if (i == 0 && before != AV_NOPTS_VALUE && ppf > 0.0) {
                        back1FrameNo = pts_to_frame(before);
                        drain_tracked_back = true;
                    }
                };
                // ★ 先に、読んだだけでまだ渡していないパケット（pending_）を渡し切る。
                //   デコーダの遅れがタイルで違うと（片方だけ B フレームがある等）、遅れの大きいタイルのためにファイルの終わりまで
                //   読んだとき、ほかのタイルのパケットがここに残っている。渡す前に終わりを知らせる（send_eof）と、それきり
                //   受け付けられず最後の数コマが出ない（2026-12-24。範囲の末尾へのシークで 左 599・右 597 → 前のコマへ戻った）
                for (int spin = 0; !reached() && !pending_[i].empty() && spin < kLoopGuard; spin++) {
                    const int64_t before = pts[i];
                    if (pump_stream(i, got_frame, pts, got_count)) took(before);
                }
                if (reached()) continue;                        // 残りのパケットは、続きの再生で渡す
                send_eof(i);
                while (!reached()) {
                    const int64_t before = pts[i];
                    if (!receive_into_slot(i, &pts[i])) break;   // デコーダが空
                    if (!got_frame[i]) { got_frame[i] = true; got_count++; }
                    took(before);
                }
            }
        }

        // ★ シーク直後はタイル間のずれが一番出やすい。ここで必ず揃える。
        //   flush 直後なので各デコーダは空から始まっており、通常は揃う。
        align_tiles_pts(pts);
        for (int i = 0; i < N; i++) note(i, pts[i]);

        //フレーム番号記憶
        //   ★ ドレインで実際の 1 つ手前を掴めた場合はそちらを優先する。
        if (!drain_tracked_back) back1FrameNo = FrameNo;
        FrameNo = pts_to_frame(vd[0].hw_frames[ringNo]->best_effort_timestamp);

        //ターゲットフレームの番号かどうか判定（番号はタイル 0 のもの。終端でほかのタイルが届いていなければ、下でそろうコマを探す）
        if(targetFrameNo<=FrameNo && (!eof || tiles_in_step())){
            finish_seek_audio();
            publish_decode_frame(&got_frame);
            break;
        }

        if (eof) {
            // ★ タイルごとに最後のコマが違う（終わりが壊れていて、残ったコマがタイルで違う。B フレームの置き方は絵柄で変わる）。
            //   このまま出すと絵が割れるので publish 側が前のコマを送り直し、終端へのシークが効かなかった
            //   （2026-12-17。2×1 の素材で左 590・右 592 → 画面が動かない）。全タイルにある一番後ろのコマへシークし直す（1 回だけ）
            if (allowCommonRetry && !tiles_in_step()) {
                const int common = newest_frame_in_all(seen);
                if (common >= 0 && common < targetFrameNo) {
                    const qint64 key = (qint64(targetFrameNo) << 32) | quint32(0x80000000u | quint32(common));
                    if (!unreached_logged_.contains(key)) {
                        unreached_logged_.insert(key);
                        qDebug().noquote() << QString("[nvgpudecode] 終端でタイルのコマがそろわないので、全タイルにある最後のコマへ target=%1 → %2")
                                                  .arg(targetFrameNo).arg(common);
                    }
                    high_res_seek_frame_multi(common, false);
                    return;
                }
            }
            // ★ 目標へ届かないまま終端。黙って抜けると
            //   「末尾へシークしたのに画が変わらない」になるので、
            //   取れている最後のコマを出す。
            finish_seek_audio();
            publish_seek_fallback(targetFrameNo);
            break;
        }
    }
}

// =============================================================================
// ★ 届かなかったシークの後始末
//
//   ここへ来るのは end_range_framesNo が実際の最終フレームより後ろを
//   指しているとき。取れている最後のコマを出せば、スライダーは
//   publish_decode_frame() の中で実在する位置へ吸い付く。
//
//   原因（fps / pts_per_frame の取り違え か、ファイル側の尺の不一致）を
//   切り分けられるよう、判断に要る数値を 1 行にまとめて出しておく。
// =============================================================================
void nvgpudecode::publish_seek_fallback(int targetFrameNo)
{
    // まだ 1 枚も送っておらず、取れているコマも無い = デコードできるコマが無い（開いたまま待ち続けない）
    if (!Frame.tile_data[0][0] && !Frame.d_plane[0]) {
        for (const auto& d : vd) {
            if (!d.hw_frames[ringNo] || !d.hw_frames[ringNo]->data[0]) { fail_no_frame(); return; }
        }
    }

    const int64_t ts   = vd[0].hw_frames[ringNo]->best_effort_timestamp;
    const double  ppf  = VideoInfo.pts_per_frame;
    const int     from = (ppf > 0.0 && ts != AV_NOPTS_VALUE) ? pts_to_frame(ts) : -1;

    // タイル別の到達位置。ここがバラバラなら出力遅延の差、
    // 揃っていればファイル側にそのコマが無い（または届く前に止まっている）。
    if (unreached_logged_.contains((qint64(targetFrameNo) << 32) | quint32(from))) { publish_decode_frame(); return; }
    unreached_logged_.insert((qint64(targetFrameNo) << 32) | quint32(from));

    QString tiles;
    for (int i = 0; i < (int)vd.size(); i++) {
        const int64_t t = vd[i].hw_frames[ringNo]->best_effort_timestamp;
        tiles += QString(" t%1=%2").arg(i)
                     .arg((ppf > 0.0 && t != AV_NOPTS_VALUE) ? pts_to_frame(t) : -1);
    }

    qWarning().noquote() << QString(
        "[nvgpudecode] 終端へ届きませんでした"
        " target=%1 reached=%2 last_pts=%3"
        " end_range=%4 max=%5 pts_per_frame=%6 fps=%7%8")
        .arg(targetFrameNo).arg(from).arg((qlonglong)ts)
        .arg(VideoInfo.end_range_framesNo).arg(VideoInfo.max_framesNo)
        .arg(ppf).arg(VideoInfo.fps).arg(tiles);

    publish_decode_frame();
}
