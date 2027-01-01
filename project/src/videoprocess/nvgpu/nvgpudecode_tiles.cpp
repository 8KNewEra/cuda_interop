// nvgpudecode のうち、パケットの受け渡しとタイルどうしのコマ合わせ（docs/DECODE_CORE.md 4.3）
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
// ★ リングのコマを壊さない受信
//
//   avcodec_receive_frame() は公式に
//     "the function will always call av_frame_unref(frame)
//      before doing anything else"
//   と定められている。EAGAIN / EOF で返るときも渡した AVFrame の
//   中身は先に捨てられるので、hw_frames[ringNo] を直接渡すと
//   投機的な receive が失敗しただけで取得済みのコマが消える。
//   必ずスクラッチへ受け、成功したときだけリングへ移すこと。
// ==============================================================
bool nvgpudecode::receive_into_slot(int i, int64_t* out_pts)
{
    if (i < 0 || i >= (int)vd.size())      return false;
    AVFrame* tmp = vd[i].tmp_frame;
    if (!tmp)                              return false;

    if (!receive_decoded(vd[i].codec_ctx, tmp)) return false;   // ring は触っていない。デコードのエラーは飛ばす（decode_thread::receive_decoded）

    AVFrame* dst = vd[i].hw_frames[ringNo];
    // ★ 表示用 GPU のタイル: この枠の前のコマを engine が読み終えるまで、ffmpeg の既定ストリームの後の作業を待たせる
    //   （unref で面が ffmpeg のプールへ戻り、次のデコードの出力コピー（既定ストリーム）で上書きされうる）。
    //   engine の変換は non-blocking のストリームなので、既定ストリームとの暗黙の同期では守られない
    if ((vd[i].gpu < 0 || vd[i].gpu == g_openglDeviceID) && dst->data[0]) wait_slot_consumed(dec_stream);
    av_frame_unref(dst);                    // move_ref は dst が空であることを要求する
    av_frame_move_ref(dst, tmp);
    fix_pts(i, dst);

    if (out_pts) *out_pts = dst->best_effort_timestamp;
    return true;
}


void nvgpudecode::note_sent(int i, const AVPacket* p)
{
    if (vd[i].codec_ctx->codec_id != AV_CODEC_ID_VP9 || p->pts == AV_NOPTS_VALUE || !vp9PacketShows(p->data, p->size)) return;
    if (sentPts_.size() < vd.size()) sentPts_.resize(vd.size());
    sentPts_[size_t(i)].push(p->pts);
}

void nvgpudecode::fix_pts(int i, AVFrame* f)
{
    if (size_t(i) >= sentPts_.size()) return;
    const int64_t t = f->pts != AV_NOPTS_VALUE ? f->pts : f->best_effort_timestamp;
    if (t == AV_NOPTS_VALUE) return;
    f->pts = f->best_effort_timestamp = sentPts_[size_t(i)].take(t, f->flags & AV_FRAME_FLAG_KEY, 1);
}


// ==============================================================
// ★ 保留パケットの破棄
//   flush / シーク / 終了時に呼ぶ。残したまま flush すると、
//   シーク前のパケットをシーク後のデコーダへ入れてしまう。
// ==============================================================
void nvgpudecode::clear_pending()
{
    readyFifo_.clear();   // 送り出しの深さの待ちは取り直す（シーク・flush をまたがない）
    // ★ シーク/flush をまたいで見送り回数を持ち越さない
    mismatch_skips_ = 0;
    sentPts_.clear();

    for (auto& q : pending_) {
        while (!q.empty()) {
            AVPacket* p = q.front();
            q.pop_front();
            av_packet_free(&p);
        }
    }
}


// ==============================================================
// ★ ファイルからパケットを 1 本読んで pending_ へ積む
//
//   ★★ ここでデコーダへは入れない。★★
//     デコーダに溜めると *_cuvid の出力サーフェス（自前プール、
//     既定 25 枚）を食い潰してデコードが止まる。
//     圧縮パケットをアプリ側で持つぶんには桁違いに軽い。
//
//   音声パケットはその場で処理して積まない。
//   戻り値 false = EOF
// ==============================================================
bool nvgpudecode::read_into_pending()
{
    if (pending_.size() != vd.size()) pending_.resize(vd.size());

    int ret = read_packet();
    if (ret < 0) {
        av_packet_unref(packet);
        return false;                       // EOF（読めない失敗は read_packet が fail_decode 済み）
    }

    if (packet->stream_index == audio_stream_index) {
        get_decode_audio();
        av_packet_unref(packet);
        return true;
    }

    for (int i = 0; i < (int)vd.size(); i++) {
        if (packet->stream_index != vd[i].stream_index) continue;

        if ((int)pending_[i].size() >= kMaxPending) {
            // ★ ここまで溜まるのは揃えられていない証拠。放っておくと
            //   メモリが伸び続けるので、一番古いものから落とす。
            //   落とした区間は、そのタイルだけ次のキーフレームまで崩れる。
            warn_once_in_a_while(
                QString("[nvgpudecode] tile%1 の保留パケットが上限 %2 に達しました")
                    .arg(i).arg(kMaxPending));
            AVPacket* old = pending_[i].front();
            pending_[i].pop_front();
            av_packet_free(&old);
        }

        AVPacket* clone = av_packet_clone(packet);
        if (clone) pending_[i].push_back(clone);
        else       warn_ffmpeg("av_packet_clone", AVERROR(ENOMEM));   // そのタイルだけ 1 パケット欠ける
        break;
    }

    av_packet_unref(packet);
    return true;
}


// ==============================================================
// ★ pending_[i] から 1 本取り出してデコーダへ入れ、出た絵を受け取る
//
//   ★ 送ったら必ず受け取ること（入出力 1:1）。
//     受け取らずに溜めると cuvid の出力プールが枯渇する。
//   ★ EAGAIN でパケットを捨てないこと。捨てるとそのタイルだけ
//     フレームが欠けて、以降ずっとタイル間がずれる。
//     （これが元々のズレの原因だった）
//
//   戻り値 true = このストリームからフレームが 1 枚出た
// ==============================================================
bool nvgpudecode::pump_stream(int i, std::vector<bool>& got,
                              std::vector<int64_t>& pts, int& got_count)
{
    if (i < 0 || i >= (int)pending_.size() || pending_[i].empty()) return false;

    AVPacket* p = pending_[i].front();

    QElapsedTimer tm;   // 性能 HUD の内訳（prof_）
    tm.start();
    int r = avcodec_send_packet(vd[i].codec_ctx, p);
    prof_.send[tileGpu(i)] += tm.nsecsElapsed() / 1e6;

    if (r == AVERROR(EAGAIN)) {
        // 出力キューが満杯。1 枚受け取って空けてから送り直す。
        // ★ ここで pending_ から取り除かないこと（＝捨てない）
        tm.restart();
        const bool ok = receive_into_slot(i, &pts[i]);
        prof_.recv[tileGpu(i)] += tm.nsecsElapsed() / 1e6;
        if (ok) {
            if (!got[i]) { got[i] = true; got_count++; }
            return true;
        }
        return false;
    }

    // 送れたので保留から外す
    if (r == 0) note_sent(i, p);
    pending_[i].pop_front();
    av_packet_free(&p);

    if (r < 0) {   // 壊れたパケット等。捨てて続ける（次のキーフレームで戻る）。EOF は終端の後の送り込みなので黙る
        if (r != AVERROR_EOF) warn_ffmpeg("avcodec_send_packet", r);
        return false;
    }

    tm.restart();
    const bool ok = receive_into_slot(i, &pts[i]);
    prof_.recv[tileGpu(i)] += tm.nsecsElapsed() / 1e6;
    if (ok) {
        if (!got[i]) { got[i] = true; got_count++; }
        return true;
    }
    return false;                           // まだ出力遅延の途中
}


// ==============================================================
// ★ 警告の連打を防ぐ
//   同じ原因で毎フレーム出すと、肝心のログが流れて読めなくなる。
// ==============================================================
// ★ 呼び出し側は必ず warn_due() で先に判定すること。
//   文字列は呼ばれた時点で組み立てられるので、ここで間引いても
//   QString::arg() の確保は毎フレーム走ってしまう。
//   揃わないフレームが続くときは、まさにその確保が重なる。
bool nvgpudecode::warn_due()
{
    const int d = Frame.FrameNo - last_warn_frame_;
    return (d <= -60 || d >= 60);
}

void nvgpudecode::warn_once_in_a_while(const QString& msg)
{
    if (!warn_due()) return;
    last_warn_frame_ = Frame.FrameNo;
    qWarning().noquote() << msg;
}

// ★ 新しい絵が作れないときは前の Frame を送り直す。
//   in-flight を数えるのを忘れないこと。emit ごとに GUI から
//   receve_decode_flag が返って減算されるので、ここで足さないと
//   カウンタが下振れし、リング追い越しの検出が効かなくなる。
void nvgpudecode::resend_last_frame()
{
    if (!Frame.tile_data[0][0] && !Frame.d_plane[0]) return;
    ++inflight_frames;
    emit send_decode_image(Frame, true, video_reverse_flag);
}

// ==============================================================
// ★ タイル間の pts を揃える（max 基準・順再生のまま）
//
//   一番進んでいるタイルを基準に、「遅れているタイルだけ」を前へ進める。
//   シークはしない。
//
//   進め方は 2 段階:
//     ① デコーダ内部に溜まっている出力をまず引き出す
//        （出力遅延の差ぶんは、これだけで追いつく）
//     ② それでも足りなければ、そのストリームの pending_ から
//        パケットを入れて進める
//
//   ★ 他のタイルには触らない。全員へ一斉に送ると全員が進むので
//     差が縮まらない。読んだパケットは pending_ に積むだけで、
//     デコーダへは入れない（プールを食わない）。
//
//   ★ 揃っている間のコストは int64 の比較 N 回だけで、そのまま return する。
// ==============================================================
bool nvgpudecode::align_tiles_pts(std::vector<int64_t>& pts, bool* atEof)
{
    if (atEof) *atEof = false;
    const int N = (int)vd.size();
    if (N <= 1) return true;
    if ((int)pending_.size() != N) pending_.resize(N);

    const int64_t tol = half_frame_pts();   // 許容誤差は半フレーム

    std::vector<bool> dummy_got(N, true);   // ここでは got を進めない
    int dummy_count = N;                    // pump_stream の参照引数を埋めるだけ

    for (int round = 0; round < kAlignMaxRounds; round++) {

        // ---- 基準 = 一番進んでいるタイル（max）----
        int64_t target = AV_NOPTS_VALUE;
        for (int i = 0; i < N; i++) {
            if (pts[i] == AV_NOPTS_VALUE) continue;
            if (target == AV_NOPTS_VALUE || pts[i] > target) target = pts[i];
        }
        if (target == AV_NOPTS_VALUE) return false;   // 1 枚も取れていない

        bool aligned   = true;
        bool advanced  = false;
        bool need_read = false;

        for (int i = 0; i < N; i++) {
            if (pts[i] != AV_NOPTS_VALUE && pts[i] + tol >= target) continue;

            // ① デコーダ内部の出力遅延ぶんを引き出す
            //   ★ 投機的に進めるので receive_into_slot を使うこと。
            //     直接 receive すると失敗時に取得済みのコマが消える。
            while (pts[i] == AV_NOPTS_VALUE || pts[i] + tol < target) {
                if (!receive_into_slot(i, &pts[i])) break;
                advanced = true;
            }

            // ② 足りなければ、このストリームにだけパケットを入れて進める
            int spin = 0;
            while ((pts[i] == AV_NOPTS_VALUE || pts[i] + tol < target) &&
                   !pending_[i].empty() && spin < kLoopGuard) {
                if (pump_stream(i, dummy_got, pts, dummy_count)) advanced = true;
                spin++;
            }

            if (pts[i] == AV_NOPTS_VALUE || pts[i] + tol < target) {
                aligned = false;
                if (pending_[i].empty()) need_read = true;
            }
        }

        if (aligned) return true;

        // 追いつかせる材料が無いなら読み足す（pending_ に積むだけ）
        if (need_read) {
            if (!read_into_pending()) {   // EOF
                if (atEof) *atEof = true;
                return false;
            }
            continue;
        }

        if (!advanced) return false;        // これ以上進めない
    }

    return false;
}

bool nvgpudecode::drain_lagging_tiles(std::vector<int64_t>& pts)
{
    const int N = (int)vd.size();
    const int64_t tol = half_frame_pts();
    int64_t target = AV_NOPTS_VALUE;
    for (int i = 0; i < N; i++)
        if (pts[i] != AV_NOPTS_VALUE && (target == AV_NOPTS_VALUE || pts[i] > target)) target = pts[i];
    if (target == AV_NOPTS_VALUE) return false;

    bool aligned = true;
    for (int i = 0; i < N; i++) {
        if (pts[i] != AV_NOPTS_VALUE && pts[i] + tol >= target) continue;
        send_eof(i);   // 2 回目以降は AVERROR_EOF が返るだけ。次のシークの flush で戻る
        while (pts[i] == AV_NOPTS_VALUE || pts[i] + tol < target) {
            if (!receive_into_slot(i, &pts[i])) break;   // 受け取れなければ枠は前のまま
        }
        if (pts[i] == AV_NOPTS_VALUE || pts[i] + tol < target) aligned = false;
    }
    return aligned && tiles_in_step();
}


// リングの今の枠で、全タイルが同じコマ（半フレーム以内）を持っているか（ログは出さない。出すのは check_tile_pts_mismatch）
bool nvgpudecode::tiles_in_step() const
{
    const int64_t base = vd[0].hw_frames[ringNo]->best_effort_timestamp;
    for (int i = 1; i < (int)vd.size(); i++) {
        const int64_t p = vd[i].hw_frames[ringNo]->best_effort_timestamp;
        if (base == AV_NOPTS_VALUE || p == AV_NOPTS_VALUE || std::llabs(p - base) > half_frame_pts()) return false;
    }
    return true;
}

// 全タイルに出てきたコマのうち一番後ろの番号（無ければ -1）
int nvgpudecode::newest_frame_in_all(const std::vector<QSet<int>>& seen)
{
    int newest = -1;
    for (int f : std::as_const(seen[0])) {
        bool inAll = true;
        for (size_t i = 1; i < seen.size() && inAll; i++) inAll = seen[i].contains(f);
        if (inAll && f > newest) newest = f;
    }
    return newest;
}

// ==============================================================
// ★ タイル間 pts 不一致の検出
//
//   align_tiles_pts() で揃えているので通常は出ない。
//   出た場合は「同じ表示フレームに別の絵のタイルが混ざっている」ので、
//   絵が割れる。再発を取り逃がさないための保険。
// ==============================================================
bool nvgpudecode::check_tile_pts_mismatch()
{
    const int N = (int)vd.size();
    if (N <= 1) return true;

    const int64_t tol = half_frame_pts();
    const int64_t base = vd[0].hw_frames[ringNo]->best_effort_timestamp;

    for (int i = 1; i < N; i++) {
        const int64_t p = vd[i].hw_frames[ringNo]->best_effort_timestamp;
        const int64_t d = (p > base) ? (p - base) : (base - p);
        if (d > tol) {
            mismatch_total_++;
            // ★ warn_once_in_a_while は間引きが強すぎてこの検出を隠すので使わない
            if (mismatch_total_ <= 10 || (mismatch_total_ % 100) == 0) {
                qWarning().noquote()
                    << QString("[nvgpudecode] TILE PTS MISMATCH tile%1 pts=%2 vs tile0=%3 "
                               "(%4 frames) FrameNo=%5 累計=%6")
                           .arg(i).arg(p).arg(base)
                           .arg((double)(p - base) / VideoInfo.pts_per_frame, 0, 'f', 1)
                           .arg(Frame.FrameNo).arg(mismatch_total_);
            }
            return false;
        }
    }
    return true;
}
