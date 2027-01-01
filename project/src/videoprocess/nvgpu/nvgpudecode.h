#ifndef NVGPUDECODE_H
#define NVGPUDECODE_H

#include "src/videoprocess/decode_thread.h"
#include "src/videoprocess/common/xfer_codec.h"
#include "src/videoprocess/common/dovi_rpu.h"
#include "src/videoprocess/common/sent_pts.h"

#include <deque>
#include <QSet>
#include <map>
#include <memory>
#include <vector>

class nvgpudecode:public decode_thread
{
    Q_OBJECT
public:
    using decode_thread::decode_thread;
    ~nvgpudecode() override;

protected:
    bool initialized_ffmpeg() override;
    void get_decode_image() override;   // 1 本は decode_thread、タイル分割は get_multidecode_image
    const char* selectDecoder(AVCodecID id);
    void get_multidecode_image();
    void seek_to(int targetFrameNo) override;   // 1 本は decode_thread、タイル分割は high_res_seek_frame_multi
    // 終端の確かめ（タイル 0 の 1 本だけ。NVDEC 1 基）の見積もり。1 基で毎秒約 40〜50 億画素（docs/PLAN_32K.md「32K の制約」）より控えめに
    double tail_decode_pixels_per_sec() const override { return 3.0e9; }

    // ---- 開く（initialized_ffmpeg の中身）----
    bool create_display_device(bool& ctxShared);              // 表示用 GPU の FFmpeg デバイスコンテキスト（primary context）
    bool open_tile_decoder(int i, int streamIndex, int gpu);  // タイル i のデコーダ（vd に足す）
    void describe_tile_layout(AVCodecID codec);               // タイルの並び・GPU ごとの NVDEC の基数と割り振りの表示
    bool init_ready_events(bool ctxShared);                   // decode_ready / consumed のイベント

    // ---- 1 コマの下ごしらえ（単一・マルチ共通）----
    void flush_decoders() override; // decode_thread のもの ＋ 保留パケット（pending_）も捨てる
    void send_eof(int i);           // 終端: デコーダの残りを出させる
    // 1 本（タイル分割なし）の 4 つ: 残りを受け取る・送って受け取る・終わりで残りを出させる・送る（流れは decode_thread の play_single / seek_single）
    bool receive_next() override { return receive_into_slot(0); }
    bool send_video_packet() override;
    bool drain_one() override;
    // Dolby Vision プロファイル 5: 送るパケットから補正の情報（RPU）を読み、出てきたコマに pts で付ける（docs/PLAN_HDR.md 6）
    bool can_read_dovi() const override;
    void read_dovi(const AVPacket* p);
    void attach_dovi(int64_t pts);
    dovi::Reader dovi_reader_;
    std::deque<std::pair<int64_t, std::shared_ptr<const DoviParams>>> dovi_queue_;   // 送ったパケットの pts と補正（送った順）
    int dovi_misses_ = 0;                    // RPU の読めなかったパケットの数（最初の数回だけログに出す）
    void publish_frame() override { publish_decode_frame(); }
    bool collect_tile_frames(std::vector<bool>& got, std::vector<int64_t>& pts, int& got_count);   // 各タイルから 1 枚。true = 終端
    int64_t half_frame_pts() const { return VideoInfo.pts_per_frame > 1.0 ? int64_t(VideoInfo.pts_per_frame / 2.0) : 0; }   // タイル間の pts の許容差

    // デコード結果の引き渡し: NVDEC が出力したタイル（NV12 / P010）のポインタを VideoFrame に載せて GUI スレッドへ渡す
    //   （RGBA への変換は GUI スレッドの VideoEngine::upload が全解像度の画像へ直接書く）。
    //   got: 今回のラウンドで各タイルがフレームを取れたか。1 タイルでも取れていなければ中身が null なので、
    //        新しい Frame は作らず前回の Frame を再送する
    void publish_decode_frame(const std::vector<bool>* got = nullptr);

    // タイル分割の色差（全タイル共通）。4:2:0 のほかは対応する GPU だけでデコードする（decode_gpu_map.h）
    ChromaFmt   chroma_ = CHROMA_420;
    // 4:2:0 の 10bit までに入らない形式（4:2:2・4:4:4・12bit）で、映像 1 本のもの。面を SRC_CPU_PLANES として渡す
    bool        planeMode_ = false;
    int         log2cw_ = 1, log2ch_ = 1;   // 色差の間引き
    int         planeFmt_ = -1;             // planeLayout_ を作った面の形式（AVPixelFormat）
    PlaneLayout planeLayout_;
    bool tile_format_ok(const AVFrame* f);     // タイルのコマが、開いたときの形式・大きさのままか。違えば止める
    void fail_format_changed(const AVFrame* f);
    bool set_frame_planes(const AVFrame* f);   // Frame に面と読み方を載せる。読めなければ止める

    // allowCommonRetry: 終端でタイルの最後のコマが違うとき、全タイルにある一番後ろのコマへ 1 回だけシークし直す
    void high_res_seek_frame_multi(int FrameNo, bool allowCommonRetry = true);
    bool tiles_in_step() const;                                    // 全タイルが同じコマを持っているか
    static int newest_frame_in_all(const std::vector<QSet<int>>& seen);   // 全タイルに出てきた一番後ろのコマ（無ければ -1）

    // ★ 目標フレームへ届かないまま終端に当たったときの後始末。
    //   「末尾へシークしたのに画が変わらない」を避けるため、取れている
    //   最後のコマを必ず出す。原因の切り分け用に数値もログへ出す。
    void publish_seek_fallback(int targetFrameNo) override;

    // ==========================================================
    // ★ タイル間の pts 整列（順再生のまま。シークはしない）
    //
    //   *_cuvid は出力遅延がストリームごとに違うので、「各ストリームから
    //   1 枚ずつ取れた」では別フレームのタイルが混ざる。一番進んだタイル
    //   を基準に、遅れているタイルだけを前へ進める。
    //
    //   ★ 読んだパケットはデコーダではなく pending_ に積むこと。
    //     デコーダに溜めると *_cuvid の出力サーフェス（既定 25 枚）を
    //     食い潰して止まる。投入は pump_stream() だけで、入出力 1:1。
    // ==========================================================
    // atEof: 揃わなかった理由がファイルの終わり（遅れているタイルにもう読むパケットが無い）なら true
    bool align_tiles_pts(std::vector<int64_t>& pts, bool* atEof = nullptr);
    // ファイルの終わりで、遅れているタイルのデコーダに残っているコマを出させて揃える。揃えば true
    bool drain_lagging_tiles(std::vector<int64_t>& pts);

    // pending_[i] からパケットを 1 本取り出してデコーダへ入れ、
    // 出たフレームを受け取る。フレームが出たら true。
    //   ★ 送ったら必ず受け取ること（溜めるとプールが枯渇する）
    bool pump_stream(int i, std::vector<bool>& got,
                     std::vector<int64_t>& pts, int& got_count);

    // ファイルからパケットを 1 本読んで pending_ へ積む（音声はその場で処理）。
    //   ★ デコーダへは入れない。
    //   戻り値 false = EOF
    bool read_into_pending();

    // 保留パケットの破棄（flush / シーク / 終了時）
    void clear_pending();

    // ★ リングのコマを壊さない受信。tmp_frame へ受け、成功時だけ
    //   move_ref でリングへ移す（失敗しても ring は無傷）。
    //   戻り値 true = フレームが 1 枚リングへ入った。
    bool receive_into_slot(int i, int64_t* out_pts = nullptr);

    // VP9: 送ったパケットの時刻を控え、出てきたコマに付け直す（sent_pts.h）。ほかのコーデックでは何もしない
    void note_sent(int i, const AVPacket* p);
    void fix_pts(int i, AVFrame* f);
    std::vector<SentPts> sentPts_;

    // タイル間 pts 不一致の検出。false = 揃っていない（絵が割れる）。
    //   publish 側はその場合コマを出さず前フレームを再送する。
    bool check_tile_pts_mismatch();

    // 警告の連打を防ぐ
    // 警告を出してよいタイミングか。文字列を組む前にこれで弾く。
    bool warn_due();
    void warn_once_in_a_while(const QString& msg);

    // ★ 新しい絵を作れなかったとき、前の Frame をそのまま送り直す。
    //   emit しないと receve_decode_flag が返らず再生が止まるので、
    //   ハンドシェイクだけは必ず回すこと。
    void resend_last_frame();

    // ストリームごとの未投入パケット（デコーダには溜めない）
    std::vector<std::deque<AVPacket*>> pending_;

    // pending_ 1 本あたりの上限。これを超えたら揃えるのを諦める。
    //   正常時は 0〜数本しか溜まらない。
    static const int kMaxPending = 240;

    // align_tiles_pts() の空回り上限
    static const int kAlignMaxRounds = 256;

    // 各ループの空回りガード（EAGAIN で送れず受け取れもしない等）
    static const int kLoopGuard = 512;

    // 直近に警告を出したフレーム番号
    int last_warn_frame_ = -100000;

    // pts 不一致で publish を見送った連続回数。
    //   見送り続けると再生が止まるので、上限を超えたら警告して通す。
    int mismatch_skips_ = 0;
    // 表示に回らないコマを送らない（g_display_queue_busy）。次に送るコマの decode_skipped に載せる
    int  decode_skipped_ = 0;
    double  decodeCostNs_ = 0;      // 1 コマのデコードにかかる時間（刻みを受けてから送るか決めるまで。待ちは含まない。指数移動平均）
    double  decodeCostDevNs_ = 0;   // そのばらつき（平均からの差の絶対値の指数移動平均）
    bool can_skip_for_display();
    // 送ってから表示用 GPU にデータが揃うまでの時間（転送のストリームに時刻を書く処理を積んで測る。リングの段ごと）
    // readyNs = 揃った（decode_ready）時刻。expandStartNs = 表示用 GPU で戻し始めた時刻（診断。GpuWorkLog のときだけ）
    struct ReadyStamp { std::atomic<int64_t> publishNs{0}; std::atomic<int64_t> readyNs{0}; std::atomic<int64_t> expandStartNs{0}; };
    std::unique_ptr<ReadyStamp[]> readyStamps_;
    double dataLatencyNs_ = 0;    // 指数移動平均（0 = まだ測れていない）
    double dataLatencyDevNs_ = 0; // そのばらつき（平均からの差の絶対値の指数移動平均）
    void harvestDataLatency();
    void mark_expand_start();     // 診断（GpuWorkLog）: xfer_stream_ がここに来た時刻を控える（戻す仕事の始まり）
    bool xferDeferred_ = false;   // 詰めたまま渡していて、解凍は engine が行う（GpuWorkLog の名前を fetch にする）
public:
    // リング 8 段なので、リフレッシュより速い再生の最中（g_decode_skip_active）は GUI が 3 枚まで持てる
    //   （データが揃った一番新しいコマを選ぶため。デコーダはコマ N を送る前に N-2 のデータが揃うのを待つ = 3 枚あれば
    //   揃ったコマが必ず 1 枚ある）。それ以外（等倍・一時停止・コマ送りなど）は従来どおり 2 枚
    int max_decode_ahead() const override { return g_decode_skip_active.load(std::memory_order_acquire) ? 3 : 2; }
private:
    static const int kMaxMismatchSkips = 8;
    // 「終端へ届きませんでした」を出した (目標, 届いた所)。同じものはファイルごとに 1 回（終端へのシークを繰り返すたびに出ていた）
    QSet<qint64> unreached_logged_;

    // 累計の不一致回数
    int mismatch_total_ = 0;

    // ---- マルチ GPU デコード（docs/DECODE_CORE.md 8）----
    //   別 GPU のタイルは publish_decode_frame → transfer_remote で表示用 GPU へ送ってから GUI に渡す。
    //   圧縮しない: その GPU → メインメモリ（VideoDecorder::stage）→ 表示用 GPU の ring（2 段コピー）
    //   圧縮する  : XferCodec（別 GPU ごと）。詰めたまま渡せるときは展開先を Frame に載せ、差分は GUI の変換で戻す
    //   メインメモリの受け渡しは kStage 枠を順に使い、同じ枠の再利用は前回の取り込み完了（h2d_ev_）を待つ。
    //   decode_ready は xfer_stream_ の最後（表示用 GPU のタイル local_ev_ も待たせてから）で記録する
    static constexpr int kStage = 3;
    // 送り出しの深さ: 送ったコマのうちデータがまだ揃っていないのは最大この数（publish_decode_frame の最後で待つ）
    static constexpr int kReadyDepth = 2;
    std::deque<cudaEvent_t> readyFifo_;
    struct RemoteGpu {                       // 圧縮しない転送の D2H（時間は性能 HUD の「転送」）
        cudaEvent_t beg[kStage] = {};
        cudaEvent_t end[kStage] = {};
        bool        used[kStage] = {};
        double      bytes[kStage] = {};
    };
    std::map<int, AVBufferRef*> remote_ctx_;   // GPU ごとの FFmpeg デバイスコンテキスト（primary_ctx）
    std::map<int, RemoteGpu>    remote_;
    cudaStream_t xfer_stream_ = nullptr;       // 表示用 GPU の取り込みと decode_ready（非ブロッキング）
    cudaEvent_t  local_ev_[kStage] = {};       // 表示用 GPU のタイル（cuvid の出力）の完了
    cudaEvent_t  h2d_ev_[kStage]   = {};       // 枠の取り込み完了
    cudaEvent_t  h2d_beg_[kStage]  = {};       // 圧縮しない転送の取り込みの始まり（h2d_ev_ までの時間を測る）
    bool         h2d_used_[kStage] = {};
    int          stage_ = 0;
    int          xfer_fail_ = 0;   // 別 GPU のタイルの転送が続けて失敗した回数（kMaxXferFails で fail_decode）
    static constexpr int kMaxXferFails = 30;
    bool         remote_init_ = false;
    XferCodec::Algo xferAlgo_ = XferCodec::None;   // 開くときの設定
    bool            xferDelta_ = true;
    // 共有: 詰めたまま渡すコマ（VideoFrame::pending_expand）が解凍に使うので、ここで片付けてもコマが残っていれば生きている
    std::map<int, std::shared_ptr<XferCodec>> codecs_;

    AVBufferRef* remote_hw_ctx(int gpu);                    // 無ければ作る。失敗は nullptr
    bool init_remote();                                     // 初回の転送で作る
    bool packed_eligible(const AVFrame* f) const;           // 圧縮転送のタイルを詰めたまま GUI に渡せるか
    bool alloc_remote_tile(int i, AVFrame* f);              // 転送先リングと中継（要るものだけ）
    bool transfer_remote(const std::vector<int>& tiles);    // 送って decode_ready を記録
    bool transfer_compressed(const std::vector<int>& tiles, int s);
    void record_decode_ready();                             // xfer_stream_ の最後で decode_ready を記録
    void wait_slot_consumed(cudaStream_t stream);           // リングの今の枠を engine が読み終えるのを stream に待たせる
    void release_remote();

    // ---- 性能 HUD: デコード（待ち）の内訳（get_multidecode_image 1 回分の CPU 実時間 ms）----
    //   cuvid は avcodec_send_packet の中でパース〜出力コピーまで進むので、待ちはほぼ send に出る
    struct DecodeProf {
        double read = 0, xfer = 0;
        std::map<int, double> send, recv;   // GPU 番号 → ms
        void clear() { read = xfer = 0; send.clear(); recv.clear(); }
    };
    DecodeProf prof_;
    int tileGpu(int i) const { return (vd[i].gpu >= 0) ? vd[i].gpu : g_openglDeviceID; }
    void emit_decode_breakdown(double totalMs);
};

#endif // NVGPUDECODE_H
