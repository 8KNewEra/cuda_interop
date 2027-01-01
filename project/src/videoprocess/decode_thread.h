#ifndef DECODE_THREAD_H
#define DECODE_THREAD_H

#include <QThread>
#include <QObject>
#include <QMutex>
#include <QVariantList>
#include <QHash>
#include <QByteArray>

#include <atomic>
#include <cmath>
#include <algorithm>
#include <vector>
#include <cuda_runtime.h>
#include <QDebug>
#include "src/main/__global__.h"
class audio_decode;

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/hwcontext.h>
#include "libswresample/swresample.h"
}

struct VideoDecorder {
    AVCodecContext* codec_ctx = nullptr;
    int stream_index=0;
    const AVCodec* decoder;
    std::vector<AVFrame*> hw_frames;

    // ★ 受信用スクラッチ（NVDEC 経路のみ）。
    //   avcodec_receive_frame() は失敗時も必ず先に av_frame_unref する。
    //   hw_frames を直接渡すと EAGAIN だけで取得済みのコマが消えるので、
    //   ここへ受けて成功時だけ move_ref する（receive_into_slot）。
    AVFrame* tmp_frame = nullptr;

    // マルチ GPU デコード（NVDEC 経路のみ。docs/DECODE_CORE.md 8）
    //   gpu: デコードする GPU（-1 = 表示用 GPU）。別 GPU のタイルは表示用 GPU 上の ring（hw_frames と同じ段数）へ
    //   送ってから GUI に渡す（圧縮転送で詰めたまま渡すときは XferCodec の展開先を使うので空）。
    //   stage は圧縮しない転送の中継（ページ固定、nvgpudecode::kStage 枠）。[面] の順は VideoFrame::tile_data と同じ
    int gpu = -1;
    std::vector<uint8_t*> ring[3];
    size_t ringPitch[3] = {};
    std::vector<uint8_t*> stage[3];
    size_t stageRowBytes = 0;   // 1 行のバイト数（色差の面も同じ。幅は偶数）
    int    stageRows = 0;       // Y の行数
};

class decode_thread : public QObject {
    Q_OBJECT

public:
    explicit decode_thread(QString FilePath,QObject *parent = nullptr);
    ~decode_thread() override;

    // 素材の種類（SourceKind）と色の範囲（SourcePrim）を、開いているファイルの情報（DecodeInfo）に当てる。GUI スレッドから。次に変換するコマから効く
    static void apply_source_kind();

    // ★ GUIスレッドが書き、デコードスレッドが読むので atomic 必須。
    //   非atomicだとループ内でキャッシュされ、状態遷移が見えない。
    std::atomic<int>  encode_state{STATE_NOT_ENCODE};
    std::atomic<bool> back1frame_flag{false};

signals:
    void send_decode_image(VideoFrame Frame,bool pause,bool reverse);
    void send_slider_info();
    void finished();
    void decode_end();
    void decode_error(QString error);
    void transfer_uncompressed();   // 転送の圧縮を準備できず、圧縮なしに切り替えた（ファイルごとに 1 回）
    void heavy_process_signal(bool flag);
    // 性能 HUD: 通常の再生で 1 フレームのデコードにかかった時間（get_decode_image の実時間。ms）
    void decode_time_ms(double ms);
    // 性能 HUD（マルチ GPU デコード。値の意味は docs/DECODE_CORE.md 8.9）
    void transfer_time_ms(double ms, double gbps);
    void transfer_codec_stats(double ratio, double compressMs, double expandMs);
    void transfer_expand_parts(double fetchMs, double decompMs, double invMs);
    void decode_breakdown(QVariantList parts);   // [{key, label, ms}]（HUD の行の順）

public slots:
    void sliderPlayback(int value);
    void slider_range_end(int value);
    void slider_range_start(int value);
    void resumePlayback();
    void pausePlayback();
    void reversePlayback();
    void back1frame();
    void go1frame();
    void high_res_sliderPlayback(int value);
    void startProcessing();
    void stopProcessing();
    void processFrame();
    void receve_decode_flag();

protected:
    enum DecodeState {
        STATE_DECODE_READY,
        STATE_DECODING,
        STATE_WAIT_DECODE_FLAG
    };

    //デコード周り
    virtual bool initialized_ffmpeg()=0;
    // 再生の 1 コマ。既定は 1 本の動画（NVDEC はタイル分割のとき自分のものへ分ける）
    virtual void get_decode_image();
    // 表示の計測: 送る直前に Frame へ刻み・デコード開始・送出の時刻を写す（通常の再生の送出だけ）
    void stamp_frame_times() {
        Frame.t_tick_ns         = cur_tick_ns_;
        Frame.t_decode_begin_ns = cur_decode_begin_ns_;
        Frame.t_emit_ns         = mono_now_ns();
    }
    int64_t cur_tick_ns_ = 0, cur_decode_begin_ns_ = 0;   // processFrame がデコードを始めたときの値
    // 高精度シーク: 目標を範囲に収め、重い間は UI を止めて seek_to へ
    void high_res_seek_frame(int targetFrameNo, bool heavy_UI_flag);
    // 目標のコマまでデコードして送る。既定は 1 本の動画（NVDEC はタイル分割のとき自分のものへ分ける）
    virtual void seek_to(int targetFrameNo);

    // ---- 再生・シークの共通部分（全デコーダ）----
    // シークの目標を範囲に収める。範囲の外は、再生中なら反対の端へ回り込み、止まっているならその端で止まる
    int  clamp_seek_target(int targetFrameNo) const;
    // 次の 1 コマの前に: スライダーが動いた・逆再生ならシークし、順再生で範囲の終わりを越えるなら先頭へ。
    //   false = 範囲の端で high_res_seek_frame が 1 コマ送ったので、このコマは何もしない
    bool prepare_next_frame();
    // 映像・音声のデコーダを flush する（NVDEC は読み足して保留しているパケットも捨てる）
    virtual void flush_decoders();

    // ---- 1 本の動画の再生・シーク（CPU の 2 つと NVDEC の 1 本で共通。docs/DECODE_CORE.md 3.1）----
    //   経路で違うのは下の 5 つだけ。既定は FFmpeg のソフトウェアデコード（cpudecode）、NVDEC が上書きする
    enum class Step {
        Frame,     // 受け取れた（リングの今の枠 vd[0].hw_frames[ringNo]）
        FileEnd,   // ファイルの終わりで、デコーダにも残っていない
        Stopped,   // 閉じる途中・続けられない失敗（fail_decode 済み）
    };
    Step decode_one_frame(bool withAudio);   // 1 コマ受け取れるまで読む。withAudio = 再生中（音声のパケットもデコードする）
    void play_single();                      // 順再生の 1 コマ
    void seek_single(int targetFrameNo);     // 目標の手前のキーフレームから目標のコマまで
    virtual bool receive_next();             // デコーダに残っているコマを 1 つ受け取れたら true（パケットは送らない）
    virtual bool send_video_packet();        // 今の packet を送り、1 コマ受け取れたら true
    virtual bool drain_one();                // 終わり: デコーダに残りを出させて 1 コマ受け取れたら true
    virtual void publish_frame() = 0;        // リングの今の枠のコマを送る（枠が空なら前のコマを送り直す）
    // シークが目標へ届かないまま終わりに着いた: 取れている最後のコマを送る（1 枚も無ければ fail_no_frame）
    virtual void publish_seek_fallback(int targetFrameNo);
    double getFrameRate(AVFormatContext* fmt_ctx, int video_stream_index);
    // 色の行列とレンジを VideoInfo に入れる（docs/DECODE_CORE.md 5.4）。fullW / fullH はタイルを並べた全体の大きさ
    void   set_color_info(const AVCodecParameters* par, int fullW, int fullH);
    // PQ の素材で、明るさの情報が映像の中（SEI など）にだけ書いてあるときのために、最初の映像のパケットから読んで控える。
    //   get_last_frame_pts が終端へシークする前に呼ぶ（set_color_info が使う）
    void   read_hdr_light();
    void   set_hdr_info(const AVCodecParameters* par);   // HDR の伝達特性・原色・明るさの情報（set_color_info から）
    virtual bool can_read_dovi() const { return false; }   // プロファイル 5 の RPU を読んで渡せるか（nvgpudecode）
    double stream_dovi_nit_ = 0;                        // read_hdr_light が RPU から読んだ、素材の最大の明るさ（0 = 無い）
    hdrlight::Light stream_light_;                      // read_hdr_light が読んだもの
    // インデックスから 1 フレームぶんの pts を実測する。0 = 判定不能。
    int    detect_pts_per_frame(int stream_index);
    // インデックスの間隔が最後まで同じなら、その 1 コマぶんの pts。0 = 一定でない・判定不能。
    int    uniform_pts_per_frame(int stream_index);
    // 宣言値と実測値を突き合わせ、食い違っていれば実測値へ寄せる。
    void   fix_frame_grid(int stream_index, double time_base_d);

    // ---- 終端（docs/DECODE_CORE.md 3.1）----
    // 最後のコマ番号を決める。失敗したら理由を Error_String に入れて false（連番は seqdecode が上書き）
    virtual bool get_last_frame_pts();
    // 最後のコマの pts から終端の番号・時刻を VideoInfo に入れる（get_last_frame_pts の仕上げ）
    void set_last_frame(int64_t last_pts, double time_base_d);
    // 最後のキーフレームから終端までをデコードしたときの 1 秒あたりの画素数（デコードで確かめるかの見積もり用）
    virtual double tail_decode_pixels_per_sec() const { return 3.0e8; }   // CPU デコード（控えめな値。要実測）
    struct TailScan {
        int64_t last_pts = AV_NOPTS_VALUE;   // 映像のパケットの pts の最大
        int  packets = 0;                    // 映像のパケットの数
        bool no_pts  = false;                // pts の無いパケットがあった
        bool corrupt = false;                // 壊れた印の付いたパケットがあった
        int  read_ret = 0;                   // 最後の av_read_frame の戻り値（AVERROR_EOF 以外 = 読み込みエラー）
    };
    TailScan scan_tail_packets();                       // 今の位置から EOF までパケットを読む（デコードしない）
    const char* tail_suspect(const TailScan& s) const;  // デコードで確かめるべき素材なら理由（ログ用）、普通なら nullptr
    int64_t decode_tail_last_pts(int64_t seek_pts);    // seek_pts からデコードして最後に出たコマの pts（無ければ NOPTS）

    // 再生がファイルの終わりに着いた: decode_end を出して範囲の先頭へ戻る（ここで 1 コマ送る）。
    //   範囲の終わりより前なら（終端の見積もりが実際より後ろだった）警告を出す（ファイルごとに 1 回）
    //   正常なファイルは最後のコマが範囲の終わりの番号そのものになる（どちらも同じ pts_to_frame で決める）ので、1 コマ足りなくても警告する
    bool   ended_before_range() const { return Frame.FrameNo < VideoInfo.end_range_framesNo; }
    void   finish_at_end();
    bool   early_end_warned_ = false;
    // 開いた後、ファイルの終わりまで読んでもデコードできるコマが 1 つも無い（fail_decode）
    void   fail_no_frame();
    // 開くときの失敗: 理由を Error_String に入れて false を返す（startProcessing がダイアログに出す）
    bool   fail_open(const QString& msg);
    void get_decode_audio();

    // ---- エンコード用の音声の頭と終わりを映像にそろえる（docs/ENCODE_CORE.md 8）----
    //   シーク中に読んだ音声は時刻付きで控え（seek_audio_）、出すコマが決まったら、その時刻より前を捨てて Frame へ移す。
    //   begin は flush の後、finish はコマを送る直前（Frame.audio_pcm はコマと一緒に渡る）
    struct AudioChunk { double sec; QByteArray pcm; };   // sec = 先頭のサンプルの時刻（NaN = 不明）
    void begin_seek_audio();
    void finish_seek_audio();
    void push_encode_audio(double sec, QByteArray pcm);
    std::vector<AudioChunk> seek_audio_;
    bool   audio_seeking_   = false;   // シーク中（音声は控えるか捨てる）
    bool   audio_from_seek_ = false;   // 指定の位置へのシーク（終端からの回り込みでは false = 音声は捨てる）
    bool   audio_head_      = false;   // 次に渡す音声が頭（audio_start_sec_ にそろえる）
    double audio_start_sec_ = 0.0;     // 先頭のコマの時刻
    double audio_end_sec_   = 0.0;     // 範囲の終わりの時刻（無限大 = 切らない）

    // デコードできたコマの pts から、表示用のフレーム番号と時刻を決める。
    //   3 派生クラス共通。0 除算と AV_NOPTS_VALUE もここでふさいでいる。
    void advance_frame_no(int64_t ts);
    // 素材のコマの間隔が 1 コマ分からずれた長さ（コマ数）。ずれを足していき、3/4 コマに達したら間隔が一定でない素材とみなし、
    //   それまでの分を返す。以後は毎コマのずれをそのまま返す（= pts どおりに出す）。
    //   等間隔の素材では、pts の丸め（webm の 1ms など）が打ち消し合うので常に 0 = 出し方は変わらない
    double pts_slip(int64_t ts);
    int64_t slip_last_ts_ = INT64_MIN;   // 前のコマの pts（INT64_MIN = なし。シークで捨てる: flush_decoders）
    double  slip_acc_     = 0;           // まだ返していないずれ（コマ数）
    bool    slip_uneven_  = false;       // 間隔が一定でない素材（ファイルを開いている間は戻さない）

    // -------------------------------------------------------------------------
    // ★ フレーム番号 <-> pts の変換はこの 2 つだけを使う
    //
    //   pts_per_frame は double（time_base 1/1000 の 60fps で 16.6667）。
    //   各所で直接掛けたり割ったりすると、整数除算の切り捨てで 1 コマずれる
    //   箇所が必ず出る（400 / 16.6667 = 23.99… を (int) すると 23）。
    //   丸めをここ 1 箇所に閉じ込めること。
    // -------------------------------------------------------------------------
    int64_t frame_to_pts(double frame_no) const
    {
        return (int64_t)llround(frame_no * VideoInfo.pts_per_frame);
    }
    int pts_to_frame(int64_t ts) const
    {
        return (VideoInfo.pts_per_frame > 0.0 && ts != AV_NOPTS_VALUE)
                   ? (int)llround((double)ts / VideoInfo.pts_per_frame)
                   : 0;
    }

    // ★ 再生用の音声は audio_decode（別スレッド）が持つ。
    //   ここが作るのはエンコード入力だけで、get_decode_audio() は
    //   エンコード中しか呼ばない。経緯は audio_decode.h の先頭。
    void start_audio_decode();
    void stop_audio_decode();

    // ★ 再生してよい状態かを audio_decode へ伝える。
    //   状態を変えるスロットと processFrame() の両方から通すこと
    //   （スロットは即応のため、processFrame はエンコード開始/終了のため）。
    void sync_audio_state();

    QThread*      audio_thread_ = nullptr;
    audio_decode* audio_decode_ = nullptr;

    // ★ audio_decode が映像の位置を読む窓口（別スレッドなので atomic）。
    //   ★ フレーム番号ではなく pts を秒にしたものを渡すこと。
    //     番号を fps で割り戻すと、pts_per_frame の丸めぶんが毎コマ積もる。
    //     音声は水増しされた位置へ合わせに行くので先行するのに、音声側から
    //     見た誤差は 0 のままで、合わせ直しにも引っかからない。
    //   映像を待たせている間（素材のコマの抜け）は、待つ分を引いた位置が見える
    VideoPosClock play_pos_;

    // 映像ストリームの time_base。上の µs を作るのに使う。
    double video_time_base_ = 0.0;


    //エラー処理
    QString Error_String="";
    QString ffmpegErrStr(int errnum);
    // 失敗の扱い（docs/DECODE_CORE.md 3.5）
    //   fail_decode : 再生を続けられない失敗（ファイルを読めない・転送が続けて失敗 等）。decode_error を 1 回だけ出し、
    //                 以降の processFrame は何もしない（GUI がファイルを閉じてダイアログを出す）
    //   warn_ffmpeg : 続けられる失敗のログ（壊れたパケット・シークの失敗 等）。同じもの（どこで・どのエラー）はファイルごとに 1 回
    //   read_packet : av_read_frame の代わり。EOF 以外の失敗はやり直し、I/O の失敗が続けば fail_decode して EOF を返す
    void fail_decode(const QString& msg);
    void warn_ffmpeg(const char* what, int ret);
    virtual int read_packet();   // 連番は seqdecode が上書き（画像ファイルを 1 枚ずつ読む）
    //   receive_decoded : avcodec_receive_frame の代わり。デコードのエラー（壊れたパケットのぶん）は飛ばして次を受け取る。
    //                     true = 受け取れた / false = 今は無い（EAGAIN）か終わり（EOF）。false のとき f は触らない（前のコマが残る）
    bool receive_decoded(AVCodecContext* ctx, AVFrame* f);
    AVFrame* recv_scratch_ = nullptr;   // receive_decoded の受け取り先（受け取れたら f へ移す）
    virtual int seek_file(int stream_index, int64_t ts, int flags);   // av_seek_frame。失敗は warn_ffmpeg（位置はそのまま）。連番は seqdecode
    // パレット（AVI などの pal8）: 入れ物はパレットを最初の映像パケットにだけ付ける（開くときに先読みされたもの）。
    //   開くときの終端の調べでシークすると捨てられ、デコーダはパレットを受け取らず全部黒になる。
    //   シークの前に先頭のパケットを読んで控え（get_last_frame_pts → keep_palette）、デコーダがまだ受け取っていなければ
    //   送るパケットに付ける（give_palette）
    void keep_palette(const AVPacket* p);
    bool keep_base_layer(AVPacket* p);   // MV-HEVC: 基本の映像だけを残す（false = 何も残らない）
    void give_palette(AVPacket* p);
    std::vector<uint8_t> palette_;
    bool palette_given_ = false;
    bool decode_failed_ = false;
    QHash<QByteArray, int> ffmpeg_warns_;   // どこで・どのエラー → 回数（デコーダは開くたびに作るのでファイルごと）
    int  ffmpeg_warns_skipped_ = 0;
    // 音声（エンコード入力用）のデコーダを開く。開けなければ音声なしで続ける（映像は再生できるので開く失敗にはしない）
    void open_audio_decoder();

    //制御
    // ★ GUIスレッドが書き、デコードスレッドが読む値は atomic にする。
    //   非atomicだとループ内でレジスタにキャッシュされ、状態の変化が
    //   いつまでも見えない（thread_stop_flag ではクローズ時のハングになった）。
    std::atomic<bool> video_play_flag{false};
    std::atomic<bool> video_reverse_flag{false};
    std::atomic<bool> thread_stop_flag{false};
    bool seek_flag = false;
    bool high_res_slider_flag = false;
    int slider_No;
    QMutex mutex;
    bool drop_flag=false;
    bool go1frame_flag = false;
    int back1FrameNo = 0;
    int high_res_sliderNo = 0;

    //FFmpeg関連
    AVPacket* packet = nullptr;
    AVFrame* audio_frame = nullptr;
    QByteArray File_byteArray;
    const char* input_filename;
    // タイルの本数ぶん。実体は各派生の initialized_ffmpeg() が push_back する。
    std::vector<VideoDecorder> vd;
    AVFormatContext* fmt_ctx = nullptr;
    AVBufferRef* hw_device_ctx = nullptr;
    DecodeState decode_state = STATE_DECODE_READY;
    DecodeInfo& VideoInfo = DecodeInfoManager::getInstance().getSettingsNonConst();

    //  ★ 画像変換はすべて GUI スレッド（VideoEngine::upload）が行う。ここは
    //    デコード結果のポインタを載せて渡すだけ。
    VideoFrame Frame{};

    //音声
    int audio_stream_index = -1;
    AVCodecContext* audio_ctx = nullptr;
    const AVCodec* audio_decoder = nullptr;
    SwrContext* swr = nullptr;
    AVChannelLayout in_ch_layout = {};
    AVChannelLayout out_ch_layout = {};
    // ★ 再生用の QAudioSink はここには無い（audio_decode が持つ）。
    //   ここに残っているのはエンコード入力を作るためのデコーダ一式だけ。

    // AVFrame リング（vd[].hw_frames の面数）
    //   ★ デコード結果のRGBA面はもう持たない。
    //     NVDEC経路は hw_frames を、CPUデコード系は各派生クラスが持つ
    //     UploadRing を GUIスレッドへ直接渡す（ゼロコピー）。
    //
    //   ★ 段数は「GUIの先行許容(kMaxFramesInFlight=2)」×
    //     「1表示フレームあたりのデコード数」より大きくなければならない。
    //     ハンドシェイクを 1:1 に直したので必要なのは 3 段だが、
    //     安全マージンを見て 6 段とする。
    //
    //   ★ これ以上むやみに増やさないこと。
    //     *_cuvid はアプリが掴んだぶんだけ自前プール（surfaces、既定25枚）
    //     から出力サーフェスが減る。ここを大きくしすぎると DPB が枯渇して
    //     デコードが止まる。増やすなら cuvid 側の surfaces も一緒に上げる。
    int ringNo = 0;
    int ringSize = 6;

    // ★ NVDEC の出力コピー完了イベント（リング各段に1つ）。
    //   全タイルを受け取った後に dec_stream へ記録し、GUI 側に待たせる。
    std::vector<cudaEvent_t> decode_ready_ev;
    // engine がリングの枠を読み終えた印（VideoFrame::consumed）。枠ごと。decode_ready_ev と同じときだけ作る
    std::vector<cudaEvent_t> consumed_ev;

    // = AVCUDADeviceContext::stream。
    //   ★ hwcontext_cuda.c は常に NULL を入れる（= 既定ストリーム）。
    //     NULL は正常値なので、非 NULL 判定で弾かないこと。
    cudaStream_t dec_stream = nullptr;

    // イベント方式で待てるか。false ならホスト同期だが、ffmpeg が
    // 別コンテキストにいる場合はそれでも待てないので初期化時に警告する。
    bool dec_sync_by_event = false;

    // ★ 追い越し検出用。
    //   emit した枚数 - GUIが消費した枚数。ringSize に達したら
    //   「GUIがまだ読んでいる面を上書きしかけている」＝バグ。
    std::atomic<int> inflight_frames{0};

    // デコードの先行（GUI の未受け取りが上限未満なら次へ進む）
    //   上限 = min(CUDA_VIEWER_DECODE_AHEAD, max_decode_ahead())。リングの勘定: 未受け取り ＋ GUI の GPU 処理中 2 ＋ デコード中 1 ≦ ringSize
    int decode_ahead_limit() const;
    virtual int max_decode_ahead() const { return 2; }   // リング 6 段の経路（CPU・AVI）
    bool can_decode_ahead() const;
};

#endif // DECODE_THREAD_H
