#ifndef DECODE_THREAD_H
#define DECODE_THREAD_H

#include <QThread>
#include <QObject>
#include <QMutex>
#include <QVariantList>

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
    //   gpu: デコードする GPU（-1 = 表示用 GPU）。別 GPU のタイルは表示用 GPU 上の r_y / r_uv（hw_frames と同じ段数）へ
    //   送ってから GUI に渡す（圧縮転送で詰めたまま渡すときは XferCodec の展開先を使うので空）。
    //   h_y / h_uv は圧縮しない転送の中継（ページ固定、nvgpudecode::kStage 枠）
    int gpu = -1;
    std::vector<uint8_t*> r_y, r_uv;
    size_t r_ypitch = 0, r_uvpitch = 0;
    std::vector<uint8_t*> h_y, h_uv;
    size_t h_rowBytes = 0;
    int    h_rows = 0;
};

class decode_thread : public QObject {
    Q_OBJECT

public:
    explicit decode_thread(QString FilePath,QObject *parent = nullptr);
    ~decode_thread() override;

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
    virtual void get_decode_image()=0;
    // 一時停止中に最後のコマを送り直す前に呼ぶ（各 GPU で処理し直すデコーダだけ。nvgpudecode）
    virtual void refresh_paused_frame() {}
    // 表示の計測: 送る直前に Frame へ刻み・デコード開始・送出の時刻を写す（通常の再生の送出だけ）
    void stamp_frame_times() {
        Frame.t_tick_ns         = cur_tick_ns_;
        Frame.t_decode_begin_ns = cur_decode_begin_ns_;
        Frame.t_emit_ns         = mono_now_ns();
    }
    int64_t cur_tick_ns_ = 0, cur_decode_begin_ns_ = 0;   // processFrame がデコードを始めたときの値
    virtual void high_res_seek_frame(int targetFrameNo,bool heavy_UI_flag)=0;
    double getFrameRate(AVFormatContext* fmt_ctx, int video_stream_index);
    // インデックスから 1 フレームぶんの pts を実測する。0 = 判定不能。
    int    detect_pts_per_frame(int stream_index);
    // 宣言値と実測値を突き合わせ、食い違っていれば実測値へ寄せる。
    void   fix_frame_grid(int stream_index, double time_base_d);
    bool get_last_frame_pts();
    void get_decode_audio();

    // デコードできたコマの pts から、表示用のフレーム番号と時刻を決める。
    //   3 派生クラス共通。0 除算と AV_NOPTS_VALUE もここでふさいでいる。
    void advance_frame_no(int64_t ts);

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
    std::atomic<qint64> play_pos_us_{0};

    // 映像ストリームの time_base。上の µs を作るのに使う。
    double video_time_base_ = 0.0;


    //エラー処理
    QString Error_String="";
    QString ffmpegErrStr(int errnum);
    // 失敗の扱い（docs/DECODE_CORE.md 3.5）
    //   fail_decode : 再生を続けられない失敗（ファイルを読めない・転送が続けて失敗 等）。decode_error を 1 回だけ出し、
    //                 以降の processFrame は何もしない（GUI がファイルを閉じてダイアログを出す）
    //   warn_ffmpeg : 続けられる失敗のログ（壊れたパケット・シークの失敗 等）。最初の 10 回と、以降 100 回ごと
    //   read_packet : av_read_frame の代わり。EOF 以外の失敗はやり直し、I/O の失敗が続けば fail_decode して EOF を返す
    void fail_decode(const QString& msg);
    void warn_ffmpeg(const char* what, int ret);
    int  read_packet();
    int  seek_file(int stream_index, int64_t ts, int flags);   // av_seek_frame。失敗は warn_ffmpeg（位置はそのまま）
    bool decode_failed_ = false;
    int  ffmpeg_warns_ = 0;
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
    //     YuvPlaneRing を GUIスレッドへ直接渡す（ゼロコピー）。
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
