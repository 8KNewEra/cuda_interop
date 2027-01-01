#ifndef SEQDECODE_H
#define SEQDECODE_H
#include "src/videoprocess/cpu/cpudecode.h"
#include "src/videoprocess/seq/image_files.h"
#include "src/videoprocess/seq/seq_prefetch.h"
#include <deque>

// ==============================================================
// 連番画像（docs/DECODE_CORE.md 4.6）
//   デコード・GPU への受け渡し・変換は cpudecode と同じ。違うのはパケットの出どころだけ:
//   画像ファイル 1 枚 = 1 パケット（pts = コマ番号）として自分で読む。抜けた番号は手前の画像を同じ番号で読む。
//   FFmpeg の image2 で連番を読ませないのは、image2 は最初の抜けで終わってしまい（抜けを埋められない）、
//   concat で並べると 1 枚ごとに 2 回デコードする（開くたびに中身を調べる）ため。
//   最初の画像だけ image2 で開いて、コーデック・大きさ・画素形式と時間の単位（1 / フレームレート）を得る。
//   読み込みとデコードは作業スレッド（SeqPrefetch）が先回りして並行に進め、このスレッドはコマを受け取って GPU へ上げるだけ
//   （8K の DPX で読み込み 46ms・デコード 69ms が直列だった。2026-12-18）
//   PNG・TIFF・EXR・DPX・JPEG の大半は GPU（gpuimg）でデコードする（try_open_gpu。読める範囲は docs/DECODE_CORE.md 4.6.2）:
//   作業スレッドが GPU のコマ置き場へデコードし、このスレッドはコマ置き場をそのまま GUI へ送る（写さない）。
//   読めない形式・GPU のメモリが足りないときは CPU（FFmpeg）
//   環境変数 CUDA_VIEWER_SEQ_GPU=0 で GPU を使わない（比べるとき）
// ==============================================================
//   1 枚だけの画像（ImageSequence::single）も 1 コマの連番として開く: 作業スレッド 1 本・コマ置き場 1 個で 1 回だけデコードし、
//   シークやコマ送りでは同じコマ置き場を送り直す。再生はしない（PlayerController が止めたままにする）
class seqdecode : public cpudecode
{
    Q_OBJECT
public:
    // fps は FFmpeg の書き方（"24"・"24000/1001"）。デコード設定の「連番のフレームレート」
    // threads は作業スレッドの本数（デコード設定の「連番の作業スレッド」。0 = 自動）、
    //   pBind は何本目までを P コアに割り当てるか（残りは E コア。-1 = 割り当てない。cpu_cores.h）
    seqdecode(const ImageSequence& seq, const QString& fps, int threads, int pBind, QObject* parent = nullptr);
    ~seqdecode() override;

    // 自動のときの本数: CPU の数 − 4（画面表示などに残す。CPU が 8 個以下なら半分）。
    //   PNG と CPU（FFmpeg）で読む形式に使う。EXR・JPEG（GPU で展開まで）は自動なら 8 本
    static int autoThreads();
    static constexpr int kMaxThreads = 64;
    // デコード設定（g_AppSettings）から threads と pBind を決める（P・E それぞれ、その種類のコアのスレッド数まで）
    static void threadsFromSettings(int* threads, int* pBind);

protected:
    bool    initialized_ffmpeg() override;
    int     open_input() override;
    int     read_stream_info() override;
    bool    fill_missing_size(AVCodecParameters* par) override;   // FFmpeg の大きさの上限を超える画像は gpuimg で調べる
    bool    uses_upload_ring() const override { return !gpu_; }
    bool    uses_alpha() const override { return true; }
    int     read_packet() override;            // ファイルは読まない（作業スレッドが読む）。pts = コマ番号の空のパケット
    bool    receive_next() override { return false; }   // 残るコマは無い（drain_one と同じ）
    bool    send_video_packet() override;      // コマ番号のコマを作業スレッドから受け取る
    bool    drain_one() override { return false; }   // デコーダに溜めない（1 パケット = 1 コマ）
    int     seek_file(int stream_index, int64_t ts, int flags) override;
    bool    get_last_frame_pts() override;
    void    publish_frame() override;          // GPU の連番はコマ置き場から写す
    QString decode_mode_name() const override
    {
        if (seq_.still()) return gpu_ ? QStringLiteral("Still Image (GPU: gpuimg)") : QStringLiteral("Still Image (CPU)");
        return gpu_ ? QStringLiteral("Image Sequence (GPU: gpuimg)") : QStringLiteral("Image Sequence (CPU)");
    }

private:
    // GPU でデコードできれば作業スレッドを GPU で開く。1 = GPU で開いた、0 = CPU で開く（理由はログ）、
    //   -1 = 開けない（fail_open 済み）
    int try_open_gpu(const AVCodecParameters* par);
    // try_open_gpu の中の割り振り。GpuNeed = 要るメモリ（バイト）と上限、GpuPlan = 決めた本数と枚数
    struct GpuNeed {
        double frame = 0;           // 1 コマ（コマ置き場 1 個）
        double file = 0;            // 最初の画像のファイルの大きさ
        double display = 0;         // 開いたあとに画面側が取る分
        double avail = 0;           // 使ってよい VRAM（空き − 残す分 − display）
        double ringBack = 0;        // 上げる先の面を放して空く分
        double perWorker = 0;       // 作業スレッド 1 本の GPU の作業領域（2 段でないとき）
        double hostPerWorker = 0;   // 同じく、ページ固定のホストメモリ
        size_t scratch = 0;         // 2 段の GPU の作業領域（0 = CPU の段が無い形式）
        bool   cpuBound = false;    // 本数を CPU の数まで増やす形式
        int    maxWorkers = 1;
    };
    struct GpuPlan {
        int workers = 0, window = 0, slotCount = 0, keepSent = 0;
        SeqPrefetch::Split split;
    };
    bool plan_split(const GpuNeed& n, GpuPlan* p) const;
    bool plan_shared(const GpuNeed& n, GpuPlan* p) const;
    void log_sequence() const;
    void choose_view(const uint8_t* plane, size_t pitch);   // 色でないレイヤーの見せ方を、このコマの値の範囲から決める
    bool prepare_cpu(AVCodecParameters* par);   // 省いた avformat_find_stream_info を呼んで CPU で開く用意をする

    ImageSequence seq_;
    QByteArray    fps_;
    int           threads_ = 0;   // 0 = 自動
    int           pBind_ = -1;    // 何本目までを P コアに（-1 = 割り当てない）
    QByteArray    firstPath_;   // open_input の間 avformat_open_input に渡す
    int           next_ = 0;    // 次に読むコマ（0 起点）
    SeqPrefetch   prefetch_;
    int           skipWarned_ = 0;
    bool          sizeByGpuimg_ = false;   // 大きさを gpuimg で調べた（FFmpeg では読めない大きさ。CPU の経路は使えない）
    ImageHeader   header_;                 // ヘッダだけで調べた大きさ（headerOnly_ のとき）
    bool          headerOnly_ = false;     // avformat_find_stream_info を省いた（GPU で読めなければ後から呼ぶ）
    ImageLayer    layer_;                  // 出している EXR のレイヤー（GPU のときだけ）
    int           layerChannels_ = 0;      // 1 画素の成分の数と、half か（choose_view が読む）
    bool          layerHalf_ = false;
    bool          viewChosen_ = false;
    QString       gpuWhy_;          // GPU でデコードできない理由
    bool          gpu_ = false;     // GPU の連番（prefetch_ が openGpu）
    std::vector<int> ringSlot_;     // リングの枠ごとに受け取ったコマ置き場（-1 = 無し）
    std::deque<int>  sentSlots_;    // 送ったコマ置き場（GUI スレッドが読み終えるまで持つ。kKeepSent 枚を超えたら古い方から返す）
    // 送ったコマ置き場を持っておく枚数。使い回しの安全は consumed の印（GPU の上の待ち）が守るが、GUI がまだ受け取っていないコマ
    //   （先行 2 枚まで。max_decode_ahead）には印が無いので、その分 ＋ 今出ているコマ（一時停止中の描き直し）は返さない = 3 枚が下限
    static constexpr int kKeepSent = 4;
    static constexpr int kKeepSentSplit = 3;   // 2 段（大きな画像で VRAM を節約する）
    int  keepSent_ = kKeepSent;
};

#endif // SEQDECODE_H
