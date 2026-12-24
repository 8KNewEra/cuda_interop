#ifndef CPUDECODE_H
#define CPUDECODE_H
#include "src/videoprocess/decode_thread.h"
#include "src/videoprocess/cpu/upload_ring.h"
#include "src/videoprocess/cpu/pinned_frames.h"

struct SwsContext;

// ==============================================================
// CPU デコード（NVDEC で扱えないもの。docs/DECODE_CORE.md 4.1）
//   デコーダは FFmpeg が選ぶ（AV1 だけ libdav1d を優先）。デコードしたコマはプレーンのまま GPU へ上げ、
//   RGBA への変換は GUI スレッドの CUDA（decode_cpu.cu）。画素形式は FFmpeg の表から作った読み方（PlaneLayout）で渡す。
//   直接読めない形式（パレット・ベイヤーなど）は swscale で読める形式（sws_target_for）へ並べ替えてから上げる。
//   再生・シークの流れは decode_thread（NVDEC の 1 本と共通）。以前の avidecode はこれに入れた（2026-12-17）
// ==============================================================
class cpudecode : public decode_thread
{
    Q_OBJECT
public:
    using decode_thread::decode_thread;
    ~cpudecode() override;

protected:
    bool initialized_ffmpeg() override;
    // リングの今の枠のコマを GPU の面へ上げて送る（RGBA への変換は GUI スレッド）
    void publish_frame() override;
    // 入力を開く（fmt_ctx へ。戻り値は avformat_open_input と同じ）。連番は seqdecode が上書き
    virtual int open_input();
    // 映像の大きさ・画素形式を調べる（avformat_find_stream_info）。seqdecode は GPU で読める画像ならヘッダだけで済ませる
    virtual int read_stream_info();
    // デコーダを開いた後、大きさを使う前に呼ぶ。FFmpeg が大きさを読めなかった素材（連番の 32K など）を seqdecode が埋める。
    //   false = 開けない（fail_open 済み）
    virtual bool fill_missing_size(AVCodecParameters* /*par*/) { return true; }
    // setup_planes で GPU へ上げる先の面を確保するか（GPU でデコードする連番は使わない）
    virtual bool uses_upload_ring() const { return true; }
    // アルファを読んで背景と重ねるか。画像だけ（動画の RGBA はアルファに意味の無い値が入っていることがある）
    virtual bool uses_alpha() const { return false; }
    // 動画情報の Decode Mode の経路の名前（連番は "Image Sequence (CPU)"。連番の番号・抜けはスライダーの吹き出しとログ）
    virtual QString decode_mode_name() const { return QStringLiteral("CPU (FFmpeg)"); }
    QString decode_mode_text(const QString& sws) const;

    PinnedFramePool pinned_;   // デコーダのコマの置き場（ページ固定メモリ）

    // 画素形式 pixfmt の読み方を決めて GPU の面を確保する（開くとき。開くときに分からなければ最初のコマで）。
    //   GPU でデコードする連番（seqdecode）は、GPU に出る形式（rgbf32le など。直接読めるもの）でここを呼ぶ
    bool setup_planes(int pixfmt);
    // GPU のメモリにあるコマ（setup_planes した形式・1 プレーン。行 pitch バイト）をそのまま送る（seqdecode の GPU 経路。写さない）。
    //   src は GUI スレッドが変換し終えるまで書き換えないこと（seqdecode が送った後の何枚かの間持っておく）
    void publish_device_planes(const uint8_t* src, size_t pitch, int64_t pts);
    // 色でない素材の見せ方（PlaneLayout::view）。GPU のコマ（publish_device_planes）に付ける
    void set_plane_view(float mul, float add) { layout_.view = 1; layout_.view_mul = mul; layout_.view_add = add; }
    // 上げる先の面を放す（GPU の経路は使わない。setup_planes が確保した分）
    void release_upload_ring() { uploadRing.release(); }
    bool upload_ring_held() const { return uploadRing.valid(); }
private:

    int         planesFmt_ = -1;     // setup_planes した画素形式（AV_PIX_FMT_NONE = まだ）
    PlaneLayout layout_;             // GPU に上げた面の読み方（swscale を通すときは並べ替え先の形式のもの）
    size_t      rowBytes_[3] = {};   // 各プレーンの 1 行のバイト数
    SwsContext* sws_      = nullptr; // 直接読めない形式の並べ替え（無ければ直接）
    AVFrame*    swsFrame_ = nullptr; // 並べ替え先

    // ★ CPU デコード結果の GPU 面。変換は GUI スレッドで走るので、上書き防止のため多面化する（NVDEC 経路は不要）
    UploadRing uploadRing;
};

#endif // CPUDECODE_H
