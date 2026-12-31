#ifndef __GLOBAL___H
#define __GLOBAL___H

#include "qcoreapplication.h"
#include "qobject.h"
#include <QFileDialog>
#include <string>
#include <map>
#include <cuda_runtime.h>
#include "cuda_kernels/hdr_grade.h"     // HdrGradeScale
#include "cuda_kernels/tile_layout.h"   // kMaxTiles / tileGrid（タイルの上限と並び）
#include "cuda_kernels/chroma_format.h" // ChromaFmt（タイルの再生と書き出しの色差）
#include "cuda_kernels/plane_layout.h"  // PlaneLayout（CPU デコードのプレーンの読み方）
#include "src/videoprocess/common/source_color.h"   // SourceTag / SourceColor（素材の色）
#include "cuda_kernels/dovi_color.h"    // DoviParams（Dolby Vision のコマごとの補正）
#include "cuda_kernels/vr_view.h"       // VrSource（書き出しに付ける VR の形式）
#include <algorithm>
#include <atomic>
#include <memory>
#include <mutex>
#include <chrono>
#include <cstdint>

// 表示の計測で使う時計（ns）。スレッドをまたいで比べられる。
//   MSVC の steady_clock は QueryPerformanceCounter そのもの（QPC を ns にしたもの）なので、
//   DWM の vblank 時刻（DWM_TIMING_INFO::qpcVBlank）とも同じ物差しで比べられる（VideoEngine::onFrameShown）
inline int64_t mono_now_ns()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
// 映像の位置（素材の時間・µs）。デコーダが 1 コマごとに書き、音声のスレッドが読む（audio_decode の時計）。
//   素材にコマの抜けがあると、画面は次のコマの時刻まで前のコマを出して待つ。デコーダの位置は先に抜けの後ろへ進むので、
//   待つ長さを添えて渡し、読む側には待つ間もなだらかに進む位置を見せる（添えないと音声だけが抜けの後ろへ飛ぶ）
class VideoPosClock
{
public:
    // posUs: コマの時刻、holdSec: 1 コマ分より余計に空いている長さ（素材の秒。負 = 詰まっている）、speed: 再生速度
    void set(int64_t posUs, double holdSec, double speed)
    {
        std::lock_guard<std::mutex> lock(m_);
        const int64_t now = mono_now_ns();
        speed_     = speed > 0.01 ? speed : 1.0;
        holdEndNs_ = std::max<int64_t>(now, std::max<int64_t>(holdEndNs_, now) + int64_t(holdSec / speed_ * 1e9));
        posUs_     = posUs;
    }
    void clearHold() { std::lock_guard<std::mutex> lock(m_); holdEndNs_ = 0; }
    int64_t nowUs() const
    {
        std::lock_guard<std::mutex> lock(m_);
        const int64_t left = std::max<int64_t>(0, holdEndNs_ - mono_now_ns());
        return posUs_ - int64_t(double(left) / 1000.0 * speed_);
    }
private:
    mutable std::mutex m_;
    int64_t posUs_ = 0, holdEndNs_ = 0;
    double  speed_ = 1.0;
};
// vsync（NVIDIA ドライバの「垂直同期」設定から起動時に決める。DisplayProbe::vsyncPolicy、main.cpp の prepareQmlUi）
//   g_vsync_paced = true（オン）: 表示のペース（docs/RENDER_CORE.md 2）で vblank ごとに 1 コマを選んで出す。リフレッシュより速い再生も同じ
//   g_vsync_paced = false（オフ・高速）: 表示のペースを使わず、届いたらすぐ描く（ティアリングは覚悟。ベンチマーク向け）
//   設定を変えたらアプリの再起動で反映（swap interval はウィンドウを作るときに決まる）
inline int     g_vsync_swap_interval = 1;
inline bool    g_vsync_paced         = true;
// HMD で見ている間（VideoEngine::chooseHmdClock が書く）。HMD は必ず自分のリフレッシュで出すので、vsync オフでも表示のペースを使う
inline std::atomic<bool> g_hmd_paced{false};
inline bool display_paced() { return g_vsync_paced || g_hmd_paced.load(std::memory_order_acquire); }
inline QString g_vsync_text;            // 動画情報・ログ用（例「On · G-SYNC」。RENDER_CORE.md 2.5）

// 表示に回らないコマを表示用 GPU へ送らない（docs/RENDER_CORE.md 2.3「表示しないコマを送らない」）
//   PlayerController（GUI）が書き、デコードのスレッド（nvgpudecode::can_skip_for_display）が読む。
//   g_decode_skip_active: vsync オンのリフレッシュより速い再生（一番新しいコマを出す）の最中
//   g_display_back_busy : 表示の裏に出すのを待っているコマがある（空いていれば次に届いたコマはすぐ裏に描かれて必ず出る）
//   g_vblank_anchor_ns / g_vblank_period_ns: vblank の格子（mono_now_ns の時計）
inline std::atomic<bool>    g_decode_skip_active{false};
//   g_pts_paced: 通常のペース（コマの時刻どおりに待って出す）の最中。素材のコマの抜けで画面が待つので、音声の位置も待たせる（VideoPosClock）
inline std::atomic<bool>    g_pts_paced{false};
inline std::atomic<bool>    g_display_back_busy{false};
inline std::atomic<int64_t> g_vblank_anchor_ns{0};
inline std::atomic<int64_t> g_vblank_period_ns{0};

// fps_thread が最後に刻んだ時刻（mono_now_ns。decode_thread がフレームに写す。表示の計測用）
inline std::atomic<int64_t> g_last_tick_ns{0};
// fps_thread の刻みの間隔（ns。再生速度とデコードの上限を掛けた後）。デコーダが次のコマを出せる見込みに使う（can_skip_for_display）
inline std::atomic<int64_t> g_tick_period_ns{0};
#define STATE_NOT_ENCODE 0
#define STATE_ENCODE_READY 1
#define STATE_ENCODING 2

extern "C" {
    #include <libavutil/samplefmt.h>
}

// HDR 素材の表示モード（docs/RENDER_CORE.md 1.5）。FIT・ASIS はモニターの HDR で出す（Windows の HDR がオフなら SDR）。ini に入る値
enum HdrDisplayMode {
    HDR_SHOW_SDR  = 0,   // SDR で表示
    HDR_SHOW_ASIS = 1,   // そのまま
    HDR_SHOW_FIT  = 2,   // モニターに合わせる
};

// アプリ設定を保持する構造体
struct AppSettings
{
    // Path
    QString decode_path = "";
    QString saveScreenshot_folder = "";

    // Info
    bool videoInfo_flag = false;
    int  hdr_display_mode = HDR_SHOW_FIT;   // HdrDisplayMode
    bool hdr_peak_scene = true;         // HDR を圧縮する基準: true = 場面ごとに測る、false = 動画全体の最大（docs/RENDER_CORE.md 1.6）
    int  hdr_peak_down10 = 5;           //   場面が暗くなるときに追いかける時間（0.1 秒単位。1..50）
    bool hdr_max_manual = false;        // 「モニターに合わせる」の最大の明るさ: false = Windows の値、true = hdr_max_nit
    int  hdr_max_nit = 0;               //   手で決めた値（100..4000。0 = まだ決めていない）
    bool sdr_expand = false;            // HDR 化: SDR の動画を、HDR のモニターで明るい所だけ伸ばして出す（docs/RENDER_CORE.md 1.10）
    int  sdr_expand_level = 100;        //   強さ（%。10..100）
    int  screen_gamma10 = 0;            // 画面のガンマ（SDR で出すとき）: 0 = そのまま、22、24（docs/RENDER_CORE.md 1.7）
    int  hdr_curve = 0;                 // 明るい所の縮め方（HdrCurve）: 0 = BT.2390、1 = Spline（docs/RENDER_CORE.md 1.9）
    bool gamut_soft = true;             // BT.709 からはみ出す色: true = 色合いを保って収める、false = 切る（同上）
    int  source_kind = SOURCE_AUTO;     // SourceKind。今のファイルだけ（ini に入れない。次のファイルで自動に戻す）
    int  source_prim = SOURCE_PRIM_AUTO;   // SourcePrim。同上
    // Log 素材（source_kind が SOURCE_LOG のとき。docs/PLAN_HDR.md 8）
    int  log_format = 0;                // kLogFormats の番号。ini には key で書く
    int  log_stops10 = 0;               // 露出（0.1 段単位。-40..40）。今のファイルだけ（log_keep なら次のファイルにも）
    bool log_keep = false;              // 次のファイルも Log として読む（ini に入れない）
    bool log_lut = false;               // LUT を使う
    QString log_lut_path = "";          //   .cube のファイル
    int  log_lut_out = LOG_OUT_LUT_SDR; //   LUT の結果（LogOut の LUT_SDR / LUT_PQ / LUT_HLG）
    bool log_lut_full = false;          //   LUT の 0..1 の意味: false = 64..940（ビデオ）、true = 0..1023（フル）
    int  hmd_screen_w10 = 26, hmd_screen_d10 = 20;   // HMD: 普通の映像を映すスクリーンの幅（16:9 のとき）と距離（0.1 m 単位）
    int  hmd_ray_down = 50;             // HMD: レーザーを下げる角度（度。0..60）
    QStringList recent_files;           // 最近開いた動画（新しい順。HMD のファイル一覧）
    QStringList hmd_folders;            // HMD のファイル一覧に出す登録フォルダ
    QString hmd_audio = "";             // HMD に映している間の音の出力先（ID、"default" = Windows の既定、空 = 選んでいない）
    QString hmd_audio_name = "";        //   その名前（つながっていないときに出す）
    bool perf_hud = false;              // 性能 HUD（QML 版。映像の左下に処理段ごとの時間）
    // マルチ GPU デコードの転送の圧縮: "none" / "ans" / "cascaded" / "bitcomp"、差分（docs/DECODE_CORE.md 8）
    QString decode_xfer_codec = "ans";
    bool    decode_xfer_delta = true;
    // 連番画像のフレームレート（FFmpeg の書き方: "24"・"24000/1001"。docs/DECODE_CORE.md 4.6）
    QString seq_fps = "24";
    // 連番の作業スレッド（展開・デコード）の本数（docs/DECODE_CORE.md 4.6）。指定しなければ自動（seqdecode::autoThreads）。
    //   指定のときは P コア・E コアそれぞれの本数（P / E に分かれていない CPU は seq_threads_p が全体の本数で、E は使わない）
    bool seq_threads_manual = false;
    int  seq_threads_p = 0;
    int  seq_threads_e = 0;
    bool histgram_flag  = false;
    bool wave_flag      = false;        // 波形モニター
    int  wave_mode      = 0;            // WaveMode（waveform.h）

    // Playback
    double video_speed_ratio = 1.0;
    int audio_volume = 50;
    int frame_jump_mode = 0;
    int jumpValueSecond = 1;
    int jumpValueFrame = 1;
    int jumpValueFrameNo = 0;

    // Filter
    bool sobelfilterEnabled = false;
    bool gaussianfilterEnabled = false;
    bool averagingfilterEnabled = false;
    bool filter_fast = false;           // 再生中のフィルタ: false = 品質重視（全画素）、true = 速さ重視（表示の大きさに縮めてから）
    // ---- 以下は QML 版の画像処理・表示ツール（ini の [Filter] に保存。logfile_control.cpp）----
    // フィルタの係数パラメータ（直接編集した係数は保存しない）
    int  gaussian_kernel_size = 7;      // 3 / 5 / 7 / 9
    int  gaussian_sigma100 = 84;        // σ × 100（既定は旧固定 7x7 カーネルに近い値）
    bool gaussian_normalize = true;
    int  gaussian_mode = 0;             // 0 = ぼかし、1 = シャープ化（アンシャープマスク）
    int  sharpen_amount = 100;          // シャープ化の強さ %（0..500）
    int  averaging_kernel_size = 7;
    bool averaging_normalize = true;
    // ソーベル: 0 = エッジのみ、1 = ピーキング（シェーダの u_mode には 1 / 2 で渡す）
    int  sobel_mode = 0;
    int  peaking_threshold = 25;        // 0..100
    int  peaking_color = 0;             // 0 赤 / 1 緑 / 2 青 / 3 黄 / 4 白
    // 画像補正（明るさ・コントラスト・シャドウ・ハイライト: -100..100、ガンマ ×100）
    bool colorEnabled = false;          // 画像補正の ON/OFF（変数名・ini キーは互換のため colorEnabled のまま）
    int  color_brightness = 0;
    int  color_contrast = 0;
    int  color_shadows = 0;             // -100..100（＋で暗部を持ち上げる）
    int  color_highlights = 0;          // -100..100（－で明部を抑える）
    int  color_gamma100 = 100;
    int  color_saturation = 100;        // 彩度 %（0..200）。UI では「色補正」側の項目
    // 色補正: 色温度・ティント・彩度 ＋ R/G/B ごとのゲイン %（0..200）、オフセット（-100..100）、ガンマ ×100（10..300）
    bool rgbEnabled = false;
    int  color_temperature = 0;         // -100..100（＋で暖色、－で寒色）
    int  color_tint = 0;                // -100..100（＋でマゼンタ寄り、－でグリーン寄り）
    int  rgb_gain[3]    = {100, 100, 100};
    int  rgb_offset[3]  = {0, 0, 0};
    int  rgb_gamma100[3] = {100, 100, 100};
    // チャンネル表示（表示専用）：0 = R、1 = G、2 = B、3 = 輝度
    bool channelEnabled = false;
    int  channel_mode = 3;
    // トーンカーブ：0 = RGB 全体、1 = R、2 = G、3 = B。点は "入力:出力,..."（0..255）
    bool curveEnabled = false;
    QString curve_pts[4] = { "0:0,255:255", "0:0,255:255", "0:0,255:255", "0:0,255:255" };
    //   HDR 素材用（別に持つ。0..255 = 補正の目盛りの 0〜10000 nit なので、SDR のカーブをかけるとまったく違う絵になる）
    QString curve_pts_hdr[4] = { "0:0,255:255", "0:0,255:255", "0:0,255:255", "0:0,255:255" };
    // HDR 素材の補正の目盛り（HdrGradeScale）。補正の値の意味が変わるので、補正の設定と一緒に残す
    int  hdr_grade_scale = kHdrGradeDefault;
    // 比較表示（表示専用）：方向 0 = 左右（左が補正前）、1 = 上下（上が補正前）、位置 0.1% 単位（0..1000）
    bool compareEnabled = false;
    int  compare_dir = 0;
    int  compare_pos10 = 500;
    // タイル境界チェック（表示専用）：境界線・段差の強調、しきい値は 8bit 階調（1..64）
    bool seamEnabled = false;
    bool seam_grid = true;
    bool seam_highlight = true;
    int  seam_threshold = 8;
    int  seam_grid_color = 0;           // 0 水色 / 1 マゼンタ / 2 赤 / 3 緑 / 4 黄 / 5 白
    int  seam_highlight_color = 1;
    // 透明な所の背景（画像の素材）: 0 透明度を見ない / 1 黒 / 2 白 / 3 市松模様（画面だけ。保存・書き出しは黒）。plane_layout.h の AlphaBg
    int  alpha_bg = 3;
    // スポイト（表示専用）：表示する値 0 = 補正後、1 = 補正前、2 = 両方
    bool eyedropperEnabled = false;
    int  eyedropper_mode = 2;
    // ゼブラ（表示専用。ヒストグラム・画像保存・エンコードには入らない）
    bool zebraEnabled = false;
    bool zebra_high_on = true;
    int  zebra_high_level = 95;         // 輝度 %（以上で縞）
    bool zebra_low_on = false;
    int  zebra_low_level = 5;           // 輝度 %（以下で縞）

    QString screenshot_format = "png";
    QString screenshot_mode = "high";
    // TIFF の圧縮方式: "deflate" (可逆) / "none" (非圧縮)
    QString screenshot_tiff_compression = "deflate";
    // JPEG の品質 0..100
    int screenshot_jpeg_quality = 90;
    // JPEG の色差サンプリング: "444" / "422" / "420"
    QString screenshot_jpeg_subsampling = "420";
    // PNG / TIFF のビット深度: "16"（10bit 以上の動画は 16bit で保存）/ "8"（常に 8bit）。JPEG / BMP は常に 8bit
    QString screenshot_depth = "16";
    // 10bit 以上の動画を 8bit で保存するときのディザ: "on"（縞を抑える）/ "off"（値そのまま。解析向け）
    QString screenshot_dither = "on";
    // VR・立体の素材: true = 見えている画面を保存、false = 元の画像（展開する前）を保存
    bool screenshot_vr_view = true;
};

// エンコード設定の構造体
struct EncodeSettings {
    // Encode setting
    QString encode_path = QCoreApplication::applicationDirPath()+"/output.mp4";
    QString name_mark;   // encode_path の名前の末尾に自動で足した VR の目印（"_360" など。次に設定を開いたとき外す）

    // ★ 出力コンテナ。muxer は encode_path の拡張子から決まるので、
    //   ここはその拡張子をどれに揃えるかの指定。
    QString container = "mp4";

    // ★ タイルごとに別ファイルへ出す。out.mp4 -> out.tile0.mp4 ...
    //   音声はタイル 0 のファイルにだけ入る。
    bool separate_files = false;

    // ★ 音声コーデック。コンテナごとに入らない組み合わせがある
    //   （docs/encode-settings.md）。可逆はビットレート指定が効かない。
    bool    audio_enable  = true;    // 外すと音声トラックごと作らない
    QString audio_codec   = "aac";
    int     audio_bitrate = 192000;  // AAC のときだけ意味がある

    // ★ ゲイン [dB]。0 で素通し。float のうちに掛ける。
    //   pcm_f32le 以外は掛けたあと ±1.0 で頭を打つ。
    double  audio_gain_db = 0.0;

    QString codec  = "h264_nvenc";
    QString preset = "p4";
    QString tune   = "default";

    double save_fps{};
    int b_frames = 0;
    int gop_size = 15;

    QString split_encode_mode = "0";
    QString pass_mode = "1pass";
    QString rc_mode   = "cbr";

    // ★ 常に「1 ストリーム（タイル 1 枚）あたり」。合計はタイル数倍になる。
    int target_bit_rate = 100000000;
    int max_bit_rate    = 1000000000;
    int cq = 23;

    // UI の表示単位の記録。換算は UI 側だけ。
    QString bitrate_basis = "stream";

    int encode_tile = 1;
    int width_tile = 1;
    int height_tile = 1;
    std::vector<int> tile_gpu_map;

    // 書き出しのビット深度の希望（8 / 10）。10 でも実際に 10bit（P010）で出すのは
    //   「素材が 10bit 経路（RGBA16）」かつ「HEVC / AV1」のときだけ（encode_out_10bit）
    int output_depth = 10;
    // 色差の希望。実際に使う形式は encode_chroma（encode_chroma.h。HEVC で、GPU が対応しているときだけ 4:2:0 以外）
    ChromaFmt chroma = CHROMA_420;
    // 10bit 経路の素材を 8bit（NV12）で書き出すときのディザ（true = 縞を抑える / false = 値そのまま）
    bool dither = true;
    // HDR 素材（PQ / HLG / Log）の書き出し: "source" = 元の動画に合わせる（HDR のまま。Log は PQ）/ "sdr" = SDR に圧縮する。SDR 素材では使わない
    //   "log" = 元の Log に戻す（LUT を使わない Log 素材だけ。ほかの素材では "source" と同じ）
    QString color_mode = "source";

    // マルチ GPU エンコードで別 GPU へ送るタイルの圧縮（XferCodec。デコードの decode_xfer_codec と同じ値）
    //   "none" / "ans" / "bitcomp" / "cascaded"、差分（前処理）あり / なし。表示用 GPU だけで書き出すときは使わない
    QString xfer_codec = "ans";
    bool    xfer_delta = true;
    // 待ち行列を短くして始める（VRAM が足りないとき。始めるたびに EncodeController::start が決める。保存しない）
    bool    compact_ring = false;
    // 素材の VR・立体の形式（設定画面を開くときに PlayerController が渡す。保存しない）。ファイルの記載になる
    VrSource vr;
};

// HDR のまま（BT.2020 の PQ / HLG）書き出すか。H.264 は 8bit だけなので使えない（設定画面が HEVC に替える）
//   srcHdr: 素材を HDR（RGBA16F）で処理しているか
inline bool encode_keep_hdr(const EncodeSettings& s, bool srcHdr)
{
    return srcHdr && s.color_mode != "sdr" && !s.codec.contains("h264");
}

// 元の Log に戻して書き出すか。srcLog: 素材を Log として読んでいる（LUT なし）
inline bool encode_keep_log(const EncodeSettings& s, bool srcHdr, bool srcLog)
{
    return srcLog && s.color_mode == "log" && encode_keep_hdr(s, srcHdr);
}

// 実際に 10bit（P010）で書き出すか。save_encode と設定画面で同じ判定を使う
//   srcHighBit: 素材を 10bit 経路（RGBA16）で処理しているか。HDR のままなら必ず 10bit
inline bool encode_out_10bit(const EncodeSettings& s, bool srcHighBit, bool srcHdr)
{
    if (encode_keep_hdr(s, srcHdr)) return true;
    return srcHighBit && s.output_depth >= 10 && !s.codec.contains("h264");
}

// ★ ストリーム 1 本あたりのビットレート上限（bps）。コーデックのレベル由来。
//   target と max は必ず別々に通すこと。
inline int codec_max_bitrate(const QString& codec)
{
    if (codec.contains("h264")) return 960000000;   // 960 Mbps
    if (codec.contains("hevc")) return 800000000;   // 800 Mbps
    if (codec.contains("av1"))  return 800000000;   // 800 Mbps（暫定）
    return 800000000;
}

// ★ リング段数と VRAM の見積もり。save_encode と設定画面で同じ式を使う
//   （片方だけ直すと表示と実体がずれる）。不変条件 ring > nvenc_surfaces。

// エンコーダごとの B-frame 上限（NV_ENC_CAPS_NUM_MAX_BFRAMES 相当）。
//   超えると avcodec_open2 は通るのに NVENC が出力を始めず、
//   ring をいくら増やしても completed=0 のまま停止する。
inline int nvenc_max_bframes(const QString& codec)
{
    const QString c = codec.toLower();
    if (c.contains("av1"))                        return 7;
    if (c.contains("hevc") || c.contains("h265")) return 5;   // Turing 以降
    if (c.contains("h264"))                       return 4;
    return 2;                                                 // 未知は安全側
}

// NVENC が掴みうる入力サーフェス数。
//   B-frame 使用時はリオーダで増える。傾きが読めないので過大に見積もる。
//   compact: VRAM が足りないときの短い待ち行列（EncodeController::start が決める。B フレームなしのときだけ短くなる）。
//   画質は同じ。NVENC に先に渡しておく枚数が減るだけ（FFmpeg の既定の下限 4 と同じ）
inline int nvenc_async_depth(int b_frames, bool compact)
{
    return (b_frames > 0) ? 1 : compact ? 2 : 4;
}
inline int nvenc_surface_estimate(int b_frames, bool compact)
{
    const int fIP = b_frames + 1;
    if (b_frames > 0) return 3 * fIP + 12;
    return compact ? 4 : nvenc_async_depth(b_frames, false) + fIP + 3;
}

inline int encode_ring_size(int b_frames, bool compact)
{
    return nvenc_surface_estimate(b_frames, compact) + (b_frames == 0 && compact ? 2 : 4);
}

// プール全体の VRAM（MB）。面はリングの分だけ（最初に全部取り出して使い回す。以前は予備を 4 面足していたが、使われていなかった）
//   bytes_per_sample: NV12 は 1、P010（10bit 出力）は 2
inline int encode_pool_mb(int tile_w, int tile_h, int ring, int tiles, int bytes_per_sample, ChromaFmt chroma)
{
    if (tile_w <= 0 || tile_h <= 0 || tiles <= 0) return 0;
    return (int)((double)tile_w * tile_h * chromaElemsPerPixel(chroma) * bytes_per_sample * ring * tiles / (1024.0 * 1024.0));
}

// 書き込みを許可するクラス
class EncodeController;

// 設定を管理するシングルトンクラス
class EncodeSettingsManager
{
public:
    // 1. インスタンスを取得する唯一の口
    static EncodeSettingsManager& getInstance()
    {
        static EncodeSettingsManager s_instance;
        return s_instance;
    }

    // 2.【読み取り用】
    //    誰でも呼べる (const参照)
    const EncodeSettings& getSettings() const
    {
        return m_settings;
    }

private:
    // 3. 書き込めるクラス（ini の読み書きと、エンコード設定の画面）
    friend class logfile_control;
    friend class EncodeController;

    // 4.【書き込み用】
    //    上の friend だけが呼び出せる
    EncodeSettings& getSettingsNonConst()
    {
        return m_settings;
    }

    // 5. シングルトンのための設定
    EncodeSettingsManager() {}
    ~EncodeSettingsManager() {}
    EncodeSettingsManager(const EncodeSettingsManager&) = delete;
    void operator=(const EncodeSettingsManager&) = delete;

    // 6. 設定の実体を private で保持
    EncodeSettings m_settings;
};

// エンコード設定の構造体
struct DecodeInfo {
    std::string Path = "D:/test2.mp4";
    std::string Name = "";
    bool video_open_flag = false;

    //映像メタデータ
    std::string Codec = "av1";
    int max_framesNo=10;
    int end_range_framesNo=10;
    int start_range_framesNo=0;
    // ★ 1 フレームぶんの pts。必ず double（int にすると番号が飛び、時刻と
    //   max_framesNo が最大 4% ずれる）。変換は frame_to_pts/pts_to_frame。
    double pts_per_frame = 1000.0;
    double fps = 30;
    int bitdepth=8;
    int width=3840;
    int height=2160;
    int width_scale=1;
    int height_scale=1;
    // 素材の色（src/videoprocess/common/source_color.h）: 書いてあったまま / 手で選んだ種類と色域を当てた、使う値
    SourceTag   tag;
    SourceColor color;
    QString decode_mode="";
    // 色でない EXR のレイヤー（深度・法線など）: 画面の黒と白にした値（同じ = 使っていない。seqdecode が最初のコマで決める）
    double layer_lo = 0, layer_hi = 0;
    // タイルごとのデコード GPU（CUDA デバイス番号。nvgpudecode が開くときに決める。CPU デコードは空）
    std::vector<int> tile_gpu;
    ChromaFmt tile_chroma = CHROMA_420;   // タイル分割の色差（デコード設定の割り振りの見込み用）
    // GPU 番号 → NVDEC の基数（このコーデックで使える数。取れない GPU は入れない）。性能 HUD の上限の目安用
    std::map<int, int> gpu_nvdecs;

    //時間
    int max_hour = 0;
    int max_minute = 0;
    int max_second = 0;

    //音声
    bool audio = false;
    // ★ デコード後に配るチャンネル数。各デコーダが out_ch_layout を
    //   決めた時点で入れる（既定は 2ch へダウンミックス）。
    //   エンコーダはこれを見て開くので、1 のまま残っているとモノラルになる。
    int audio_channels=2;
    int in_sample_rate  = 0;
    int out_sample_rate = 0;
    AVSampleFormat in_format  = AV_SAMPLE_FMT_NONE;

    // ★ デコード後に配る PCM。float のまま配ること。S16 へ先に落とすと
    //   0dBFS 超え（PCM 32bit float など）がそこで飽和し、後から音量を
    //   下げても歪みが残る。音量は各出口が float のうちに掛ける。
    AVSampleFormat out_format = AV_SAMPLE_FMT_FLT;  // インターリーブ float
};

// ★書き込みを許可したいクラスをここで「前方宣言」
class decode_thread;

// 設定を管理するシングルトンクラス
class DecodeInfoManager
{
public:
    // 1. インスタンスを取得する唯一の口
    static DecodeInfoManager& getInstance()
    {
        static DecodeInfoManager s_instance;
        return s_instance;
    }

    // 2.【読み取り用】
    //    誰でも呼べる (const参照)
    const DecodeInfo& getSettings() const
    {
        return m_settings;
    }

private:
    // 3. 書き込めるクラス
    friend class decode_thread;

    // 4.【書き込み用】
    //    上の friend だけが呼び出せる
    DecodeInfo& getSettingsNonConst()
    {
        return m_settings;
    }

    // 5. シングルトンのための設定
    DecodeInfoManager() {}
    ~DecodeInfoManager() {}
    DecodeInfoManager(const DecodeInfoManager&) = delete;
    void operator=(const DecodeInfoManager&) = delete;

    // 6. 設定の実体を private で保持
    DecodeInfo m_settings;
};

// ==============================================================
// デコード結果の受け渡し形式
//   どちらもデコード結果を直接指すゼロコピー。中間バッファは持たない。
//
//   SRC_NV12_TILE : NVDEC が出した NV12 タイル（nvgpudecode）
//   SRC_CPU_PLANES : 読み方（plane_layout）を付けたプレーン。CPU デコードを GPU へ上げたもの（cpudecode。YUV・RGB・GRAY）と、
//                    NVDEC の出力のうち NV12 / P010 でないもの（nvgpudecode。4:2:2・4:4:4・12bit）
//
//   いずれも GUIスレッドが surface object でGLテクスチャへ直接書く。
// ==============================================================
enum VideoFrameSrc {
    SRC_NONE      = 0,   // 未設定（デコーダが埋め忘れている）
    SRC_NV12_TILE = 1,
    SRC_CPU_PLANES = 2
};

// 圧縮転送で届いた別 GPU のタイルの解凍を、使う側（engine の upload）が変換の直前に行う（docs/DECODE_CORE.md 8.5.3）。
//   デコーダは取り込み（メインメモリ → 表示用 GPU）までを行い、解凍は表示に出すコマだけ・Present の直後だけにする
struct PendingExpand {
    virtual ~PendingExpand() = default;
    // stream（表示用 GPU）に解凍を積む。stream には先に decode_ready を待たせておくこと。失敗したら false
    virtual bool run(cudaStream_t stream) = 0;
};

//デコードフレーム
struct VideoFrame {
    static const int MAX_TILES = kMaxTiles;   // cuda_kernels/tile_layout.h

    //映像の受け渡し形式
    int src_mode = SRC_NONE;

    // --- SRC_NV12_TILE のとき使用 ---
    //   NVDEC が出力した NV12 タイルを直接指す（コピーしない）
    //   有効期間はデコード側のリング（vd[i].hw_frames）が一周するまで
    int      tile_count = 0;                  // 1 / 2 / 4 / 8 / 16（tileGrid）
    int      tile_w     = 0;                  // 1タイルの幅  (= VideoInfo.width)
    int      tile_h     = 0;                  // 1タイルの高さ(= VideoInfo.height)
    uint8_t* d_y     [MAX_TILES] = {};
    size_t   y_pitch [MAX_TILES] = {};
    uint8_t* d_uv    [MAX_TILES] = {};        // 4:4:4 では U の面
    size_t   uv_pitch[MAX_TILES] = {};
    uint8_t* d_v     [MAX_TILES] = {};        // 4:4:4 の V の面（ほかでは使わない）
    size_t   v_pitch [MAX_TILES] = {};
    ChromaFmt chroma = CHROMA_420;            // 全タイル共通
    // 圧縮転送で詰めたまま届いたタイル（docs/DECODE_CORE.md 8.5.2）。tile_packed[i] = 1 なら d_y / d_uv は
    //   詰めた並び（pitch = 1 行のバイト数）で値はそのまま（P010 も >>6 済み）。packed_delta = 1 なら差分のまま（変換で戻す）
    uint8_t  tile_packed[MAX_TILES] = {};
    int      packed_delta = 0;
    // 詰めたタイルの解凍がまだ（使う側が変換の前に run する。空なら解凍済み）。decode_ready はそれ以外（取り込み）の完了
    std::shared_ptr<PendingExpand> pending_expand;
    // Dolby Vision の補正（SourceColor::dovi のとき。RPU から。空なら標準の値）
    std::shared_ptr<const DoviParams> dovi;

    // --- SRC_CPU_PLANES のとき使用 ---
    //   CPUデコード結果をGPUへ上げただけのプレーン（か NVDEC の出力の面）を直接指す（RGBA化しない）
    //   有効期間はデコード側のプレーンリングが一周するまで
    //   読み方（成分ごとのプレーン・位置・ビット数）は画素形式の表から作った plane_layout（cuda_kernels/plane_layout.h）
    PlaneLayout plane_layout;
    uint8_t* d_plane    [3] = {};
    size_t   plane_pitch[3] = {};

    int FrameNo=0;

    // ★ NV12 の GPU 転送完了イベント。
    //   cuvid は出力を cuMemcpy2DAsync で積むだけで同期せずに戻るため
    //   (libavcodec/cuviddec.c)、受け取った直後の d_y/d_uv はまだ転送中。
    //   GUI 側は結合カーネルの前に cudaStreamWaitEvent で待つこと。
    //   nullptr なら待ち不要（CPUデコード経路）。
    cudaEvent_t decode_ready = nullptr;
    // ★ engine がこのコマのタイルを読み終えた印（変換の後に engine が interop_stream へ記録する）。
    //   デコーダはリングのこの枠を使い回す（ffmpeg へ返す・別 GPU のタイルを書き込む）前に GPU 側で待つ。
    //   nullptr なら記録しない（CPU デコード経路・イベントが確立できない環境）。
    //   これが付いたコマ（= デコーダが枠の使い回しを待つ）だけ、engine は変換を non-blocking のストリームで流す
    //   （既定ストリームと暗黙に同期しない。付いていなければ blocking のまま = 既定ストリームとの暗黙の同期が保険）
    cudaEvent_t consumed = nullptr;

    //時間
    int hour = 0;
    int minute = 0;
    int second = 0;

    //音声（エンコード入力。再生は audio_decode が別に読む）
    QVector<QByteArray> audio_pcm{};

    // 表示の計測（mono_now_ns。0 = なし。docs/RENDER_CORE.md 8）
    //   刻み（fps_thread）→ デコード開始 → 送出（emit）→ GUI の受け取り（decode_view）→ upload → 画面
    int64_t t_tick_ns         = 0;   // このフレームを作らせた刻みの時刻（最後の刻み）
    int64_t t_decode_begin_ns = 0;   // processFrame がデコードを始めた時刻
    int64_t t_emit_ns         = 0;   // send_decode_image を出した時刻
    int64_t t_recv_ns         = 0;   // GUI が decode_view で受け取った時刻
    uint8_t paced             = 0;   // 1 = 表示のペース（vblank に合わせて出す）を通った（PlayerController::presentTick）
    int64_t t_wake_plan_ns    = 0;   // 表示のペース: upload を始める予定の時刻（schedulePresent）
    int64_t t_wake_ns         = 0;   // 表示のペース: 実際に upload を始めた時刻（presentTick。swap 待ちの延長の後）
    uint8_t pend_waits        = 0;   // 表示のペース: 前のコマの swap 待ちで 1ms 延ばした回数
    uint8_t paced_dropped     = 0;   // 表示のペース: このコマを出す前に、同じ vblank に重なって upload せず捨てたコマの数
    // デコードしたコマの通し番号（advance_frame_no が 1 ずつ進める。送らずに捨てたコマも数え、前のコマの再送は同じ番号のまま）。
    //   FrameNo は pts から作るので、素材にコマの抜けがあると飛ぶ。こちらの差と比べて「アプリが飛ばした」と「素材に無い」を分ける
    quint32 decode_seq        = 0;
    // 前のコマから 1 コマ分より余計に空いている長さ（コマ数。負 = 詰まっている、0 = 普段どおり）。素材の pts から
    //   decode_thread::pts_slip が決め、PlayerController::tryPresent がその分だけ出す時刻をずらす（RENDER_CORE.md 2.1）
    float   pts_slip          = 0;
    uint16_t decode_skipped   = 0;   // このコマの前に、デコーダが表示に回らないとして送らずに捨てたコマの数（g_display_queue_busy）
};

//UI表示CPUダウンロード用
struct HistStats {
    int min_r, max_r;
    int min_g, max_g;
    int min_b, max_b;
    double avg_r, avg_g, avg_b;
    int max_y_axis;
};

//GPU内で保持する
struct HistData {
    unsigned int hist_r[256];
    unsigned int hist_g[256];
    unsigned int hist_b[256];
    unsigned int max_r;
    unsigned int max_g;
    unsigned int max_b;
};

//フレームジャンプモード
enum e_jump_mode{
    JUMP_MODE_SECOND = 0,
    JUMP_MODE_FRAME = 1,
    JUMP_MODE_TARGETFRAME = 2
};

//GPU情報を持つ構造体
struct GPUInfo {
    QString deviceName ="";
    int deviceID = 0;
    bool openglEnable = false;
    int CC_major = 0;
    int CC_minor = 0;
    int pciDomain = 0;
    int pciBus = 0;
    int pciDevice = 0;
    int Max_Memory_Usage = 0;
    int Memory_Usage = 0;
    int GPU_Usage = 0;
    int Encoder_Usage = 0;   // NVENC 使用率（%）
    int Decoder_Usage = 0;   // NVDEC 使用率（%）
    int Graphics3D_Usage = -1; // 3D エンジン使用率（%、タスクマネージャーの「3D」）。取れない環境は -1
    int Cuda_Usage = -1;       // CUDA エンジン使用率（%、タスクマネージャーの「Cuda」「Compute_n」）。取れない環境は -1
    // クロック（NVML。計測・ログ用）。取れない環境は -1 / 0
    int Clock_Graphics_MHz = -1;
    int Clock_Video_MHz = -1;        // NVDEC / NVENC が使う
    unsigned long long Clock_Reasons = 0;   // クロックを下げている理由（nvmlClocksEventReason*。0x1 = GPU が暇とドライバが判断）
    //エンコード設定用
    int tile_weight = 10;
    int backup_tile_weight = -1;
    bool encode_forced_disabled = false;   // 今の設定では使えない（EncodeController::gpuBlock）。重みは backup_tile_weight に退避
    //デコード設定用（マルチ GPU デコードの重み 0..10、-1 = 未設定 = 表示用 GPU だけ 10。decode_gpu_map.h）
    int decode_weight = -1;
};

extern AppSettings g_AppSettings;
extern std::vector<GPUInfo> g_GPUInfo;
extern int g_openglDeviceID;

#endif // __GLOBAL___H
