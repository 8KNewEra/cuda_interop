#ifndef SAVE_ENCODE_COMMON_H
#define SAVE_ENCODE_COMMON_H

// save_encode*.cpp だけが使う部品（スレッドの優先度・B フレームの上限・エラーの文言と例外）
#include "src/videoprocess/encode/save_encode.h"

// ======================================================================
// Windows: スレッド優先度をフォアグラウンド状態に依存させないための設定
//
//  Windows は既定で「フォアグラウンドプロセスのスレッド」に優先度ブーストと
//  3倍のタイムクォンタムを与える (Win32PrioritySeparation)。
//  そのため別ウィンドウを前面に出すとエンコードスレッドが相対的に痩せ、
//  fps が落ちる。ここで明示的に優先度を固定して依存を切る。
// ======================================================================
#ifdef _WIN32
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #include <windows.h>
  #include <avrt.h>
  #ifdef _MSC_VER
    #pragma comment(lib, "avrt.lib")   // MinGW の場合は .pro に LIBS += -lavrt
  #endif

namespace {

// 映像エンコードワーカーの優先度。
// UI や音声が引っ張られるようなら THREAD_PRIORITY_HIGHEST に落として比較する。
const int kEncoderThreadPriority = THREAD_PRIORITY_TIME_CRITICAL;
const int kAudioThreadPriority   = THREAD_PRIORITY_ABOVE_NORMAL;

// MMCSS(Multimedia Class Scheduler Service) 登録の RAII ヘルパ。
// 登録されたスレッドはフォアグラウンド/バックグラウンドに関係なく
// マルチメディア用のスケジューリング保証を受ける。
struct MmcssScope
{
    HANDLE h = nullptr;

    MmcssScope(const wchar_t* task, AVRT_PRIORITY prio)
    {
        DWORD taskIndex = 0;
        h = AvSetMmThreadCharacteristicsW(task, &taskIndex);
        if (h) {
            AvSetMmThreadPriority(h, prio);
        } else {
            qDebug() << "[save_encode] AvSetMmThreadCharacteristics failed:"
                     << (int)GetLastError();
        }
    }

    ~MmcssScope()
    {
        if (h) AvRevertMmThreadCharacteristics(h);
    }

    MmcssScope(const MmcssScope&)            = delete;
    MmcssScope& operator=(const MmcssScope&) = delete;
};

} // namespace
#endif // _WIN32


// ==============================================================
// ★ NVENC 入力サーフェスの占有判定
//
//   FFmpeg の nvenc は AV_PIX_FMT_CUDA の入力フレームを
//   av_frame_ref() で保持し、対応する出力パケットを処理した時点で
//   av_frame_unref() する。
//   したがって「バッファの参照カウントが 1（＝こちらのリングの分だけ）」
//   ならば、NVENC はもうこの面を読んでいない＝上書きして安全。
//
//   この判定は出力順・パケット数に一切依存しないので、
//   B-frame や 1フレーム複数パケットでも正しく効く。
// ==============================================================
namespace {

// UI 側が指定しうる B-frame の絶対上限（nvenc_max_bframes / nvenc_surface_estimate / encode_ring_size は
//   設定画面の VRAM の見積もりと共有するので __global__.h）
const int kMaxBFrames = 7;

bool frame_is_unreferenced(const AVFrame* f)
{
    if (!f) return true;

    for (int i = 0; i < AV_NUM_DATA_POINTERS; i++) {
        if (f->buf[i] && av_buffer_get_ref_count(f->buf[i]) > 1)
            return false;
    }
    return true;
}

} // namespace


// ==============================================================
// エラーの文言（画面に出す）
//   VRAM 不足とディスクの空き不足は、見て分かる文言にする
// ==============================================================
namespace {

QString av_err_text(int e)
{
    char buf[AV_ERROR_MAX_STRING_SIZE] = {};
    av_strerror(e, buf, sizeof(buf));
    return QString::fromLocal8Bit(buf);
}

// ファイルへの書き込みの失敗
QString write_error_text(int e)
{
    if (e == AVERROR(ENOSPC))
        return QStringLiteral("ディスクの空き不足");
    return QStringLiteral("書き込みエラー（%1）").arg(av_err_text(e));
}

[[noreturn]] void throw_text(const QString& s) { throw std::runtime_error(s.toUtf8().toStdString()); }

// CUDA の確保・作成の失敗は例外にする（コンストラクタの catch が解放する）
void cuda_check(cudaError_t e, const QString& what)
{
    if (e == cudaSuccess) return;
    cudaGetLastError();
    if (e == cudaErrorMemoryAllocation)
        throw_text(QStringLiteral("%1: VRAM 不足").arg(what));
    throw_text(QStringLiteral("%1: %2").arg(what, QString::fromUtf8(cudaGetErrorString(e))));
}

} // namespace

#endif // SAVE_ENCODE_COMMON_H
