#ifndef APICHECK_H
#define APICHECK_H

// ==============================================================
// API の戻り値の確認（CUDA / FFmpeg）
//   CUDA_OK(call) / FF_OK(call): 呼んで、成功なら true。失敗なら false を返し、警告を出す（同じ場所は最初の 5 回まで）。
//   CUDA の失敗は cudaGetLastError で消す（後の launch_check などが同じ失敗を拾わないように）。
//   失敗したときにどうするか（代わりに待つ・そのコマを捨てる・止める）は呼ぶ側が決める。方針は docs/DECODE_CORE.md 3.5
// ==============================================================

#include <QDebug>
#include <atomic>
#include <cuda_runtime.h>
extern "C" {
#include <libavutil/error.h>
}

namespace apicheck {
inline bool cuda(cudaError_t e, const char* what, std::atomic<int>& count)
{
    if (e == cudaSuccess) return true;
    cudaGetLastError();
    if (count.fetch_add(1) < 5) qWarning().noquote() << "[CUDA]" << what << "->" << cudaGetErrorString(e);
    return false;
}
inline bool ff(int ret, const char* what, std::atomic<int>& count)
{
    if (ret >= 0) return true;
    if (count.fetch_add(1) < 5) {
        char buf[AV_ERROR_MAX_STRING_SIZE] = {};
        av_strerror(ret, buf, sizeof(buf));
        qWarning().noquote() << "[FFmpeg]" << what << "->" << buf;
    }
    return false;
}
} // namespace apicheck

// 呼び出しの場所ごとに数える（ラムダの static は展開した場所ごとに別）
#define CUDA_OK(call) ([&]() -> bool { static std::atomic<int> n_{0}; return apicheck::cuda((call), #call, n_); }())
#define FF_OK(call)   ([&]() -> bool { static std::atomic<int> n_{0}; return apicheck::ff((call), #call, n_); }())

#endif // APICHECK_H
