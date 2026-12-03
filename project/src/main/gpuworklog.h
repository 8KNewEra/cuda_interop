#ifndef GPUWORKLOG_H
#define GPUWORKLOG_H

// ==============================================================
// GpuWorkLog（診断。RENDER_DEBUG=1 のときだけ render_gpu.csv に書く。どのスレッドから呼んでもよい）
//   表示用 GPU の重い仕事が走った時間を 1 回 1 行。時刻は mono_now_ns の ms（docs/RENDER_CORE.md 9.1）
// ==============================================================

#include <cstdint>

class GpuWorkLog
{
public:
    static bool enabled();
    // kind: "expand" / "convert" / "process"。id: 区別用の番号（リングの段・upload の番号など）。どちらかの時刻が無ければ書かない
    static void add(const char* kind, long long id, int64_t startNs, int64_t endNs);
};

#endif // GPUWORKLOG_H
