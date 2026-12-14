#ifndef GPUSPAN_H
#define GPUSPAN_H

// ==============================================================
// GpuSpan（診断。RENDER_DEBUG=1 のときだけ。GpuWorkLog の render_gpu.csv に 1 回 1 行）
//   ストリームの仕事の区間を、CUDA のコールバック（cudaLaunchHostFunc）で取った時刻で記録する。
//   どの GPU のストリームでも同じ時計（steady_clock = mono_now_ns）なので、GPU をまたいで時間の並びを比べられる。
//   begin と end は同じストリームに積む。コールバックの間はそのストリームが止まるので、ふだんは使わない
//   使い方: void* h = GpuSpan::begin(st, "split_proc", gpu, id); …仕事を積む… GpuSpan::end(st, h);
//          GpuSpan::mark(st, "cuvid_ready", gpu, id);   // その時点（区間の長さ 0）
// ==============================================================

#include "src/main/gpuworklog.h"

#include <cuda_runtime.h>
#include <chrono>
#include <cstdint>
#include <string>

class GpuSpan
{
public:
    static void* begin(cudaStream_t st, const char* kind, int gpu, long long id)
    {
        if (!GpuWorkLog::enabled()) return nullptr;
        Span* sp = new Span{ std::string(kind) + "_g" + std::to_string(gpu), id, 0 };
        if (cudaLaunchHostFunc(st, [](void* p) { static_cast<Span*>(p)->startNs = nowNs(); }, sp) != cudaSuccess) {
            cudaGetLastError();
            delete sp;
            return nullptr;
        }
        return sp;
    }
    static void end(cudaStream_t st, void* h)
    {
        if (!h) return;
        auto fn = [](void* p) {
            Span* sp = static_cast<Span*>(p);
            GpuWorkLog::add(sp->kind.c_str(), sp->id, sp->startNs, nowNs());
            delete sp;
        };
        // 積めなければ始まりのコールバックが後で走るので、消さずに残す（診断なので小さな漏れは許す）
        if (cudaLaunchHostFunc(st, fn, h) != cudaSuccess) cudaGetLastError();
    }
    static void mark(cudaStream_t st, const char* kind, int gpu, long long id) { end(st, begin(st, kind, gpu, id)); }
    // CPU で積んだ時刻（長さ 0）。GPU の区間と並べて、積むのが遅いのか GPU で待っているのかを見分ける
    static void cpuMark(const char* kind, long long id)
    {
        if (!GpuWorkLog::enabled()) return;
        const int64_t t = nowNs();
        GpuWorkLog::add(kind, id, t, t);
    }

private:
    struct Span { std::string kind; long long id; int64_t startNs; };
    static int64_t nowNs()
    {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }
};

#endif // GPUSPAN_H
