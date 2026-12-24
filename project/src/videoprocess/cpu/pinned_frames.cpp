#include "src/videoprocess/cpu/pinned_frames.h"

#include <atomic>
#include <algorithm>
#include <cuda_runtime.h>
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/buffer.h>
#include <libavutil/imgutils.h>
#include <libavutil/pixdesc.h>
}
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace {
std::atomic<int64_t> g_pinnedBytes{0};   // 全デコーダ合計（free は池より後に来ることがあるので、オブジェクトの外で数える）
std::atomic<int>     g_freeDevice{0};    // cudaFreeHost を呼ぶときの GPU
constexpr int kAlign = 64;               // 行の揃え（FFmpeg の STRIDE_ALIGN 以上）

int64_t physicalMemoryBytes()
{
#ifdef _WIN32
    MEMORYSTATUSEX m{};
    m.dwLength = sizeof(m);
    if (GlobalMemoryStatusEx(&m)) return int64_t(m.ullTotalPhys);
    return 0;
#else
    const long pages = sysconf(_SC_PHYS_PAGES), page = sysconf(_SC_PAGE_SIZE);
    return pages > 0 && page > 0 ? int64_t(pages) * page : 0;
#endif
}
}

int64_t PinnedFramePool::budgetBytes()
{
    const int64_t cap = int64_t(6) << 30;
    const int64_t phys = physicalMemoryBytes();
    return phys > 0 ? std::min(cap, phys / 4) : (int64_t(2) << 30);
}

int64_t PinnedFramePool::prefetchBudgetBytes()
{
    return std::max(budgetBytes(), std::min(int64_t(16) << 30, physicalMemoryBytes() / 8));
}


PinnedFramePool::~PinnedFramePool() { release_pools(); }

void PinnedFramePool::attach(AVCodecContext* ctx, int device)
{
    device_ = device;
    g_freeDevice = device;
    ctx->opaque = this;
    ctx->get_buffer2 = &PinnedFramePool::get_buffer2;
}

void PinnedFramePool::detach(AVCodecContext* ctx)
{
    if (!ctx || ctx->opaque != this) return;
    ctx->get_buffer2 = avcodec_default_get_buffer2;
    ctx->opaque = nullptr;
}

void PinnedFramePool::release_pools()
{
    for (AVBufferPool*& p : pool_) av_buffer_pool_uninit(&p);   // 渡したコマが全部返ってから消える
    format_ = -1;
}

AVBufferRef* PinnedFramePool::alloc(void* opaque, size_t size)
{
    auto* self = static_cast<PinnedFramePool*>(opaque);
    if (g_pinnedBytes.load() + int64_t(size) <= budgetBytes()) {
        cudaSetDevice(self->device_);
        void* p = nullptr;
        if (cudaHostAlloc(&p, size, cudaHostAllocPortable) == cudaSuccess) {
            AVBufferRef* b = av_buffer_create(static_cast<uint8_t*>(p), size, &PinnedFramePool::free_pinned,
                                              reinterpret_cast<void*>(uintptr_t(size)), 0);
            if (b) { g_pinnedBytes += int64_t(size); return b; }
            cudaFreeHost(p);
        } else {
            cudaGetLastError();   // 失敗を残さない（転送の失敗の判定に混ざる）
        }
    }
    return av_buffer_alloc(size);   // 上限を超えた・確保できない: 普通のメモリ
}

void PinnedFramePool::free_pinned(void* opaque, uint8_t* data)
{
    cudaSetDevice(g_freeDevice.load());
    cudaFreeHost(data);
    g_pinnedBytes -= int64_t(uintptr_t(opaque));
}

// 形式・大きさに合わせて池を用意する（FFmpeg の既定の確保と同じ行の幅・面の大きさ）
bool PinnedFramePool::ensure(AVCodecContext* s, const AVFrame* f)
{
    if (f->format == format_ && f->width == width_ && f->height == height_) return true;
    release_pools();
    const AVPixelFormat fmt = static_cast<AVPixelFormat>(f->format);
    int w = f->width, h = f->height;
    int linesizeAlign[AV_NUM_DATA_POINTERS];
    avcodec_align_dimensions2(s, &w, &h, linesizeAlign);
    int ls[4] = {};
    for (;;) {
        if (av_image_fill_linesizes(ls, fmt, w) < 0) return false;
        bool unaligned = false;
        for (int i = 0; i < 4; i++) unaligned = unaligned || (ls[i] % kAlign) != 0;
        if (!unaligned) break;
        w += w & ~(w - 1);
    }
    ptrdiff_t lsp[4];
    for (int i = 0; i < 4; i++) lsp[i] = ls[i];
    size_t sizes[4] = {};
    if (av_image_fill_plane_sizes(sizes, fmt, h, lsp) < 0) return false;
    for (int i = 0; i < 4; i++) {
        linesize_[i] = ls[i];
        if (sizes[i] == 0) continue;
        pool_[i] = av_buffer_pool_init2(sizes[i] + 16 + kAlign - 1, this, &PinnedFramePool::alloc, nullptr);
        if (!pool_[i]) { release_pools(); return false; }
    }
    format_ = f->format;
    width_  = f->width;
    height_ = f->height;
    return true;
}

int PinnedFramePool::get_buffer2(AVCodecContext* s, AVFrame* f, int flags)
{
    auto* self = static_cast<PinnedFramePool*>(s->opaque);
    const AVPixFmtDescriptor* d = av_pix_fmt_desc_get(static_cast<AVPixelFormat>(f->format));
    if (!self || !d || (d->flags & (AV_PIX_FMT_FLAG_PAL | AV_PIX_FMT_FLAG_HWACCEL | AV_PIX_FMT_FLAG_BITSTREAM)))
        return avcodec_default_get_buffer2(s, f, flags);

    std::lock_guard<std::mutex> lock(self->mu_);   // フレーム並列のスレッドから同時に呼ばれる
    if (!self->ensure(s, f)) return avcodec_default_get_buffer2(s, f, flags);
    for (int i = 0; i < 4; i++) {
        if (!self->pool_[i]) continue;
        f->buf[i] = av_buffer_pool_get(self->pool_[i]);
        if (!f->buf[i]) { av_frame_unref(f); return AVERROR(ENOMEM); }
        f->data[i]     = f->buf[i]->data;
        f->linesize[i] = self->linesize_[i];
    }
    f->extended_data = f->data;
    return 0;
}
