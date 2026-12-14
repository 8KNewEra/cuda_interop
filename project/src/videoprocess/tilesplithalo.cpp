// TileSplitProc の縁の受け渡し（別の GPU の隣のタイルから。docs/IMG_PROCESS_CORE.md 5.7）
//   GPU 間の細い 2D コピー（cudaMemcpy3DPeerAsync）は、P2P が無いとドライバがメインメモリを通して細かく分けて写し、
//   積むスレッドも止まって遅い（3-4b の計測: 1 コマ 60 ms 超）。そこで:
//     送る側: 縁の片を自分の GPU の中で 1 つの領域に詰め（2D コピー）、ページ固定のメインメモリへ 1 回で送る
//     受ける側: 送った GPU の haloSent を待ってから、片ごとに取り込み（連続）、作業画像の縁へ写す（2D コピー）
//   P2P があってもなくても同じ経路。メインメモリの領域は 1 組だけで、次のコマの変換が前のコマの全 GPU の
//   finalDone を待つ（TileSplitProc::run の 1.）ので、取り込み終える前に上書きされない
#include "src/videoprocess/tilesplitproc.h"
#include "src/main/apicheck.h"

#include <QDebug>
#include <algorithm>

// 別の GPU の隣のタイルから受け取る縁の片（halo の幅）。sendBytes / recvBytes があれば GPU ごとの合計を返す
std::vector<TileSplitProc::HaloSeg> TileSplitProc::haloPlan(int halo, std::map<int, size_t>* sendBytes,
                                                            std::map<int, size_t>* recvBytes) const
{
    std::vector<HaloSeg> segs;
    std::map<int, size_t> sendOff, recvOff;
    if (halo <= 0) return segs;
    for (int q = 0; q < l_.count; ++q) {
        const Rect e = workRect(q, halo);
        for (int n = 0; n < l_.count; ++n) {
            if (n == q || l_.gpu[n] == l_.gpu[q]) continue;
            const Rect tn = tileRect(n);
            HaloSeg s;
            s.dst = q; s.src = n;
            s.r.x0 = std::max(e.x0, tn.x0); s.r.y0 = std::max(e.y0, tn.y0);
            s.r.x1 = std::min(e.x1, tn.x1); s.r.y1 = std::min(e.y1, tn.y1);
            if (s.r.w() <= 0 || s.r.h() <= 0) continue;
            s.bytes   = size_t(s.r.w()) * bpp_ * size_t(s.r.h());
            s.sendOff = sendOff[l_.gpu[n]];
            s.recvOff = recvOff[l_.gpu[q]];
            const auto G = gpus_.find(l_.gpu[n]);
            s.hostOff = (G != gpus_.end() ? G->second.haloHostBase : 0) + s.sendOff;
            sendOff[l_.gpu[n]] += s.bytes;
            recvOff[l_.gpu[q]] += s.bytes;
            segs.push_back(s);
        }
    }
    if (sendBytes) *sendBytes = sendOff;
    if (recvBytes) *recvBytes = recvOff;
    return segs;
}

// 縁が最大（kMaxProcHalo）のときの大きさで確保する（片の大きさは縁が細いほど小さいので、どの縁でも入る）
bool TileSplitProc::haloAlloc()
{
    std::map<int, size_t> send, recv;
    haloPlan(CUDA_ImageProcess::kMaxProcHalo, &send, &recv);
    size_t host = 0;
    bool ok = true;
    for (auto& [g, G] : gpus_) {
        G.haloHostBase = host;
        G.haloSendCap  = send[g];
        G.haloRecvCap  = recv[g];
        host += G.haloSendCap;
        ok = ok && CUDA_OK(cudaSetDevice(g));
        if (ok && G.haloSendCap) ok = CUDA_OK(cudaMalloc(&G.haloSend, G.haloSendCap));
        if (ok && G.haloRecvCap) ok = CUDA_OK(cudaMalloc(&G.haloRecv, G.haloRecvCap));
    }
    haloHostBytes_ = host;
    // どの GPU のストリームからも使う（Portable）
    if (ok && host) ok = CUDA_OK(cudaHostAlloc(reinterpret_cast<void**>(&haloHost_), host, cudaHostAllocPortable));
    if (ok)
        qInfo().noquote() << QString("[split] 縁の受け渡し: メインメモリ経由で 1 コマ 最大 %1 MB（GPU 間の片 %2 個）")
                                 .arg(host / 1e6, 0, 'f', 2)
                                 .arg(haloPlan(CUDA_ImageProcess::kMaxProcHalo, nullptr, nullptr).size());
    return ok;
}

void TileSplitProc::haloRelease()
{
    for (auto& [g, G] : gpus_) {
        if (!G.haloSend && !G.haloRecv) continue;
        if (cudaSetDevice(g) != cudaSuccess) { cudaGetLastError(); continue; }
        if (G.haloSend) CUDA_OK(cudaFree(G.haloSend));
        if (G.haloRecv) CUDA_OK(cudaFree(G.haloRecv));
        G.haloSend = G.haloRecv = nullptr;
        G.haloSendCap = G.haloRecvCap = 0;
    }
    if (haloHost_) CUDA_OK(cudaFreeHost(haloHost_));
    haloHost_ = nullptr;
    haloHostBytes_ = 0;
}

// 送る側（current は g）: この GPU のタイルの片を詰めて、メインメモリの自分の分へ 1 回で送る
bool TileSplitProc::haloSend(int g, Gpu& G, const std::vector<HaloSeg>& segs, int halo)
{
    bool ok = true;
    size_t total = 0;
    for (const HaloSeg& s : segs) {
        if (l_.gpu[s.src] != g) continue;
        const Rect en = workRect(s.src, halo);
        const size_t row = size_t(s.r.w()) * bpp_;
        const char* sp = static_cast<const char*>(work_[s.src].ptr) + size_t(s.r.y0 - en.y0) * work_[s.src].pitch
                       + size_t(s.r.x0 - en.x0) * bpp_;
        if (s.sendOff + s.bytes > G.haloSendCap) return false;
        ok = ok && CUDA_OK(cudaMemcpy2DAsync(G.haloSend + s.sendOff, row, sp, work_[s.src].pitch, row, size_t(s.r.h()),
                                             cudaMemcpyDeviceToDevice, G.stream));
        total = std::max(total, s.sendOff + s.bytes);
    }
    if (ok && total)
        ok = CUDA_OK(cudaMemcpyAsync(haloHost_ + G.haloHostBase, G.haloSend, total, cudaMemcpyDeviceToHost, G.stream));
    return ok;
}

// 受ける側（current は g）: タイル q の片を取り込んで縁へ写す。送った GPU の haloSent は呼ぶ前に待たせてある
bool TileSplitProc::haloRecv(int g, Gpu& G, const std::vector<HaloSeg>& segs, int q, int halo)
{
    (void)g;
    bool ok = true;
    const Rect e = workRect(q, halo);
    for (const HaloSeg& s : segs) {
        if (s.dst != q) continue;
        if (s.recvOff + s.bytes > G.haloRecvCap) return false;
        const size_t row = size_t(s.r.w()) * bpp_;
        char* d = static_cast<char*>(work_[q].ptr) + size_t(s.r.y0 - e.y0) * work_[q].pitch + size_t(s.r.x0 - e.x0) * bpp_;
        ok = ok && CUDA_OK(cudaMemcpyAsync(G.haloRecv + s.recvOff, haloHost_ + s.hostOff, s.bytes, cudaMemcpyHostToDevice, G.stream))
                && CUDA_OK(cudaMemcpy2DAsync(d, work_[q].pitch, G.haloRecv + s.recvOff, row, row, size_t(s.r.h()),
                                             cudaMemcpyDeviceToDevice, G.stream));
    }
    return ok;
}
