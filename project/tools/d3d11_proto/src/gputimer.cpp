#include "gputimer.h"

bool GpuTimer::init(ID3D11Device* dev)
{
    D3D11_QUERY_DESC dj{ D3D11_QUERY_TIMESTAMP_DISJOINT, 0 };
    D3D11_QUERY_DESC ts{ D3D11_QUERY_TIMESTAMP, 0 };
    for (Q& q : q_) {
        if (FAILED(dev->CreateQuery(&dj, &q.disjoint)) || FAILED(dev->CreateQuery(&ts, &q.t0))
            || FAILED(dev->CreateQuery(&ts, &q.t1)))
            return false;
    }
    return true;
}

void GpuTimer::begin(ID3D11DeviceContext* ctx, qint64 frame)
{
    // 古い順に取り出すので、まだ取られていない枠を使うことは普通ない（取りこぼしたら上書きする）
    for (int i = 0; i < kRing; ++i) {
        const int k = (cur_ + 1 + i) % kRing;
        if (!q_[k].pending || i == kRing - 1) { cur_ = k; break; }
    }
    Q& q = q_[cur_];
    q.frame = frame;
    q.pending = true;
    ctx->Begin(q.disjoint.Get());
    ctx->End(q.t0.Get());
}

void GpuTimer::end(ID3D11DeviceContext* ctx)
{
    if (cur_ < 0) return;
    Q& q = q_[cur_];
    ctx->End(q.t1.Get());
    ctx->End(q.disjoint.Get());
}

bool GpuTimer::take(ID3D11DeviceContext* ctx, qint64& frame, double& ms)
{
    int oldest = -1;
    for (int i = 0; i < kRing; ++i)
        if (q_[i].pending && (oldest < 0 || q_[i].frame < q_[oldest].frame)) oldest = i;
    if (oldest < 0) return false;
    Q& q = q_[oldest];
    D3D11_QUERY_DATA_TIMESTAMP_DISJOINT dj{};
    UINT64 t0 = 0, t1 = 0;
    const UINT noFlush = D3D11_ASYNC_GETDATA_DONOTFLUSH;
    if (ctx->GetData(q.disjoint.Get(), &dj, sizeof(dj), noFlush) != S_OK) return false;
    if (ctx->GetData(q.t0.Get(), &t0, sizeof(t0), noFlush) != S_OK) return false;
    if (ctx->GetData(q.t1.Get(), &t1, sizeof(t1), noFlush) != S_OK) return false;
    q.pending = false;
    frame = q.frame;
    ms = (dj.Disjoint || dj.Frequency == 0 || t1 < t0) ? -1.0 : double(t1 - t0) * 1000.0 / double(dj.Frequency);
    return true;
}
