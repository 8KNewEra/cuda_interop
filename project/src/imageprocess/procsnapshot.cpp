#include "src/imageprocess/procsnapshot.h"

ProcParamsHub& ProcParamsHub::instance()
{
    static ProcParamsHub hub;
    return hub;
}

ProcSnapshotPtr ProcParamsHub::publish(const ProcParams& p)
{
    auto s = std::make_shared<ProcSnapshot>();
    s->params = p;   // 写しは鍵の外で作る（トーンカーブの表 256 × 3 を含む）
    std::lock_guard<std::mutex> lk(m_);
    s->version = next_++;
    cur_ = s;
    return cur_;
}

ProcSnapshotPtr ProcParamsHub::current() const
{
    std::lock_guard<std::mutex> lk(m_);
    return cur_;
}
