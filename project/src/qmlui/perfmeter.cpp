#include "src/qmlui/perfmeter.h"

#include <QOpenGLFunctions_4_5_Core>
#include <QVariantList>
#include <algorithm>
#include <cmath>

QVariantMap PerfMeter::Acc::toMap() const
{
    // n == 0 のときは avg / max を -1（HUD は「—」を出す）
    QVariantMap m;
    m["avg"] = n ? sum / n : -1.0;
    m["max"] = n ? max : -1.0;
    m["n"]   = n;
    return m;
}

void PerfMeter::setEnabled(bool on)
{
    if (on_ == on) return;
    on_ = on;
    // 切り替えたら集計をやり直す（OFF の間の古い値を混ぜない）
    for (Slot& s : slots_) {
        s.used = false;
        for (bool& b : s.mark) b = false;
        s.cuda = s.cudaFilter = s.cudaDisplay = s.cudaHist = false;
    }
    cur_ = -1;
    haveLast_ = false;
    decode_.clear(); convert_.clear(); filter_.clear(); display_.clear(); hist_.clear(); cpu_.clear(); interval_ms_.clear();
    transfer_.clear(); transferGbps_.clear(); ratio_.clear(); compress_.clear(); expand_.clear();
    fetch_.clear(); decomp_.clear(); inv_.clear();
    intervals_.clear();
    parts_.clear();
    present_.clear(); latency_.clear(); presentIntervals_.clear();
    frameSkips_ = 0; overwritten_ = 0;
}

void PerfMeter::create(QOpenGLFunctions_4_5_Core* gl)
{
    if (created_) return;
    for (Slot& s : slots_) {
        if (gl) gl->glGenQueries(kGlMarks, s.query);   // GL 版の処理パスを使うときだけ（gl = engine の GL の文脈）
        for (cudaEvent_t& e : s.ev) cudaEventCreate(&e);   // 時間を測るので DisableTiming は付けない
    }
    created_ = true;
}

void PerfMeter::destroy(QOpenGLFunctions_4_5_Core* gl)
{
    if (!created_) return;
    for (Slot& s : slots_) {
        if (gl) gl->glDeleteQueries(kGlMarks, s.query);
        for (cudaEvent_t& e : s.ev) { if (e) cudaEventDestroy(e); e = nullptr; }
    }
    created_ = false;
}

void PerfMeter::frameBegin(QOpenGLFunctions_4_5_Core* gl)
{
    cur_ = -1;
    if (!on_) return;
    create(gl);
    collect(gl);

    // フレーム間隔（新しいフレームを受け取った間隔）
    if (haveLast_) {
        const double ms = interval_.nsecsElapsed() / 1e6;
        interval_ms_.add(ms);
        intervals_.push_back(float(ms));
    }
    interval_.restart();
    haveLast_ = true;
    frameCpu_.restart();

    // 空いている slot を使う。全部が結果待ちならこのフレームは GPU 側を測らない（待たない）
    Slot& s = slots_[next_];
    if (s.used) return;
    cur_ = next_;
    next_ = (next_ + 1) % kRing;
    s.used = true;
    for (bool& b : s.mark) b = false;
    s.cuda = false;
    s.cudaFilter = false;
    s.cudaDisplay = false;
    s.cudaHist = false;
}

void PerfMeter::convertBegin(cudaStream_t st)
{
    if (!on_ || cur_ < 0) return;
    cudaEventRecord(slots_[cur_].ev[0], st);
}

void PerfMeter::convertEnd(cudaStream_t st)
{
    if (!on_ || cur_ < 0) return;
    cudaEventRecord(slots_[cur_].ev[1], st);
    slots_[cur_].cuda = true;
}

void PerfMeter::filterCudaBegin(cudaStream_t st)
{
    if (!on_ || cur_ < 0) return;
    cudaEventRecord(slots_[cur_].ev[2], st);
}

void PerfMeter::filterCudaEnd(cudaStream_t st)
{
    if (!on_ || cur_ < 0) return;
    cudaEventRecord(slots_[cur_].ev[3], st);
    slots_[cur_].cudaFilter = true;
}

void PerfMeter::displayCudaBegin(cudaStream_t st)
{
    if (!on_ || cur_ < 0) return;
    cudaEventRecord(slots_[cur_].ev[4], st);
}

void PerfMeter::displayCudaEnd(cudaStream_t st)
{
    if (!on_ || cur_ < 0) return;
    cudaEventRecord(slots_[cur_].ev[5], st);
    slots_[cur_].cudaDisplay = true;
}

void PerfMeter::histCudaBegin(cudaStream_t st)
{
    if (!on_ || cur_ < 0) return;
    cudaEventRecord(slots_[cur_].ev[6], st);
}

void PerfMeter::histCudaEnd(cudaStream_t st)
{
    if (!on_ || cur_ < 0) return;
    cudaEventRecord(slots_[cur_].ev[7], st);
    slots_[cur_].cudaHist = true;
}

void PerfMeter::glMark(QOpenGLFunctions_4_5_Core* gl, GlMark m)
{
    if (!on_ || cur_ < 0) return;
    gl->glQueryCounter(slots_[cur_].query[m], GL_TIMESTAMP);
    slots_[cur_].mark[m] = true;
}

void PerfMeter::addDecode(double ms)
{
    if (on_) decode_.add(ms);
}

void PerfMeter::addTransfer(double ms, double gbps)
{
    if (!on_) return;
    transfer_.add(ms);
    transferGbps_.add(gbps);
}

void PerfMeter::addTransferCodec(double ratio, double compressMs, double expandMs)
{
    if (!on_) return;
    ratio_.add(ratio);
    compress_.add(compressMs);
    expand_.add(expandMs);
}

void PerfMeter::addExpandParts(double fetchMs, double decompMs, double invMs)
{
    if (!on_) return;
    fetch_.add(fetchMs); decomp_.add(decompMs); inv_.add(invMs);
}

void PerfMeter::addDecodeBreakdown(const QVariantList& parts)
{
    if (!on_) return;
    for (const QVariant& v : parts) {
        const QVariantMap p = v.toMap();
        const QString key = p.value("key").toString();
        auto it = std::find_if(parts_.begin(), parts_.end(), [&](const Part& x) { return x.key == key; });
        if (it == parts_.end()) { parts_.push_back({ key, p.value("label").toString(), {} }); it = parts_.end() - 1; }
        it->acc.add(p.value("ms").toDouble());
    }
}

void PerfMeter::addPresent(double intervalMs, double latencyMs, int frameStep, int overwritten)
{
    if (!on_) return;
    if (intervalMs >= 0) {
        present_.add(intervalMs);
        presentIntervals_.push_back(float(intervalMs));
    }
    if (latencyMs >= 0) latency_.add(latencyMs);
    const int step = frameStep < 0 ? -frameStep : frameStep;
    if (step > 1) frameSkips_ += step - 1;
    overwritten_ += overwritten;
}

void PerfMeter::frameEnd()
{
    if (!on_) return;
    cpu_.add(frameCpu_.nsecsElapsed() / 1e6);
    cur_ = -1;
}

// 結果が届いた slot を集計する（待たない。届いていなければ次の機会に）
void PerfMeter::collect(QOpenGLFunctions_4_5_Core* gl)
{
    for (Slot& s : slots_) {
        if (!s.used) continue;
        // CUDA（変換・処理パスの CUDA 版）
        if (s.cuda && cudaEventQuery(s.ev[1]) != cudaSuccess) continue;
        if (s.cudaFilter && cudaEventQuery(s.ev[3]) != cudaSuccess) continue;
        if (s.cudaDisplay && cudaEventQuery(s.ev[5]) != cudaSuccess) continue;
        if (s.cudaHist && cudaEventQuery(s.ev[7]) != cudaSuccess) continue;
        // GL: 最後に打った点が届いていれば全部届いている（GPU は順に進む）
        int last = -1;
        for (int m = 0; m < kGlMarks; ++m) if (s.mark[m]) last = m;
        if (last >= 0 && gl) {
            GLint avail = 0;
            gl->glGetQueryObjectiv(s.query[last], GL_QUERY_RESULT_AVAILABLE, &avail);
            if (!avail) continue;
        }
        if (s.cuda) {
            float ms = 0;
            if (cudaEventElapsedTime(&ms, s.ev[0], s.ev[1]) == cudaSuccess) convert_.add(ms);
            else cudaGetLastError();
        }
        auto elapsed = [&](bool measured, int a, int b, Acc& acc) {
            if (!measured) return;
            float ms = 0;
            if (cudaEventElapsedTime(&ms, s.ev[a], s.ev[b]) == cudaSuccess) acc.add(ms);
            else cudaGetLastError();
        };
        elapsed(s.cudaFilter, 2, 3, filter_);
        elapsed(s.cudaDisplay, 4, 5, display_);
        elapsed(s.cudaHist, 6, 7, hist_);
        auto stamp = [&](int m) { GLuint64 t = 0; gl->glGetQueryObjectui64v(s.query[m], GL_QUERY_RESULT, &t); return t; };
        if (gl && s.mark[FilterBegin] && s.mark[FilterEnd])
            filter_.add((stamp(FilterEnd) - stamp(FilterBegin)) / 1e6);
        s.used = false;
    }
}

QVariantMap PerfMeter::take()
{
    QVariantMap m;
    m["decode"]   = decode_.toMap();
    m["convert"]  = convert_.toMap();
    m["filter"]   = filter_.toMap();
    m["display"]  = display_.toMap();
    m["hist"]     = hist_.toMap();
    m["cpu"]      = cpu_.toMap();
    m["interval"] = interval_ms_.toMap();
    m["transfer"] = transfer_.toMap();
    m["transferGbps"] = transferGbps_.n ? transferGbps_.sum / transferGbps_.n : -1.0;   // 平均の転送速度（GB/s）
    m["xferRatio"]    = ratio_.n ? ratio_.sum / ratio_.n : -1.0;                     // 圧縮率（元 ÷ 圧縮後。圧縮転送のときだけ）
    m["compress"]     = compress_.toMap();                                            // 別 GPU での前処理と圧縮
    m["expand"]       = expand_.toMap();
    QVariantList dp;                                                                  // デコード（待ち）の内訳
    for (Part& p : parts_) {
        QVariantMap e = p.acc.toMap();
        e["label"] = p.label;
        dp << e;
    }
    m["decodeParts"] = dp;
    parts_.clear();
    QVariantList ep;                                                                  // 展開の内訳
    if (fetch_.n > 0) {
        auto part = [&](const Acc& a, const char* label) { QVariantMap e = a.toMap(); e["label"] = QString::fromUtf8(label); ep << e; };
        part(fetch_,  "Fetch");
        part(decomp_, "nvCOMP decompress");
        part(inv_,    "Delta decode + write");
    }
    m["expandParts"] = ep;
    fetch_.clear(); decomp_.clear(); inv_.clear();                                              // 表示用 GPU での取り込み・展開
    QVariantList iv;
    iv.reserve(int(intervals_.size()));
    for (float v : intervals_) iv << double(v);
    m["intervals"] = iv;
    // 表示（画面に出たフレーム）。present.sd = 表示間隔の標準偏差（ばらつき）
    {
        QVariantMap pm = present_.toMap();
        double sd = -1.0;
        const size_t n = presentIntervals_.size();
        if (n >= 2) {
            double mean = 0;
            for (float v : presentIntervals_) mean += v;
            mean /= double(n);
            double var = 0;
            for (float v : presentIntervals_) var += (v - mean) * (v - mean);
            sd = std::sqrt(var / double(n - 1));
        }
        pm["sd"] = sd;
        m["present"] = pm;
        QVariantList pv;
        pv.reserve(int(n));
        for (float v : presentIntervals_) pv << double(v);
        m["presentIntervals"] = pv;
        m["latency"]     = latency_.toMap();
        m["frameSkips"]  = frameSkips_;
        m["overwritten"] = overwritten_;
        present_.clear(); latency_.clear(); presentIntervals_.clear();
        frameSkips_ = 0; overwritten_ = 0;
    }
    decode_.clear(); convert_.clear(); filter_.clear(); display_.clear(); hist_.clear(); cpu_.clear(); interval_ms_.clear();
    transfer_.clear(); transferGbps_.clear(); ratio_.clear(); compress_.clear(); expand_.clear();
    intervals_.clear();
    return m;
}
