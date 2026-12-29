#include "src/qmlui/present/vblankclock.h"
#include "src/main/__global__.h"
#include "src/main/renderdebug.h"
#include "src/qmlui/present/vblankmeasure.h"

#include <QWindow>
#include <QDebug>
#include <cmath>
#include <algorithm>
#include <cstdlib>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dxgi1_2.h>
#endif

VblankClock& VblankClock::instance()
{
    static VblankClock c;
    return c;
}

VblankClock::~VblankClock()
{
    stop();
}

void VblankClock::setWindow(QWindow* window)
{
#ifdef _WIN32
    if (!window) return;
    hwnd_.store(quintptr(window->winId()));
    if (!running_.exchange(true))
        thread_ = std::thread([this] { run(); });
#else
    Q_UNUSED(window);
#endif
}

void VblankClock::stop()
{
    if (running_.exchange(false) && thread_.joinable())
        thread_.join();   // WaitForVBlank は次の vblank で戻る（出力がないときは 50ms で回る。VRR の間は 1 周期で回る）
}

void VblankClock::setTick(QObject* receiver, TickFn fn)
{
    std::lock_guard<std::mutex> lock(tickMutex_);   // 外した後は送らない（送りかけの分は receiver と一緒に消える）
    tickReceiver_ = receiver;
    tickFn_ = receiver ? std::move(fn) : TickFn();
}

void VblankClock::postTick(qint64 vblankNs, int vblanks)
{
    std::lock_guard<std::mutex> lock(tickMutex_);
    if (!tickReceiver_ || !tickFn_) return;
    TickFn fn = tickFn_;
    const qint64 postNs = mono_now_ns();
    QMetaObject::invokeMethod(tickReceiver_, [fn, vblankNs, vblanks, postNs] { fn(vblankNs, vblanks, postNs); }, Qt::QueuedConnection);
}

bool VblankClock::grid(qint64& vbNs, double& perNs) const
{
    if (samples_.load(std::memory_order_acquire) < 8) return false;
    vbNs  = lastVblankNs_.load(std::memory_order_acquire);
    perNs = double(periodPs_.load(std::memory_order_acquire)) / 1000.0;
    // 古すぎる（モニターが寝ている・測りが止まった）ときは使わない
    return vbNs > 0 && perNs >= 3e6 && perNs <= 50e6 && mono_now_ns() - vbNs < qint64(perNs * 4);
}

#ifdef _WIN32
namespace {
// モニターの DXGI 出力（全アダプタから探す。マルチ GPU でもモニターがつながっている GPU の出力が見つかる）
IDXGIOutput* findOutput(HMONITOR mon)
{
    IDXGIFactory1* factory = nullptr;
    if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory))))
        return nullptr;
    IDXGIOutput* found = nullptr;
    IDXGIAdapter1* adapter = nullptr;
    for (UINT a = 0; !found && factory->EnumAdapters1(a, &adapter) != DXGI_ERROR_NOT_FOUND; ++a) {
        IDXGIOutput* o = nullptr;
        for (UINT i = 0; !found && adapter->EnumOutputs(i, &o) != DXGI_ERROR_NOT_FOUND; ++i) {
            DXGI_OUTPUT_DESC d;
            if (SUCCEEDED(o->GetDesc(&d)) && d.Monitor == mon) { found = o; o = nullptr; }
            if (o) o->Release();
        }
        adapter->Release();
    }
    factory->Release();
    return found;
}

// VRR の間の拍を刻むタイマー（高精度があればそれ。Windows 10 1803 から）
HANDLE createTickTimer()
{
    HANDLE t = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
    return t ? t : CreateWaitableTimerW(nullptr, TRUE, nullptr);
}

// mono_now_ns の時刻 ns まで眠る
void waitUntil(HANDLE timer, qint64 ns)
{
    const qint64 left = ns - mono_now_ns();
    if (left <= 0) return;
    LARGE_INTEGER due;
    due.QuadPart = -std::max<qint64>(1, left / 100);   // 相対時刻（100ns 単位、負）
    if (timer && SetWaitableTimer(timer, &due, 0, nullptr, nullptr, FALSE))
        WaitForSingleObject(timer, 100);
    else
        std::this_thread::sleep_for(std::chrono::nanoseconds(left));
}

// ウィンドウがモニター全体を覆っているか（全画面。枠の分はみ出していても覆っているとみなす）
bool coversMonitor(HWND hwnd, HMONITOR mon)
{
    RECT wr;
    MONITORINFO mi = {};
    mi.cbSize = sizeof(mi);
    if (!hwnd || !mon || !GetWindowRect(hwnd, &wr) || !GetMonitorInfoW(mon, &mi)) return false;
    const RECT& m = mi.rcMonitor;
    return wr.left <= m.left && wr.top <= m.top && wr.right >= m.right && wr.bottom >= m.bottom;
}
} // namespace
#endif

#ifdef _WIN32
struct VblankClock::Loop
{
    explicit Loop(VblankClock& c) : clock(c), timer(createTickTimer()) {}
    ~Loop()
    {
        if (output) output->Release();
        if (timer) CloseHandle(timer);
    }
    void run();

private:
    static constexpr int kCheckEvery = 30;   // モニター・全画面の出入りを見る間隔（拍の回数）

    VblankClock&          clock;
    HANDLE                timer;
    HMONITOR              monitor = nullptr;
    IDXGIOutput*          output = nullptr;
    double                nominalNs = 0;     // モニターのリフレッシュの周期（表示の構成。VRR では上限）。0 = VRR は見ない
    bool                  covers = false;    // ウィンドウがモニター全体を覆っている（全画面）
    int                   checkCount = 0;
    qint64                prevNs = 0;        // 前の拍の時刻
    VblankMeasure::Period period;            // 測った周期
    VblankMeasure::VrrFit fit;               // VRR の見分け
    int                   fitLogged = -1;    // ログに出した見分け（変わったときだけ出す）
    bool                  vrr = false;       // VRR なので、自分で刻む拍を使っている
    qint64                followNs = 0;      // follow で刻んでいる周期（0 = していない）
    bool                  seeded = false;    // follow から戻った直後: 測り終えるまで、モニターのリフレッシュの値で拍を続ける
    qint64                nextNs = 0;        // 自分で刻む拍の、次の時刻

    void watchWindow();
    void openMonitor(HMONITOR mon);
    void resetMeasure();
    void setVrr(bool on, const QString& why);
    void startSelf(double periodNs);
    void setFollow(qint64 periodNs);
    void tickFollow();
    void tickSelf(double periodNs);
    void tickVblank();
    bool detectVrr(qint64 nowNs, double intervalNs);
};

void VblankClock::Loop::run()
{
    while (clock.running_.load()) {
        if (const qint64 want = clock.followNs_.load(std::memory_order_acquire); want != followNs) setFollow(want);
        if (followNs > 0) { tickFollow(); continue; }
        watchWindow();
        if (!output) { std::this_thread::sleep_for(std::chrono::milliseconds(50)); continue; }
        if (vrr) tickSelf(nominalNs);
        else     tickVblank();
    }
}

// モニターが変わったか（ウィンドウを移した・出力を失った）・全画面の出入りを時々見る
void VblankClock::Loop::watchWindow()
{
    if (output && ++checkCount < kCheckEvery) return;
    checkCount = 0;
    const HWND hwnd = HWND(clock.hwnd_.load());
    const HMONITOR mon = hwnd ? MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST) : nullptr;
    if (mon != monitor || !output) openMonitor(mon);

    const bool c = coversMonitor(hwnd, mon);
    if (c != covers) {
        covers = c;
        // 自分で刻んでいたら vblank を待つ拍へ戻して測り直す。待っている間は VRR の数えかけを捨てない
        //（捨てると全画面に入ってから見分けるまでが延びる）
        setVrr(false, c ? QStringLiteral("全画面になった") : QStringLiteral("全画面を出た"));
    }
}

void VblankClock::Loop::openMonitor(HMONITOR mon)
{
    if (output) { output->Release(); output = nullptr; }
    setVrr(false, QStringLiteral("モニターが変わった"));
    monitor = mon;
    output = mon ? findOutput(mon) : nullptr;
    resetMeasure();
    fit.reset(); fitLogged = -1;
    nominalNs = 0;
    clock.monitorPs_.store(0, std::memory_order_release);
    if (!output) return;
    DXGI_OUTPUT_DESC d;
    output->GetDesc(&d);
    const double hz = VblankMeasure::refreshHz(d.DeviceName);
    nominalNs = hz >= 20 && hz <= 334 ? 1e9 / hz : 0;   // 周期 3〜50ms（grid と同じ範囲）でなければ VRR は見ない
    clock.monitorPs_.store(qint64(nominalNs * 1000.0), std::memory_order_release);
    RENDER_LOG << QString("[VblankClock] 測るモニター: %1（リフレッシュ %2Hz）")
                  .arg(QString::fromWCharArray(d.DeviceName)).arg(hz, 0, 'f', 3);
}

// 測り直し（モニターが変わった・拍を切り替えた）。拍は Period::kWarmup 回測るまで出さない
void VblankClock::Loop::resetMeasure()
{
    prevNs = 0;
    seeded = false;
    period.reset();
    clock.samples_.store(0, std::memory_order_release);
}

// VRR の間の自分で刻む拍へ切り替える / vblank を待つ拍へ戻す
void VblankClock::Loop::setVrr(bool on, const QString& why)
{
    if (on == vrr) return;
    vrr = on;
    resetMeasure();
    fit.reset(); fitLogged = -1;
    if (on) startSelf(nominalNs);
    clock.vrrClock_.store(on, std::memory_order_release);
    RENDER_LOG << QString("[VblankClock] %1 → 拍: %2").arg(why,
                  on ? QString("自分で刻む（%1Hz・周期 %2ms）").arg(1e9 / nominalNs, 0, 'f', 3).arg(nominalNs / 1e6, 0, 'f', 3)
                     : QStringLiteral("vblank を待つ（測り直す）"));
}

// 自分で刻み始める（resetMeasure の後に）
void VblankClock::Loop::startSelf(double periodNs)
{
    prevNs = mono_now_ns();
    nextNs = prevNs + qint64(periodNs);
    clock.periodPs_.store(qint64(periodNs * 1000.0), std::memory_order_release);
    clock.lastVblankNs_.store(prevNs, std::memory_order_release);
    clock.samples_.store(VblankMeasure::Period::kWarmup, std::memory_order_release);   // 周期は測らずに分かっている
}

// HMD の周期で刻む拍へ切り替える / モニターの vblank へ戻す（VRR だったかは測り直す）
void VblankClock::Loop::setFollow(qint64 periodNs)
{
    followNs = periodNs;
    vrr = false;
    resetMeasure();
    fit.reset(); fitLogged = -1;
    if (periodNs > 0) startSelf(double(periodNs));
    else if (nominalNs > 0) {   // 測り直す間に時計が無くなると、表示の間隔とペースが乱れる
        startSelf(nominalNs);
        seeded = true;
    }
    clock.vrrClock_.store(periodNs > 0, std::memory_order_release);
}

void VblankClock::Loop::tickFollow()
{
    const qint64 mark = clock.followMarkNs_.load(std::memory_order_acquire);
    if (mark > 0 && std::llabs(nextNs - mark) < followNs * 10)   // 1 回に 1 割ずつ寄せる（描き終わりの時刻は 1 ms ほど揺れる）
        nextNs += qint64(std::remainder(double(mark - nextNs), double(followNs)) * 0.1);
    tickSelf(double(followNs));
}

// 自分で刻む拍。拍の時刻は格子の時刻（起きた時刻ではない）。遅れて起きたら過ぎた拍は飛ばして、進んだ数を渡す
void VblankClock::Loop::tickSelf(double periodNs)
{
    waitUntil(timer, nextNs);
    const qint64 now    = mono_now_ns();
    const qint64 late   = std::max<qint64>(0, now - nextNs);
    const qint64 tickNs = nextNs + qint64(std::floor(double(late) / periodNs) * periodNs);
    const int vblanks   = std::max(1, int(std::lround(double(tickNs - prevNs) / periodNs)));
    nextNs = tickNs + qint64(periodNs);
    prevNs = tickNs;
    clock.lastVblankNs_.store(tickNs, std::memory_order_release);
    clock.postTick(tickNs, vblanks);
}

// 固定リフレッシュ: vblank を待って、時刻と周期を記録し、拍を送る
void VblankClock::Loop::tickVblank()
{
    if (FAILED(output->WaitForVBlank())) {
        output->Release(); output = nullptr;   // モードの切り替えなど。次の watchWindow で取り直す
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        return;
    }
    const qint64 now = mono_now_ns();
    int vblanks = 1;   // 前の拍から何 vblank 進んだか（このスレッドが遅れて取りこぼした分も数える）
    const double unit = seeded && !period.ready() ? nominalNs : period.ns();
    if (prevNs > 0 && unit > 0) vblanks = std::max(1, int(std::lround(double(now - prevNs) / unit)));
    if (prevNs > 0) {
        const double dt = double(now - prevNs);
        const bool added = period.add(dt);
        if (seeded && !period.ready()) clock.lastVblankNs_.store(now, std::memory_order_release);
        else if (added) {
            clock.periodPs_.store(qint64(period.ns() * 1000.0), std::memory_order_release);
            clock.lastVblankNs_.store(now, std::memory_order_release);
            clock.samples_.store(period.count(), std::memory_order_release);
        }
        if (detectVrr(now, dt)) return;   // 自分で刻む拍へ切り替えた（この vblank の拍は送らない）
    }
    prevNs = now;
    if (period.ready() || seeded) clock.postTick(now, vblanks);
}

// VRR の見分け（250ms の区切りごと）。VRR と分かったら自分で刻む拍へ切り替えて true
bool VblankClock::Loop::detectVrr(qint64 nowNs, double intervalNs)
{
    if (!fit.add(nowNs, intervalNs, nominalNs)) return false;
    const int v = fit.vrr() ? 1 : 0;
    if (v != fitLogged) {
        fitLogged = v;
        RENDER_LOG << QString("[VblankClock] vblank の間隔のリフレッシュ（%1ms）の整数倍からのずれ: 平均 %2ms（周期の %3%、直近 250ms %4 回）→ %5")
                      .arg(nominalNs / 1e6, 0, 'f', 3)
                      .arg(fit.meanNs() / 1e6, 0, 'f', 3).arg(fit.meanNs() / nominalNs * 100, 0, 'f', 1).arg(fit.count())
                      .arg(v ? QStringLiteral("VRR で動いている") : QStringLiteral("固定リフレッシュ"));
    }
    if (!fit.vrr()) return false;
    setVrr(true, QStringLiteral("VRR で動いている（vblank の間隔が整数倍から同じ向きにずれる）"));
    return true;
}
#endif

void VblankClock::run()
{
#ifdef _WIN32
    Loop(*this).run();
#endif
}
