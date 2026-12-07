#include "src/qmlui/vblankclock.h"
#include "src/main/__global__.h"
#include "src/main/renderdebug.h"
#include "src/qmlui/vrrprobe.h"

#include <QWindow>
#include <QDebug>
#include <cmath>
#include <algorithm>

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

void VblankClock::run()
{
#ifdef _WIN32
    HMONITOR     curMon = nullptr;
    IDXGIOutput* output = nullptr;
    qint64       prevNs = 0;         // 前の拍の時刻
    double       perNs  = 0;         // 測った周期（移動平均）
    double       firstDt[8] = {};    // 測り始めの 8 回の間隔（中央値を周期の始まりにする）
    int          checkCount = 0;
    double       nominalNs = 0;      // モニターのリフレッシュの周期（表示の構成。VRR では上限）
    bool         covers = false;     // ウィンドウがモニター全体を覆っている（全画面）
    VrrProbe::GridFit fit;           // vblank の間隔がリフレッシュの整数倍か（VRR の見分け）
    int          fitLogged = -1;     // ログに出した見分け（変わったときだけ出す）
    bool         vrr = false;        // VRR の間の自分で刻む時計を使っている
    qint64       vrrNextNs = 0;      // 次の拍の時刻
    HANDLE       timer = createTickTimer();

    // 測り直し（モニターが変わった・時計を切り替えた）。拍は 8 回測るまで出さない
    auto resetMeasure = [&] {
        prevNs = 0; perNs = 0;
        samples_.store(0, std::memory_order_release);
    };
    // VRR の時計へ切り替える / 戻す
    auto setVrr = [&](bool on, const QString& why) {
        if (on == vrr) return;
        vrr = on;
        resetMeasure();
        fit.reset(); fitLogged = -1;
        if (on) {
            prevNs    = mono_now_ns();
            vrrNextNs = prevNs + qint64(nominalNs);
            periodPs_.store(qint64(nominalNs * 1000.0), std::memory_order_release);
            lastVblankNs_.store(prevNs, std::memory_order_release);
            samples_.store(8, std::memory_order_release);   // 周期は測らずに分かっている
        }
        vrrClock_.store(on, std::memory_order_release);
        RENDER_LOG << QString("[VblankClock] %1 → 拍: %2").arg(why,
                      on ? QString("自分で刻む（%1Hz・周期 %2ms）").arg(1e9 / nominalNs, 0, 'f', 3).arg(nominalNs / 1e6, 0, 'f', 3)
                         : QStringLiteral("vblank を待つ（測り直す）"));
    };

    while (running_.load()) {
        // モニターが変わったか（ウィンドウを移した）・全画面の出入りを時々見る
        if (!output || ++checkCount >= 30) {
            checkCount = 0;
            const HWND hwnd = HWND(hwnd_.load());
            const HMONITOR mon = hwnd ? MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST) : nullptr;
            if (mon != curMon || !output) {
                if (output) { output->Release(); output = nullptr; }
                setVrr(false, QStringLiteral("モニターが変わった"));
                curMon = mon;
                output = mon ? findOutput(mon) : nullptr;
                resetMeasure();
                fit.reset(); fitLogged = -1;
                nominalNs = 0;
                if (output) {
                    DXGI_OUTPUT_DESC d;
                    output->GetDesc(&d);
                    const double hz = VrrProbe::refreshHz(d.DeviceName);
                    nominalNs = hz >= 20 && hz <= 334 ? 1e9 / hz : 0;   // 周期 3〜50ms（grid と同じ範囲）でなければ VRR は見ない
                    RENDER_LOG << QString("[VblankClock] 測るモニター: %1（リフレッシュ %2Hz）")
                                  .arg(QString::fromWCharArray(d.DeviceName)).arg(hz, 0, 'f', 3);
                }
            }
            const bool c = coversMonitor(hwnd, mon);
            if (c != covers) {
                covers = c;
                // 自分で刻んでいたら vblank を待つ拍へ戻して測り直す。待っている間は数えかけを捨てない
                //（捨てると全画面に入ってから見分けるまでが延びる）
                setVrr(false, c ? QStringLiteral("全画面になった") : QStringLiteral("全画面を出た"));
            }
        }
        if (!output) { std::this_thread::sleep_for(std::chrono::milliseconds(50)); continue; }

        if (vrr) {
            // VRR: リフレッシュの上限の周期で拍を刻む。遅れて起きたら過ぎた拍は飛ばして、進んだ数を渡す
            waitUntil(timer, vrrNextNs);
            const qint64 now = mono_now_ns();
            const qint64 late = std::max<qint64>(0, now - vrrNextNs);
            const qint64 tickNs = vrrNextNs + qint64(std::floor(double(late) / nominalNs) * nominalNs);
            const int vblanks = std::max(1, int(std::lround(double(tickNs - prevNs) / nominalNs)));
            vrrNextNs = tickNs + qint64(nominalNs);
            prevNs = tickNs;
            lastVblankNs_.store(tickNs, std::memory_order_release);
            postTick(tickNs, vblanks);
            continue;
        }

        if (FAILED(output->WaitForVBlank())) {
            output->Release(); output = nullptr;   // モードの切り替えなど。取り直す
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            continue;
        }
        const qint64 now = mono_now_ns();
        int vblanks = 1;   // 前の拍から何 vblank 進んだか（このスレッドが遅れて取りこぼした分も数える）
        if (prevNs > 0 && perNs > 0) vblanks = std::max(1, int(std::lround(double(now - prevNs) / perNs)));
        if (prevNs > 0) {
            const double dt = double(now - prevNs);
            if (dt >= 3e6 && dt <= 50e6) {
                const int s0 = samples_.load(std::memory_order_relaxed);
                if (s0 < 8) {
                    // 測り始めの 8 回はそれまでの間隔の中央値を周期にする。最初の 1 回をそのまま使うと、全画面を出た直後の
                    // 延びた間隔（240Hz で 11.8ms）を掴み、本当の間隔は k = 0 で平均に入らず戻らなかった。一番短い間隔にすると
                    // 起きる時刻の揺れで縮んだ間隔を掴んだ（240Hz で 4.04ms）（2026-12-07）
                    firstDt[s0] = dt;
                    double sorted[8];
                    std::copy(firstDt, firstDt + s0 + 1, sorted);
                    std::sort(sorted, sorted + s0 + 1);
                    perNs = sorted[s0 / 2];
                } else {
                    // 1 周期ぶんの間隔だけ平均に入れる（取りこぼして 2 周期ぶん空いたものは入れない）
                    const double k = std::round(dt / perNs);
                    if (k >= 1 && k <= 3) perNs += (dt / k - perNs) * 0.02;
                }
                periodPs_.store(qint64(perNs * 1000.0), std::memory_order_release);
                lastVblankNs_.store(now, std::memory_order_release);
                const int s = samples_.load(std::memory_order_relaxed);
                if (s < 1000000) samples_.store(s + 1, std::memory_order_release);
            }
            // VRR の見分け: 間隔のリフレッシュの整数倍からのずれの平均（250ms ごと）
            if (fit.add(now, dt, nominalNs)) {
                const int v = fit.vrr() ? 1 : 0;
                if (v != fitLogged) {
                    fitLogged = v;
                    RENDER_LOG << QString("[VblankClock] vblank の間隔のリフレッシュ（%1ms）の整数倍からのずれ: 平均 %2ms（周期の %3%）・15% より外れた間隔 %4%（直近 250ms %5 回）→ %6")
                                  .arg(nominalNs / 1e6, 0, 'f', 3)
                                  .arg(fit.meanNs() / 1e6, 0, 'f', 3).arg(fit.meanNs() / nominalNs * 100, 0, 'f', 1)
                                  .arg(fit.ratio() * 100, 0, 'f', 0).arg(fit.count())
                                  .arg(v ? QStringLiteral("VRR で動いている") : QStringLiteral("固定リフレッシュ"));
                }
                if (fit.vrr()) {
                    prevNs = now;
                    setVrr(true, QStringLiteral("VRR で動いている（vblank の間隔が整数倍から同じ向きにずれる）"));
                    continue;
                }
            }
        }
        prevNs = now;
        if (samples_.load(std::memory_order_relaxed) >= 8) postTick(now, vblanks);
    }
    if (output) output->Release();
    if (timer) CloseHandle(timer);
#endif
}
