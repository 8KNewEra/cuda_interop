#ifndef VBLANKCLOCK_H
#define VBLANKCLOCK_H

// ==============================================================
// VblankClock（ウィンドウがあるモニターの vblank の時計）
//   専用のスレッドがそのモニターの DXGI 出力で WaitForVBlank を回し、時刻と周期（間隔の移動平均）を記録する。
//   ウィンドウが別のモニターへ移ったら取り直す。測れない間は grid() が false（呼び出し側は DWM に戻る）。
//   拍（setTick）: vblank のたびに受け手（GUI）へ時刻と進んだ vblank の数を届ける（docs/RENDER_CORE.md 1.2・2.1）
// ==============================================================

#include <QtGlobal>
#include <QObject>
#include <atomic>
#include <functional>
#include <mutex>
#include <thread>

class QWindow;

class VblankClock
{
public:
    static VblankClock& instance();

    // 測るウィンドウ（GUI スレッドから。初回でスレッドを起こす）
    void setWindow(QWindow* window);
    // 止める（アプリの終了前。GUI スレッドから）
    void stop();

    // 直近の vblank の時刻（mono_now_ns）と周期（ns）。測れていなければ false
    bool grid(qint64& vbNs, double& perNs) const;

    // 拍の受け手（GUI スレッドから。receiver = nullptr で外す）。fn は receiver のスレッドで呼ばれる。
    //   postNs = この拍を受け手のスレッドへ送った時刻（診断: GUI スレッドに届くまでの遅れ。GuiActivity）
    using TickFn = std::function<void(qint64 vblankNs, int vblanks, qint64 postNs)>;
    void setTick(QObject* receiver, TickFn fn);

private:
    VblankClock() = default;
    ~VblankClock();
    void run();

    std::thread           thread_;
    std::atomic<bool>     running_{false};
    std::atomic<quintptr> hwnd_{0};
    std::atomic<qint64>   lastVblankNs_{0};
    std::atomic<qint64>   periodPs_{0};     // 周期（ピコ秒。atomic に double を置かないため）
    std::atomic<int>      samples_{0};      // 今の出力で測った vblank の数（少ないうちは使わない）
    std::mutex            tickMutex_;       // 拍の受け手（setTick）
    QObject*              tickReceiver_ = nullptr;
    TickFn                tickFn_;
    void postTick(qint64 vblankNs, int vblanks);
};

#endif // VBLANKCLOCK_H
