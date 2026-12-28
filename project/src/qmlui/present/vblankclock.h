#ifndef VBLANKCLOCK_H
#define VBLANKCLOCK_H

// ==============================================================
// VblankClock（ウィンドウがあるモニターの vblank の時計）
//   専用のスレッドがそのモニターの DXGI 出力で WaitForVBlank を回し、時刻と周期を記録する（VblankMeasure::Period）。
//   ウィンドウが別のモニターへ移ったら取り直す。測れない間は grid() が false（呼び出し側は DWM に戻る）。
//   拍（setTick）: vblank のたびに受け手（GUI）へ時刻と進んだ vblank の数を届ける（docs/RENDER_CORE.md 1.2・2.1）
//   VRR（G-SYNC など）で動いている間: モニターはアプリが出したときにだけ描き換わるので、WaitForVBlank の拍は
//   表示のペースの時計にならない（出すのを待つ → vblank が来ない → 出さない、が回って 70fps 前後に落ちる）。
//   その間だけ、モニターのリフレッシュ（上限）の周期で自分で拍を刻む（時計だけ差し替える。拍を受ける側は同じ）。
//   VRR かどうかは vblank の間隔で測る（リフレッシュの整数倍からのずれの平均。VblankMeasure::VrrFit）。
//   自分で刻み始めると、こちらの Present が整数倍の間隔になって vblank も揃うので、測っても終わりは分からない。
//   HMD に合わせる（follow）: HMD で見ていて、モニターのリフレッシュより速い再生の間だけ、HMD の周期で自分で刻む（docs/RENDER_CORE.md 10.3）
//   VRR から戻すのは ウィンドウがモニター全体を覆うかが変わったとき（全画面の出入り）とモニターが変わったとき（戻して測り直す）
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
    // 今の拍が自分で刻む時計か（診断。CSV の vb_src・ログ）
    bool vrrClock() const { return vrrClock_.load(std::memory_order_acquire); }

    // ウィンドウがあるモニターのリフレッシュの周期（ns。follow の間も変わらない）。分からなければ 0
    double monitorPeriodNs() const { return double(monitorPs_.load(std::memory_order_acquire)) / 1000.0; }
    // この周期（ns）で自分で刻む。0 = やめてモニターの vblank に戻る（どのスレッドからでも）
    void follow(qint64 periodNs) { followNs_.store(periodNs, std::memory_order_release); }
    // follow の相手が 1 コマを描き終えた時刻。拍をここに少しずつ寄せる（次に描かれるまでの時間を全部、動画の処理に使える）
    void followMark(qint64 ns) { followMarkNs_.store(ns, std::memory_order_release); }

    // 拍の受け手（GUI スレッドから。receiver = nullptr で外す）。fn は receiver のスレッドで呼ばれる。
    //   postNs = この拍を受け手のスレッドへ送った時刻（診断: GUI スレッドに届くまでの遅れ。GuiActivity）
    using TickFn = std::function<void(qint64 vblankNs, int vblanks, qint64 postNs)>;
    void setTick(QObject* receiver, TickFn fn);

private:
    struct Loop;   // スレッドの状態と 1 回ぶんの手順（vblankclock.cpp）

    VblankClock() = default;
    ~VblankClock();
    void run();

    std::thread           thread_;
    std::atomic<bool>     running_{false};
    std::atomic<quintptr> hwnd_{0};
    std::atomic<qint64>   lastVblankNs_{0};
    std::atomic<qint64>   periodPs_{0};     // 周期（ピコ秒。atomic に double を置かないため）
    std::atomic<int>      samples_{0};      // 今の出力で測った vblank の数（少ないうちは使わない）
    std::atomic<bool>     vrrClock_{false}; // 自分で刻む時計を使っている（VRR の間と follow の間）
    std::atomic<qint64>   monitorPs_{0};    // モニターのリフレッシュの周期（ピコ秒）
    std::atomic<qint64>   followNs_{0}, followMarkNs_{0};
    std::mutex            tickMutex_;       // 拍の受け手（setTick）
    QObject*              tickReceiver_ = nullptr;
    TickFn                tickFn_;
    void postTick(qint64 vblankNs, int vblanks);
};

#endif // VBLANKCLOCK_H
