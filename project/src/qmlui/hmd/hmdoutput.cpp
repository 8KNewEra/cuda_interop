#include "src/qmlui/hmd/hmdoutput.h"
#include "src/qmlui/engine/videoengine.h"
#include "src/qmlui/present/d3d11framesync.h"
#include "src/qmlui/diag/gpumemlog.h"
#include "src/main/apicheck.h"
#include "src/qmlui/hmd/hmdcontrols.h"  // windows.h を読む。small などの名前がマクロになるので、engine のヘッダーより後に

#include <QDebug>
#include <cuda_d3d11_interop.h>
#include <algorithm>
#include <cmath>
#include <utility>

namespace {
constexpr float  kScreenMin = HmdPanel::kScreenMin, kScreenMax = HmdPanel::kScreenMax, kDistMin = HmdPanel::kDistMin, kDistMax = HmdPanel::kDistMax;
constexpr float  kDistStep = 0.5f;                            // 距離のボタン 1 回分（m）
constexpr double kSeekSeconds = 10.0;
constexpr qint64 kReportNs = 10'000'000'000;                  // ログに出す間隔

// 描画の GPU の時間（待たずに読む）
class GpuTimer
{
public:
    struct Marks { cudaEvent_t start = nullptr, begin = nullptr, end = nullptr; bool busy = false; };
    ~GpuTimer() { for (const Marks& m : ring_) for (cudaEvent_t e : { m.start, m.begin, m.end }) if (e) CUDA_OK(cudaEventDestroy(e)); }
    bool create()
    {
        for (Marks& m : ring_) for (cudaEvent_t* e : { &m.start, &m.begin, &m.end }) if (!CUDA_OK(cudaEventCreate(e))) return false;
        return true;
    }
    Marks* next() { return ring_[put_].busy ? nullptr : &ring_[put_]; }   // 前の計測がまだ終わっていなければ、このコマは測らない
    void   posted() { ring_[put_].busy = true; put_ = (put_ + 1) % kRing; }
    // 終わったもの 1 つ: waitMs = 動画のコマの書き込みを待った時間、drawMs = 描いた時間
    bool take(float& waitMs, float& drawMs)
    {
        Marks& m = ring_[take_];
        if (!m.busy || cudaEventQuery(m.end) != cudaSuccess) return false;
        const bool good = cudaEventElapsedTime(&waitMs, m.start, m.begin) == cudaSuccess && cudaEventElapsedTime(&drawMs, m.begin, m.end) == cudaSuccess;
        if (!good) { cudaGetLastError(); waitMs = drawMs = 0; }
        m.busy = false;
        take_ = (take_ + 1) % kRing;
        return true;
    }
private:
    static constexpr int kRing = 8;
    Marks ring_[kRing];
    int put_ = 0, take_ = 0;
};

// 10 秒ごとのまとめ
struct Stats
{
    int    frames = 0, late = 0, kept = 0, video = 0, timed = 0;
    float  wait = 0, waitMax = 0, draw = 0, drawMax = 0;
    double endMs = 0, endMax = 0;
    qint64 spanNs = 0;     // 続けて描いていた時間（fps の計算）
    void report() const
    {
        if (frames < 10) return;
        qInfo().noquote() << QString("[HMD] 平均 %1 fps、%2 コマ: 間に合わなかった %3、前の絵を出し直した %4、動画の新しいコマ %5。描画 GPU 平均 %6 / 最大 %7 ms、"
                                     "動画のコマの書き込み待ち 平均 %8 / 最大 %9 ms")
                                 .arg(spanNs > 0 ? frames * 1e9 / double(spanNs) : 0.0, 0, 'f', 0).arg(frames).arg(late).arg(kept).arg(video)
                                 .arg(timed ? draw / timed : 0.0f, 0, 'f', 2).arg(drawMax, 0, 'f', 2)
                                 .arg(timed ? wait / timed : 0.0f, 0, 'f', 2).arg(waitMax, 0, 'f', 2)
                          + QString("、ランタイムへ渡す CPU 平均 %1 / 最大 %2 ms").arg(endMs / frames, 0, 'f', 2).arg(endMax, 0, 'f', 2);
    }
};

// HMD の 1 コマの長さ。SteamVR の知らせる値は、コマを落とすと一瞬 2 倍（22 ms）になり、HMD を外すと 56 ms ほどになる。
//   20 ms（50 Hz）を超える値は使わず、新しい値は 1 秒ほど続いたときだけ替える（PICO Connect でリフレッシュを変えたとき）
struct SteadyPeriod
{
    qint64 ns = 0, next = 0;
    int    seen = 0;
    static bool same(qint64 a, qint64 b) { return std::llabs(a - b) * 50 < b; }
    qint64 add(qint64 v)
    {
        if (v <= 0 || v > 20'000'000) return ns;
        if (ns == 0) ns = v;
        if (same(v, ns)) { seen = 0; return ns; }
        if (seen > 0 && same(v, next)) ++seen;
        else { next = v; seen = 1; }
        if (seen >= 90) { ns = v; seen = 0; qInfo().noquote() << QString("[HMD] リフレッシュ: %1 Hz").arg(1e9 / double(ns), 0, 'f', 1); }
        return ns;
    }
};

// パネルに出す速さ。1 秒ごとに数える
struct Rate
{
    int    frames = 0, video = 0;
    qint64 spanNs = 0;
    bool   playing = true;     // 数えている間、ずっと再生していた
    void add(qint64 stepNs, bool fresh, const HmdPlayer& p, double hz, HmdPanel& panel)
    {
        ++frames;
        video += fresh;
        spanNs += stepNs;
        playing = playing && p.playing;
        if (spanNs < 1'000'000'000) return;
        const double hmd = frames * 1e9 / double(spanNs), shown = video * 1e9 / double(spanNs);
        // 早送りでは画面に合わせてコマを間引くので、1 倍のコマ数を下回ったら遅れとみなす
        const double want = std::min(p.fps * std::min(p.speed, 1.0), hz);
        panel.setRate(int(std::lround(hmd)), hmd < hz * 0.95, playing ? int(std::lround(shown)) : -1, shown < want * 0.93);
        *this = Rate();
    }
};

// 正面（center・yaw）から見た片目
HmdEye eyeFrom(const HmdSession::Eye& v, const XrVector3f& center, float yaw)
{
    const XrQuaternionf& q = v.pose.orientation;
    const float dx = v.pose.position.x - center.x, dz = center.z - v.pose.position.z, c = std::cos(yaw), s = std::sin(yaw);
    HmdEye e;
    e.axes  = vrPoseAxes(q.x, q.y, q.z, q.w, yaw);
    e.x     = c * dx - s * dz;
    e.y     = v.pose.position.y - center.y;
    e.z     = s * dx + c * dz;
    e.left  = std::tan(v.fov.angleLeft);
    e.right = std::tan(v.fov.angleRight);
    e.up    = std::tan(v.fov.angleUp);
    e.down  = std::tan(v.fov.angleDown);
    return e;
}
} // namespace

HmdOutput::HmdOutput(VideoEngine* engine, QObject* parent) : QObject(parent), engine_(engine), rayDown_(g_AppSettings.hmd_ray_down),
      screenW_(std::clamp(g_AppSettings.hmd_screen_w10 / 10.0f, kScreenMin, kScreenMax)), screenDist_(std::clamp(g_AppSettings.hmd_screen_d10 / 10.0f, kDistMin, kDistMax))
{
    lookPool_.setMaxThreadCount(1);
    connect(&waitTimer_, &QTimer::timeout, this, &HmdOutput::look);
}

void HmdOutput::setRayDown(int degrees)
{
    degrees = std::clamp(degrees, 0, 60);
    if (degrees == rayDown_) return;
    g_AppSettings.hmd_ray_down = degrees;
    rayDown_ = degrees;
    emit rayDownChanged();
}

HmdOutput::~HmdOutput()
{
    waitTimer_.stop();
    lookPool_.waitForDone();
    stop_ = true;
    if (thread_.joinable()) thread_.join();
    engine_->setHmdOn(false);
}

void HmdOutput::setOn(bool on)
{
    if (on == on_ || (on && busy())) return;
    g_AppSettings.hmd_on = on;
    if (on) { start(false); return; }
    const bool waiting = waitTimer_.isActive();
    waitTimer_.stop();
    on_ = showing_ = false;
    stop_ = true;             // スレッドが終わると finished が来る
    status_ = waiting ? QString() : tr("終了しています…");
    emit changed();
}

void HmdOutput::show()
{
    if (busy()) again_ = true;
    else start(false);
}

void HmdOutput::restore() { if (g_AppSettings.hmd_on) start(true); }

// SteamVR が動いていなければ、動き出すまで待つ。待っている間はスレッドも engine の準備も始めない
//   （hmdOn_ の間は、画面の速さ優先の処理（一部だけ作る・速いフィルタ）が使えなくなるため）
void HmdOutput::start(bool quiet)
{
    if (on_ || busy()) return;
    on_ = true;
    quiet_ = quiet;
    const SteamVr s = SteamVr::find();
    if (!SteamVr::isRuntime() || (s.server && s.compositor)) { begin(); return; }
    watch_ = std::make_unique<SteamVrWatch>();
    status_ = tr("SteamVR を待っています…");
    waitTimer_.start(2000);
    emit changed();
}

void HmdOutput::look()
{
    if (looking_) return;
    looking_ = true;
    lookPool_.start([this] {
        const SteamVr s = SteamVr::find();
        QMetaObject::invokeMethod(this, [this, s] {
            looking_ = false;
            if (!waitTimer_.isActive()) return;   // その間にオフにした
            const ULONGLONG now = GetTickCount64();
            watch_->update(s, now);
            if (!watch_->ready(now)) return;
            waitTimer_.stop();
            begin();
        }, Qt::QueuedConnection);
    });
}

void HmdOutput::begin()
{
    if (!engine_->setHmdOn(true)) {
        on_ = false;
        status_.clear();
        emit changed();
        emit failed(tr("CUDA の準備に失敗しました。"));
        return;
    }
    qInfo().noquote() << "[mem] HMD を始める:" << gpuMemoryText();
    stop_ = leaving_ = false;
    status_ = tr("HMD を待っています…");
    thread_ = std::thread([this] { run(); });
    emit changed();
}

void HmdOutput::postShowing()
{
    QMetaObject::invokeMethod(this, [this] {
        if (!on_ || showing_) return;
        showing_ = true;
        quiet_ = false;
        status_ = tr("表示中");
        emit changed();
    }, Qt::QueuedConnection);
}

void HmdOutput::setPlayer(const HmdPlayer& p)
{
    std::lock_guard<std::mutex> lock(playerMutex_);
    player_ = p;
}

void HmdOutput::setFiles(const HmdFiles& f)
{
    std::lock_guard<std::mutex> lock(playerMutex_);
    files_ = f;
    ++filesRev_;
}

void HmdOutput::setAlert(bool error, const QString& title, const QString& text)
{
    std::lock_guard<std::mutex> lock(playerMutex_);
    alert_ = { error, title, text };
    ++alertRev_;
}

void HmdOutput::act(const HmdPanel::Action& a, quint64 listSerial)
{
    if (a.item >= HmdPanel::Vr0 && a.item <= HmdPanel::VrLast) { emit setVrProj(a.item - HmdPanel::Vr0); return; }
    switch (a.item) {
    case HmdPanel::Play:    emit playPause(); break;
    case HmdPanel::Back:    emit seek(-kSeekSeconds); break;
    case HmdPanel::Forward: emit seek(kSeekSeconds); break;
    case HmdPanel::Prev:    emit openNeighbor(-1); break;
    case HmdPanel::Next:    emit openNeighbor(1); break;
    case HmdPanel::Audio:   emit nextAudio(); break;
    case HmdPanel::Seek:    emit seekTo(a.value); break;
    case HmdPanel::Volume:  emit setVolume(a.value); break;
    case HmdPanel::Slower: case HmdPanel::Normal: case HmdPanel::Faster: emit setSpeed(a.speed); break;
    case HmdPanel::Stereo0: case HmdPanel::Stereo1: case HmdPanel::Stereo2: case HmdPanel::Stereo3: emit setVrStereo(a.item - HmdPanel::Stereo0); break;
    case HmdPanel::Smaller: screenW_ = std::max(screenW_ / 1.1f, kScreenMin); break;
    case HmdPanel::Larger:  screenW_ = std::min(screenW_ * 1.1f, kScreenMax); break;
    case HmdPanel::Nearer:  screenDist_ = std::max(screenDist_ - kDistStep, kDistMin); break;
    case HmdPanel::Farther: screenDist_ = std::min(screenDist_ + kDistStep, kDistMax); break;
    case HmdPanel::Quit:    QMetaObject::invokeMethod(this, [this] { leaving_ = true; setOn(false); }, Qt::QueuedConnection); break;
    case HmdPanel::Files:   emit openFiles(); break;
    case HmdPanel::Tab0: case HmdPanel::Tab1: case HmdPanel::Tab2: emit setFileTab(a.item - HmdPanel::Tab0); break;
    case HmdPanel::PageBack: emit turnFilePage(-1); break;
    case HmdPanel::PageNext: emit turnFilePage(1); break;
    case HmdPanel::File0:    emit pickFile(listSerial, a.value); break;
    default:                break;
    }
}

void HmdOutput::saveScreen()
{
    const int w = int(std::lround(screenW_ * 10)), d = int(std::lround(screenDist_ * 10));
    QMetaObject::invokeMethod(this, [w, d] { g_AppSettings.hmd_screen_w10 = w; g_AppSettings.hmd_screen_d10 = d; }, Qt::QueuedConnection);
}

void HmdOutput::finished(const QString& error, bool left)
{
    if (thread_.joinable()) thread_.join();
    engine_->setHmdOn(false);
    qInfo().noquote() << "[mem] HMD を終えた:" << gpuMemoryText();
    on_ = showing_ = false;
    const bool tell = !quiet_;
    quiet_ = false;
    status_.clear();
    emit changed();
    if (!error.isEmpty()) {
        qWarning().noquote() << "[HMD]" << error;
        if (tell) emit failed(error);
    }
    if (std::exchange(again_, false)) start(false);
    else if (leaving_ || left) emit ended();
}

void HmdOutput::run()
{
    QString error;
    {
        HmdSession session;
        std::string why;
        int device = -1;
        try {
            if (!CUDA_OK(cudaSetDevice(engine_->hmdDevice()))) error = tr("CUDA の準備に失敗しました。");
            else if (!session.open(stop_, why)) error = QString::fromStdString(why);
            else if (!CUDA_OK(cudaD3D11GetDevice(&device, session.adapter())) || device != engine_->hmdDevice())
                error = tr("HMD と画面の GPU が違うため表示できません。");   // 全解像度の画像は画面の GPU にある
            else loop(session);
        }
        catch (const QString& e)        { error = e; }
        catch (const std::exception& e) { error = QString::fromLocal8Bit(e.what()); }   // メモリ不足など。スレッドの外へは出さない
        if (session.lost()) {
            if (!error.isEmpty()) qWarning().noquote() << "[HMD]" << error;
            error = tr("HMD との接続が切れました。");
        }
    }
    const bool left = !stop_ && error.isEmpty();   // SteamVR のメニューから終えた。静かにオフにする
    if (stop_) error.clear();   // 自分で止めた
    QMetaObject::invokeMethod(this, [this, error, left] { finished(error, left); }, Qt::QueuedConnection);
}

void HmdOutput::loop(HmdSession& session)
{
    // 描く先（画面の組と同じ種類のテクスチャ）と、D3D11 との順番のフェンス
    struct Work
    {
        cudaStream_t stream = nullptr;
        DisplayTexture tex;
        D3D11FrameSync sync;
        GpuTimer timer;
        ~Work()
        {
            if (stream) { CUDA_OK(cudaStreamSynchronize(stream)); CUDA_OK(cudaStreamDestroy(stream)); }
            tex.release();
            sync.destroy();
        }
    } w;
    QString why;
    int least = 0, greatest = 0;
    CUDA_OK(cudaDeviceGetStreamPriorityRange(&least, &greatest));
    if (!CUDA_OK(cudaStreamCreateWithPriority(&w.stream, cudaStreamNonBlocking, greatest)) || !w.timer.create()) throw tr("CUDA の準備に失敗しました。");
    if (!w.sync.create(session.device(), session.context(), &why) || !w.tex.create(session.device(), QSize(session.eyeW() * 2, session.eyeH()), &why)) throw why;

    std::string err;
    Stats st;
    quint64 copied = 0, lastSerial = 0;
    XrTime  lastTime = 0;
    qint64  reportAt = mono_now_ns() + kReportNs, exitBy = 0;
    float   yaw = 0;
    XrVector3f center{};
    bool centered = false, stickUsed = false, shown = false, worn = false;
    bool greeted = false;               // かぶったときの用を済ませた
    bool black = false;                 // 今渡してあるのは真っ黒の絵
    int errors = 0;
    HmdControls controls;
    HmdPlayer player;
    int filesRev = 0, alertRev = 0;
    Rate rate;
    SteadyPeriod steady;
    HmdTick tick;
    double drawMs = 0;                  // 両目の描画の GPU の時間（平均）
    qint64 allFrames = 0, allLate = 0, allFresh = 0;

    while (session.poll()) {
        const qint64 now = mono_now_ns();
        if (stop_ && !exitBy) { session.requestExit(); exitBy = now + 2'000'000'000; }
        if (exitBy && now > exitBy) break;   // ランタイムが返事をしない
        if (!session.running()) { Sleep(10); lastTime = 0; tick.reset(); continue; }

        HmdSession::Frame f;
        if (!session.beginFrame(f, err)) throw QString::fromStdString(err);
        f.period = steady.add(f.period);
        const qint64 tickNs = tick.add(f.time, f.period, mono_now_ns());
        if (!session.visible()) centered = greeted = false;   // かぶり直したら、正面を合わせ直す
        if (std::exchange(worn, session.visible()) && !worn)
            QMetaObject::invokeMethod(this, [] { qInfo().noquote() << "[mem] HMD を外した:" << gpuMemoryText(); }, Qt::QueuedConnection);
        if (f.draw && (session.spaceMoved(f.time) || controls.follow(f, now))) centered = false;
        const bool recenter = f.draw && session.visible() && (!centered || session.recenterPressed());
        if (recenter) {
            const XrQuaternionf& q = f.eye[0].pose.orientation;
            const VrAxes a = vrPoseAxes(q.x, q.y, q.z, q.w, 0);
            yaw = std::atan2(a.fx, a.fz);
            center = f.head();
            centered = true;
        }
        {
            std::lock_guard<std::mutex> lock(playerMutex_);
            player = player_;
            if (filesRev != filesRev_) { filesRev = filesRev_; controls.panel.setFiles(files_); }
            if (alertRev != alertRev_) { alertRev = alertRev_; controls.panel.setAlert(alert_); }
        }
        controls.panel.setPlayer(player);
        controls.rayDown = rayDown_;
        controls.panel.setScreen(screenW_, screenDist_);
        const HmdPanel::Action pushed = controls.update(session, f, recenter, now);
        if (pushed.item == HmdPanel::Recenter) centered = false;   // 次のコマで合わせる
        else if (pushed.item == HmdPanel::AlertOk)   // その間に PC で閉じて次の知らせに替わっていたら、次のは閉じない
            QMetaObject::invokeMethod(this, [this, alertRev] { if (alertRev == alertRev_) emit alertClosed(); }, Qt::QueuedConnection);
        else act(pushed, controls.panel.list().serial);
        if (!greeted && f.draw && session.visible()) {
            greeted = true;
            if (!controls.panel.hasVideo()) act(controls.openFiles(f, now), 0);   // 動画を開いていない: 真っ暗なので、ファイル一覧を出す
        }
        if (session.playPressed()) emit playPause();
        const float sx = session.stickX(), sy = session.stickY();
        if (!stickUsed && std::fabs(sx) > 0.7f) {
            stickUsed = true;
            if (controls.panel.files()) {   // 一覧ではページを送る
                act(controls.panel.turnPage(sx > 0 ? 1 : -1), 0);
                controls.keep(now);
            } else emit seek(sx > 0 ? kSeekSeconds : -kSeekSeconds);
        }
        else if (std::fabs(sx) < 0.4f) stickUsed = false;
        if (std::fabs(sy) > 0.5f && std::fabs(sy) > std::fabs(sx)) screenW_ = std::clamp(screenW_ * (1.0f + sy * 0.012f), kScreenMin, kScreenMax);

        HmdDrawn drawn = HmdDrawn::Keep;
        bool fresh = false;   // 動画の新しいコマを描いた
        if (f.draw) {
            HmdDraw d;
            d.stream = w.stream;
            d.out = w.tex.surf;
            d.eyeW = session.eyeW();
            d.eyeH = session.eyeH();
            d.screenDist = screenDist_;
            d.screenW = screenW_;
            d.periodNs = f.period;
            d.tickNs = tickNs;
            d.drawNs = qint64(drawMs * 1e6);
            d.frames = allFrames;
            d.late = allLate;
            d.fresh = allFresh;
            for (int i = 0; i < 2; ++i) d.eye[i] = eyeFrom(f.eye[i], center, yaw);
            GpuTimer::Marks* m = w.timer.next();
            quint64 serial = lastSerial;
            const bool free = w.sync.cudaWaitDrawn(copied, w.stream);   // 前の絵の写しが終わってから上書きする
            if (m && !CUDA_OK(cudaEventRecord(m->start, w.stream))) m = nullptr;
            if (m) d.begin = m->begin;
            if (free) drawn = engine_->drawHmd(d, serial);
            if (drawn == HmdDrawn::Drawn) {
                if (m && CUDA_OK(cudaEventRecord(m->end, w.stream))) w.timer.posted();
                const quint64 wrote = w.sync.cudaSignalWrote(w.stream);
                if (!wrote) CUDA_OK(cudaStreamSynchronize(w.stream));
                w.sync.d3dWaitWrote(wrote);
                if (session.submit(f, w.tex.tex, err)) errors = 0;
                else if (++errors >= 10) throw QString::fromStdString(err);
                black = false;
                copied = w.sync.endDraw();
                if (serial != lastSerial) { lastSerial = serial; ++st.video; fresh = true; }
            } else if (!black && (drawn == HmdDrawn::None || !session.hasPicture())) {   // 映すコマが無い（ファイルを閉じた・替えている）
                black = session.submitBlack(f, err);
                if (!black && ++errors >= 10) throw QString::fromStdString(err);
            }
        } else if (!session.hasPicture()) black = session.submitBlack(f, err);   // まだかぶっていない。外している間は、最後の絵を渡し続ける（endFrame）
        if (black && f.draw) session.movePicture(f);
        const qint64 t0 = mono_now_ns();
        if (session.endFrame(f, black || drawn != HmdDrawn::None, controls.overlay(), err)) { if (!f.draw) errors = 0; }
        else if (++errors >= 10) throw QString::fromStdString(err);

        // 計測
        for (float a, b; w.timer.take(a, b); ) {
            st.wait += a; st.waitMax = std::max(st.waitMax, a);
            st.draw += b; st.drawMax = std::max(st.drawMax, b);
            ++st.timed;
            drawMs = drawMs > 0 ? drawMs + (b - drawMs) * 0.03 : b;
        }
        if (f.draw && f.period > 0) {
            const double endMs = (mono_now_ns() - t0) / 1e6;
            st.endMs += endMs;
            st.endMax = std::max(st.endMax, endMs);
            if (lastTime) { st.spanNs += f.time - lastTime; rate.add(f.time - lastTime, fresh, player, 1e9 / double(f.period), controls.panel); }
            const int late = lastTime ? std::max(0, int(std::lround(double(f.time - lastTime) / double(f.period))) - 1) : 0;
            st.late += late;
            allLate += late;
            ++allFrames;
            allFresh += fresh;
            lastTime = f.time;
            ++st.frames;
            if (drawn == HmdDrawn::Keep) ++st.kept;
            if (!shown) { shown = true; postShowing(); }
        } else lastTime = 0;
        if (!controls.paint(session, now, err) && ++errors >= 10) throw QString::fromStdString(err);
        if (now > reportAt) {
            st.report();
            st = Stats();
            saveScreen();
            reportAt = now + kReportNs;
        }
    }
    st.report();
    saveScreen();
}
