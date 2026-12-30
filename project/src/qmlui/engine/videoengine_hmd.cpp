// ==============================================================
// VideoEngine の HMD への受け渡し（約束は hmdfeed.h。docs/RENDER_CORE.md 10）
//   drawHmd だけが HMD のスレッド。ほかは GUI スレッド
// ==============================================================
#include "src/qmlui/present/vblankclock.h"
#include "src/qmlui/engine/videoengine.h"
#include "src/main/apicheck.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <utility>
#include <QDebug>

bool HmdSmall::create(int width, int height)
{
    release();
    const cudaChannelFormatDesc fmt = cudaCreateChannelDesc(16, 16, 16, 16, cudaChannelFormatKindFloat);
    cudaResourceDesc rd = {};
    rd.resType = cudaResourceTypeArray;
    cudaTextureDesc td = {};
    td.addressMode[0] = td.addressMode[1] = cudaAddressModeClamp;
    td.filterMode = cudaFilterModeLinear;
    td.readMode   = cudaReadModeElementType;
    if (!CUDA_OK(cudaMallocArray(&array, &fmt, size_t(width), size_t(height), cudaArraySurfaceLoadStore))) { array = nullptr; return false; }
    rd.res.array.array = array;
    if (!CUDA_OK(cudaCreateSurfaceObject(&surf, &rd)))                { surf = 0; release(); return false; }
    if (!CUDA_OK(cudaCreateTextureObject(&tex, &rd, &td, nullptr)))   { tex = 0;  release(); return false; }
    if (!CUDA_OK(cudaEventCreateWithFlags(&wrote, cudaEventDisableTiming))) { wrote = nullptr; release(); return false; }
    if (!CUDA_OK(cudaEventCreateWithFlags(&read, cudaEventDisableTiming)))  { read = nullptr;  release(); return false; }
    if (!CUDA_OK(cudaMalloc(&peaks, 2 * sizeof(float))))                    { peaks = nullptr; release(); return false; }
    w = width;
    h = height;
    return true;
}

void HmdSmall::release()
{
    if (tex)   CUDA_OK(cudaDestroyTextureObject(tex));
    if (surf)  CUDA_OK(cudaDestroySurfaceObject(surf));
    if (array) CUDA_OK(cudaFreeArray(array));
    if (peaks) CUDA_OK(cudaFree(peaks));
    for (cudaEvent_t e : { wrote, read }) if (e) CUDA_OK(cudaEventDestroy(e));
    *this = HmdSmall{};
}

bool HmdFeed::createEvents()
{
    for (cudaEvent_t* e : { &wrote, &read })
        if (!CUDA_OK(cudaEventCreateWithFlags(e, cudaEventDisableTiming))) { *e = nullptr; destroyEvents(); return false; }
    return true;
}

void HmdFeed::destroyEvents()
{
    for (cudaEvent_t* e : { &wrote, &read }) if (*e) { CUDA_OK(cudaEventDestroy(*e)); *e = nullptr; }
}

void HmdFeed::dropSmalls()
{
    newest = -1;
    smallFresh = false;
    for (auto& set : pool) for (HmdSmall& s : set) s.valid = false;
}

void HmdFeed::forget()
{
    valid = false;
    gone = true;
    dropSmalls();
    smallFailed = copyFailed = false;
    floorK = 1;
}

// HMD の 1 画素が、元の画像の何画素を覆うか（見えている所の、いちばん細かい所）。映像が見えていなければ 0
static float finestStep(const VrArgs& a, int w, int h)
{
    float least = 0.0f;
    constexpr int n = 12;
    for (int j = 0; j <= n; ++j)
        for (int i = 0; i <= n; ++i) {
            const float x = 0.5f + float(w - 2) * float(i) / n, y = 0.5f + float(h - 2) * float(j) / n;
            float u, v, ur, vr, ud, vd;
            if (!vrUnproject(a, x, y, u, v) || !vrUnproject(a, x + 1, y, ur, vr) || !vrUnproject(a, x, y + 1, ud, vd)) continue;
            auto step = [&](float d) { d = std::fabs(d); return a.wrap && d > a.ew * 0.5f ? a.ew - d : d; };
            const float s = std::min(std::max(step(ur - u), std::fabs(vr - v)), std::max(step(ud - u), std::fabs(vd - v)));
            if (least == 0.0f || s < least) least = s;
        }
    return least;
}

bool VideoEngine::setHmdOn(bool on)
{
    if (on == hmdOn_ || !initialize_completed_flag) return on == hmdOn_;
    if (!on) {
        const auto hold = hmdHold();
        hmdOn_ = false;
        chooseHmdClock(0);   // モニターの拍に戻す
        hmd_.forget();
        hmd_.readUsed = false;
        hmd_.destroyEvents();
        // HMD のスレッドはもう終わっている。画面の表示が読み終えてから放す
        CUDA_OK(cudaStreamSynchronize(interop_stream));
        for (auto& set : hmd_.pool) for (HmdSmall& sm : set) sm.release();
        return true;
    }
    if (!CUDA_OK(cudaGetDevice(&hmd_.device)) || !hmd_.createEvents()) return false;
    hmd_.wantK = 1;
    hmd_.drawnNs = hmd_.drawNs = hmd_.periodNs = hmd_.frames = hmd_.late = hmd_.fresh = 0;
    hmdOn_ = true;
    if (!frame_valid_) return true;
    if (!inValid_ || viewFiltered_) sourceDirty_ = true;   // 処理後の一部しか無いことがあるコマは、変換からやり直す（止まっていても次の rerender で）
    else hmdRefresh();
    return true;
}

bool VideoEngine::hmdWatching() const
{
    return hmdOn_ && mono_now_ns() - hmd_.drawnNs.load() < 500000000;
}

// いつもはモニターの vblank ごとに 1 コマを作る。モニターより速い再生では、HMD に出る新しいコマもそこで頭打ちになるので、
//   HMD の描画と一緒に収まる間だけ、HMD の拍で作る（決め方は HmdPace。RENDER_CORE.md 10.3）
void VideoEngine::chooseHmdClock(double fps)
{
    const bool watching = hmdWatching();
    g_hmd_paced.store(watching, std::memory_order_release);   // vsync オフでも、見ている間は表示のペースを使う（display_paced）
    VblankClock& clock = VblankClock::instance();
    HmdPace::In in;
    in.nowNs = mono_now_ns();
    in.fps = fps;
    in.workNs = gpuWorkMedianMs() * 1e6;
    in.drawNs = double(hmd_.drawNs.load());
    in.hmdNs = watching ? double(hmd_.periodNs.load()) : 0;
    in.monitorNs = clock.monitorPeriodNs();
    in.frames = hmd_.frames;
    in.late = hmd_.late;
    in.fresh = hmd_.fresh;
    const bool before = hmdPace_.on(), on = hmdPace_.decide(in);
    if (on == before) return;
    qInfo().noquote() << QString("[HMD] コマを作る拍: %1（%2。再生 %3 コマ/秒、仕事 %4 ＋ HMD の描画 %5 ms、HMD の 1 周期 %6 ms、モニター %7 ms）")
                             .arg(on ? "HMD" : "モニター", hmdPace_.why()).arg(fps, 0, 'f', 1).arg(in.workNs / 1e6, 0, 'f', 2).arg(in.drawNs / 1e6, 0, 'f', 2)
                             .arg(in.hmdNs / 1e6, 0, 'f', 2).arg(in.monitorNs / 1e6, 0, 'f', 2);
    clock.follow(on ? qint64(in.hmdNs) : 0);
}

void VideoEngine::hmdBeginWrite()
{
    if (!hmdOn_ || hmdWrite_.owns_lock()) return;
    hmdWrite_ = std::unique_lock<std::timed_mutex>(hmd_.lock);
    hmd_.valid = hmd_.smallFresh = false;
    if (hmd_.readUsed && !CUDA_OK(cudaStreamWaitEvent(interop_stream, hmd_.read, 0))) CUDA_OK(cudaEventSynchronize(hmd_.read));
}

std::unique_lock<std::timed_mutex> VideoEngine::hmdHold()
{
    return hmdWrite_.owns_lock() ? std::unique_lock<std::timed_mutex>() : std::unique_lock<std::timed_mutex>(hmd_.lock);
}

void VideoEngine::hmdPublish()
{
    if (!hmdOn_ || !frames_.valid()) return;
    HmdFrame f;
    viewSource(f.view);
    f.view.hdrPeaks = scenePeaks();
    f.vr = vr_;
    const QSize img = displaySizeFor(turn_), disp = displaySize();
    f.imgW = float(img.width());
    f.imgH = float(img.height());
    f.dispW = float(disp.width());
    f.dispH = float(disp.height());
    f.rgba16 = rgba16_;
    f.hdr = hdr_;
    f.serial = hmd_.frame.serial + 1;
    f.dueNs = std::exchange(hmd_.nextDueNs, 0);
    hmd_.frame = f;
    hmdShrink();
    if (!CUDA_OK(cudaEventRecord(hmd_.wrote, interop_stream))) return;   // 書き終わりが分からないコマは見せない
    hmd_.valid = true;
    hmd_.gone = false;
    hmdEndWrite();
}

// 縮めた画像 1 組分のメモリがあるか。Windows では足りなくても確保でき、PC のメモリに追い出されてとても遅くなるので、先に見る
static bool roomForSmalls(int w, int h)
{
    size_t left = 0, total = 0;
    if (!CUDA_OK(cudaMemGetInfo(&left, &total))) return true;
    return left > size_t(w) * h * 8 * HmdFeed::kSmalls + total / 20;
}

// 縮めた画像を作る（kSmalls 枚を順に）。HMD が欲しい縮め方で割り切れない画像なら、割り切れる所まで
void VideoEngine::hmdShrink()
{
    hmd_.smallFresh = false;
    int k = hmd_.smallFailed ? 1 : hmd_.wantK.load();
    if (k > 1) k = std::max(k, hmd_.floorK);
    while (k > 1 && (width_ % (2 * k) || height_ % (2 * k))) k /= 2;
    // 縮めない: 時刻で選べるように写しを持つ。大きすぎる画像（8K×8K など）と、読むたびに補正する画像（engine のメモリも読む）は全解像度から
    const bool copy = k <= 1 && hmd_.wantK.load() <= 1 && hmdWatching() && !hmd_.copyFailed && !hmd_.frame.view.gradeOn && qint64(width_) * height_ <= 40'000'000;
    if (copy) k = 1;
    else if (k <= 1 || k < hmd_.floorK) { hmd_.dropSmalls(); return; }
    HmdSmall* const set = hmd_.pool[k == 2 ? 0 : k == 4 ? 1 : 2];
    if (hmd_.small != set) { hmd_.dropSmalls(); hmd_.small = set; }
    const int next = (hmd_.newest + 1) % HmdFeed::kSmalls, w = width_ / k, h = height_ / k;
    HmdSmall& s = set[next];
    s.valid = false;
    if (s.w != w || s.h != h) {
        CUDA_OK(cudaStreamSynchronize(interop_stream));   // 前の中身を読み書きしている仕事を終えてから作り直す
        if (s.readUsed) CUDA_OK(cudaEventSynchronize(s.read));
        s.release();
        if ((next == 0 && !roomForSmalls(w, h)) || !s.create(w, h)) {
            hmd_.dropSmalls();
            for (int i = 0; i < HmdFeed::kSmalls; ++i) {
                if (set[i].readUsed) CUDA_OK(cudaEventSynchronize(set[i].read));
                set[i].release();
            }
            if (copy) {
                hmd_.copyFailed = true;
                qInfo().noquote() << "[HMD] GPU のメモリが足りないので、写しを使わない: 全解像度から描く（出すコマを時刻で選べない）";
                return;
            }
            const bool half = k == 2 && width_ % 8 == 0 && height_ % 8 == 0;
            qInfo().noquote() << QString("[HMD] GPU のメモリが足りないので、縮めた画像（1/%1）を使わない: %2から描く").arg(k).arg(half ? "1/4 " : "全解像度");
            if (half) { hmd_.floorK = 4; hmdShrink(); }
            else hmd_.smallFailed = true;
            return;
        }
        if (next == 0) qInfo().noquote() << QString("[HMD] 縮めた画像から描く: 1/%1（%2×%3）").arg(k).arg(w).arg(h);
    }
    // 前に HMD が読んだのは 1 コマ以上前なので、ふつうは待たない
    if (s.readUsed && !CUDA_OK(cudaStreamWaitEvent(interop_stream, s.read, 0))) CUDA_OK(cudaEventSynchronize(s.read));
    // 場面の明るさは次のコマで書き換わるので、このコマの分を写しておく
    if (hmd_.frame.view.hdrPeaks && !CUDA_OK(cudaMemcpyAsync(s.peaks, hmd_.frame.view.hdrPeaks, 2 * sizeof(float), cudaMemcpyDeviceToDevice, interop_stream))) { hmd_.dropSmalls(); return; }
    if (!CUDA_ImageProcess::hmd_shrink(hmd_.frame.view.procLinear, s.surf, w, h, k, hdr_, interop_stream)
        || !CUDA_OK(cudaEventRecord(s.wrote, interop_stream))) { hmd_.dropSmalls(); return; }
    s.k = k;
    s.frame = hmd_.frame;
    if (s.frame.view.hdrPeaks) s.frame.view.hdrPeaks = s.peaks;
    s.valid = true;
    hmd_.smallFresh = k > 1;
    hmd_.newest = next;
}

void VideoEngine::hmdRefresh()
{
    if (!hmdOn_ || !frame_valid_) return;
    const auto hold = hmdHold();
    if (sourceDirty_) hmd_.valid = false;   // この後、変換からやり直す
    else hmdPublish();
}

void VideoEngine::hmdDrop()
{
    hmdPace_.forget();   // 次の動画では、拍を決め直す
    if (!hmdOn_) return;
    const auto hold = hmdHold();
    hmd_.forget();
    if (hmd_.readUsed) CUDA_OK(cudaEventSynchronize(hmd_.read));
}

HmdDrawn VideoEngine::drawHmd(const HmdDraw& d, quint64& serial)
{
    // engine が書き換えを積んでいる間は少しだけ待つ。間に合わなければ前の絵を出し直す
    std::unique_lock<std::timed_mutex> hold(hmd_.lock, std::chrono::milliseconds(3));
    if (!hold.owns_lock()) return HmdDrawn::Keep;
    if (hmd_.gone) return HmdDrawn::None;
    if (!hmd_.valid) return HmdDrawn::Keep;

    dispgpu::ViewArgs eye[2];
    auto place = [&](const HmdFrame& f, const HmdSmall* from) {   // from: 縮めた画像から描く
        const int k = from ? from->k : 1;
        const float imgW = f.imgW / float(k), imgH = f.imgH / float(k);
        for (int i = 0; i < 2; ++i) {
            const HmdEye& e = d.eye[i];
            dispgpu::ViewArgs& a = eye[i];
            a = f.view;
            VrSource s = f.vr;
            s.eye = i;
            if (s.sphere()) a.vr = vrArgs(s, imgW, imgH, f.dispW, f.dispH);
            else {
                // 16:9 の枠に収まる大きさにする
                const float aspect = f.dispW / f.dispH;
                const float w = std::min(d.screenW, d.screenW * 9.0f / 16.0f * aspect);
                a.vr = vrScreen(s, imgW, imgH, e.x, e.y, e.z, d.screenDist, 0.5f * w, 0.5f * w / aspect);
            }
            vrAimFov(a.vr, e.axes, e.left, e.right, e.up, e.down, float(d.eyeW), float(d.eyeH));
            a.out = d.out;
            a.outX = i * d.eyeW;
            a.outW = d.eyeW;
            a.outH = d.eyeH;
            a.maxTaps = 6;    // 縮めた画像を使えないとき、16K を正面のスクリーンに映すと、1 画素が 10 画素ほどを覆う
            if (!from) continue;
            a.srcW /= k;
            a.srcH /= k;
            a.procLinear = SplitTex(from->tex);
            a.procIsLinear = 1;
        }
    };
    place(hmd_.frame, nullptr);

    // 欲しい縮め方を決める。面の余白を画素数で持つ形式（キューブなど）は使わない
    const int proj = eye[0].vr.proj, before = hmd_.wantK.load();
    int want = 1;
    float step = 0.0f;
    if (proj == VR_SCREEN || proj == VR_EQUIRECT) {
        const float a = finestStep(eye[0].vr, d.eyeW, d.eyeH), b = finestStep(eye[1].vr, d.eyeW, d.eyeH);
        step = a > 0.0f && b > 0.0f ? std::min(a, b) : std::max(a, b);
        if (step == 0.0f) want = before;   // 映像が見えていない
        else for (int t : { 2, 4 }) if (step >= float(t) * (before == t ? 0.85f : 1.0f)) want = t;   // 今の縮め方は少し足りなくても続ける
    }
    if (want != before) {
        hmd_.wantK = want;
        QMetaObject::invokeMethod(this, [this] { hmdRefresh(); }, Qt::QueuedConnection);   // 止まっていても作り直す
    }

    const int most = want > 1 ? std::max(want, hmd_.floorK) : 1;   // これより縮めたものは使わない（粗く見える）
    HmdSmall* small = hmd_.newest >= 0 && hmd_.small[hmd_.newest].k <= most ? &hmd_.small[hmd_.newest] : nullptr;
    const bool engineMem = hmd_.frame.view.gradeOn;   // 補正の表（engine のメモリ）も読む描画。書き換えと重ならないように、一番新しいコマから描く
    if (small && !engineMem) {
        const auto slot = [&](int i) -> HmdSmall& { return hmd_.small[(hmd_.newest - i + HmdFeed::kSmalls) % HmdFeed::kSmalls]; };
        int n = 1;
        while (n < HmdFeed::kSmalls && slot(n).valid && slot(n).k <= most && slot(n).frame.serial < slot(n - 1).frame.serial) ++n;
        struct Due { quint64 serial; qint64 due; };
        small = &slot(hmd_.cadence.choose(d.tickNs, serial, n, [&](int i) { return Due{ slot(i).frame.serial, slot(i).frame.dueNs }; },
                                          [&](int i) { return cudaEventQuery(slot(i).wrote) != cudaErrorNotReady; }));
    }
    if (!CUDA_OK(cudaStreamWaitEvent(d.stream, small ? small->wrote : hmd_.wrote, 0))) return HmdDrawn::Keep;
    if (d.begin) CUDA_OK(cudaEventRecord(d.begin, d.stream));
    const HmdFrame& f = small ? small->frame : hmd_.frame;
    if (small) place(f, small);

    bool ok = true;
    for (const dispgpu::ViewArgs& a : eye) ok = CUDA_ImageProcess::display_view_hmd(a, f.rgba16, f.hdr, d.stream) && ok;
    // 読み終えた印（描けなくても、積んだ分は読む）。付けられなければ、読み終えるまで待つ
    auto mark = [&](cudaEvent_t e, bool& used) {
        if (CUDA_OK(cudaEventRecord(e, d.stream))) used = true;
        else CUDA_OK(cudaStreamSynchronize(d.stream));
    };
    if (small) mark(small->read, small->readUsed);
    if (!small || engineMem) mark(hmd_.read, hmd_.readUsed);
    serial = f.serial;
    hmd_.periodNs = d.periodNs;
    hmd_.drawNs = d.drawNs;
    hmd_.frames = d.frames;
    hmd_.late = d.late;
    hmd_.fresh = d.fresh;
    hmd_.drawnNs = mono_now_ns();
    VblankClock::instance().followMark(hmd_.drawnNs);
    return ok ? HmdDrawn::Drawn : HmdDrawn::Keep;
}
