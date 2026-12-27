// ==============================================================
// VideoEngine の表示まわり: 映す範囲（setView）、表示用の縮小と表示ツール（renderDisplay → 裏の組）、
//   一時停止中の描き直し（redisplay）。すべて GUI スレッド
//   組のテクスチャは表示の大きさ（displayCap_ = 窓がある画面の大きさ × 余白）。全解像度の画像は FrameStore（CUDA の array）
// ==============================================================
#include "src/qmlui/engine/videoengine.h"
#include "src/main/renderdebug.h"
#include "src/main/apicheck.h"
#include "cuda_kernels/hdr_color.h"

#include <QDebug>
#include <QGuiApplication>
#include <QScreen>
#include <QTimer>
#include <QtMath>
#include <algorithm>
#include <cmath>
#include <utility>

namespace {
// 縮小の読みの数（CUDA_VIEWER_VIEW_TAPS。測り比べる用。既定 kViewDefaultTaps）
int viewTapsFromEnv()
{
    bool ok = false;
    const int v = qEnvironmentVariableIntValue("CUDA_VIEWER_VIEW_TAPS", &ok);
    const int taps = ok ? std::clamp(v, 1, dispgpu::kViewMaxTaps) : dispgpu::kViewDefaultTaps;
    if (ok) qInfo().noquote() << QString("[VideoEngine] 表示の縮小の読み: 縦横 %1 個まで（CUDA_VIEWER_VIEW_TAPS）").arg(taps);
    return taps;
}

// 再生中に新しいコマが来ると見てよい間隔（これより最近 upload していれば描き直さず、次のコマに新しい範囲で描かせる）
constexpr qint64 kRedisplayAfterUploadNs = 40'000'000;
// 拡大表示では、映す範囲の外側も上下左右に表示の大きさのこの割合ずつ余分に描いておく（パンした直後、新しい範囲のコマが
//   来るまでの間に端が黒く抜けないように。VideoItem は余分を含めた範囲から今の範囲を切り出して貼る）
constexpr double kOverscan = 0.25;

// 片側の余白（出力の画素。整数にして、映す範囲の左上がテクスチャの画素の境目に来るようにする = 1:1 のまま）
int overscanPx(double wantPx, double roomSrc, double pxPerSrc, int roomTex)
{
    return std::max(0, std::min({ int(wantPx), int(std::floor(roomSrc * pxPerSrc)), roomTex }));
}
}

// ==============================================================
// 映す範囲
// ==============================================================

void VideoEngine::setView(const QRectF& srcRect, const QSize& outPx)
{
    if (outPx.width() > displayCap_.width() || outPx.height() > displayCap_.height()) updateDisplayCap(outPx);
    const ViewRequest v{srcRect, outPx, turn_};
    if (v == view_) return;
    view_ = v;
    // 次の GUI の処理で、今のコマを新しい範囲で描き直すか決める（続けて呼ばれても 1 回にまとめる）
    if (!redisplayPending_) {
        redisplayPending_ = true;
        QTimer::singleShot(0, this, [this] { redisplay(); });
    }
}

void VideoEngine::setTurn(int turn)
{
    if (turn == turn_) return;
    const int from = std::exchange(turn_, turn);
    pickResult_.clear();                      // 前の向きの位置
    view_ = ViewRequest{QRectF(), QSize(), turn_};   // 範囲は VideoItem が渡し直す（それまでは全体を収める）
    emit turnChanged(from);
    if (!redisplayPending_) {
        redisplayPending_ = true;
        QTimer::singleShot(0, this, [this] { redisplay(); });
    }
}

void VideoEngine::setHdrOut(const HdrOut& out, const HdrOut& wide)
{
    const HdrOut before = hdrOut();
    hdrOut_  = out;
    wideOut_ = wide;
    if (!(before == hdrOut()) && !redisplayPending_) {
        redisplayPending_ = true;
        QTimer::singleShot(0, this, [this] { redisplay(); });
    }
}

// 窓がある画面が決まった・変わった（PresentHost）。px は画面の実画素。組の大きさと数を決め直す（組は acquireBack が作り直す）
void VideoEngine::setScreenPx(const QSize& px)
{
    if (px.isEmpty() || px == screenPx_) return;
    screenPx_ = px;
    const qint64 made = slotsMade_ * DisplayTexture::bytes(displayCap_);
    displayCap_ = QSize();   // 小さい画面へ移ったら縮める
    updateDisplayCap();
    if (ringDecided_) ringSize_ = decideRingSize(DisplayTexture::bytes(displayCap_), made);
}

// 画面のガンマ（docs/RENDER_CORE.md 1.7）。モニターの HDR がオンなら Windows が SDR の窓を sRGB のカーブで読むので、逆のカーブに直して渡す。
//   オフなら 2.2 のモニターとみなし、差の分だけかける（2.2 なら何もしない）
VideoEngine::ScreenGamma VideoEngine::screenGamma() const
{
    ScreenGamma g;
    const int v = g_AppSettings.screen_gamma10;
    if (v <= 0 || (hdr_ && hdrOut().on()) || (!monitorHdr_ && v == 22)) return g;
    g.power = monitorHdr_ ? v / 10.0f : v / 22.0f;
    g.srgb  = monitorHdr_;
    return g;
}

void VideoEngine::updateScreenGamma(bool monitorHdr)
{
    monitorHdr_ = monitorHdr;
    if (screenGamma() == renderedGamma_ || redisplayPending_) return;
    redisplayPending_ = true;
    QTimer::singleShot(0, this, [this] { redisplay(); });
}

// 組のテクスチャの大きさ: 窓がある画面（実画素）× 余白の分（kOverscan）。頼まれた大きさがそれを超えたら広げる。
//   全部の画面の最大にはしない（2026-12-26: 使っていない側の画面が DSR の 12288x6480 で、18432x9720 を頼んで作れなかった）。
//   余白を足して D3D11 の上限（1 辺 16384）を超える分は切る（余白が減るだけ: renderDisplay）。
//   変わったら組は acquireBack が回ってきたときに作り直す
void VideoEngine::updateDisplayCap(const QSize& atLeast)
{
    QSize cap = displayCap_.expandedTo(atLeast);
    const QSize screen = screenPx_.isEmpty() ? QSize(3840, 2160) : screenPx_;   // 窓がまだ無いとき
    const double k = 1.0 + 2.0 * kOverscan;
    cap = cap.expandedTo(QSize(qCeil(screen.width() * k), qCeil(screen.height() * k)));
    cap = cap.boundedTo(QSize(16384, 16384));
    if (cap == displayCap_) return;
    if (!screenPx_.isEmpty())
        qInfo().noquote() << QString("[VideoEngine] 組のテクスチャ（表示の大きさ）: %1x%2 RGBA16F（1 枚 %3 MB。窓がある画面 %4x%5）")
                                 .arg(cap.width()).arg(cap.height()).arg(DisplayTexture::bytes(cap) / 1e6, 0, 'f', 0)
                                 .arg(screen.width()).arg(screen.height());
    displayCap_ = cap;
}

// 処理後 → 裏の組のテクスチャ（表示用の縮小と表示ツール。cuda_kernels/display_view.cu）
//   組のテクスチャは作ったときの surface で書く。書く前に、描画がこの組を読み終えるのを GPU で待つ（backFreeAfter_）。
//   書き終えた合図は commitBack が付ける（描画はそれを待ってから貼る）
bool VideoEngine::renderDisplay()
{
    back_.used = QSize();
    back_.hdrWhite = 0;
    if (!back_.tex.valid() || !frames_.valid()) return false;
    const QSize texSize = back_.tex.size;

    // 映す範囲と大きさ。頼まれていなければ（VideoItem がまだ無い）全体を組のテクスチャに収める
    const QSize  disp = displaySize();        // 向きを直した後の大きさ（範囲はすべてこの座標）
    const QRectF whole(QPointF(0, 0), QSizeF(disp));
    QRectF src = view_.src.intersected(whole);
    QSize  out = view_.outPx;
    if (src.isEmpty() || out.isEmpty()) {
        src = whole;
        const double k = std::min({1.0, double(texSize.width()) / disp.width(), double(texSize.height()) / disp.height()});
        out = QSize(std::max(1, int(disp.width() * k)), std::max(1, int(disp.height() * k)));
    }
    out = out.boundedTo(texSize);   // 組のテクスチャを広げる前の組（次に回ってきたら作り直す）
    if (out.isEmpty()) return false;
    renderedView_ = view_;
    renderedHdrOut_ = hdrOut();

    // 拡大表示（映す範囲が画像より狭い向き）は外側も余分に描く（kOverscan）。倍率は変えず、余白は出力の整数画素
    {
        const double px = out.width() / src.width(), py = out.height() / src.height();
        const int roomW = texSize.width() - out.width(), roomH = texSize.height() - out.height();
        const int l = overscanPx(out.width() * kOverscan, src.left(), px, roomW / 2);
        const int r = overscanPx(out.width() * kOverscan, disp.width() - src.right(), px, roomW - l);
        const int t = overscanPx(out.height() * kOverscan, src.top(), py, roomH / 2);
        const int b = overscanPx(out.height() * kOverscan, disp.height() - src.bottom(), py, roomH - t);
        src = QRectF(src.left() - l / px, src.top() - t / py, src.width() + (l + r) / px, src.height() + (t + b) / py);
        out = QSize(out.width() + l + r, out.height() + t + b);
    }

    // 描画がこの組（前に表だったコマ）を読み終えるのを GPU で待ってから書く
    waitDrawn(backFreeAfter_);
    backFreeAfter_ = 0;

    dispgpu::ViewArgs a;
    const FrameStore::Plane& shown = procPlane();   // HDR 素材はリニアの RGBA16F。カーネルが SDR に圧縮するか HDR 用の値にする
    a.proc = shown.tex;
    a.orig = frames_.in().tex;
    a.procLinear = shown.texLinear;
    a.origLinear = frames_.in().texLinear;
    if (hdr_) { a.hdrPeak = hdrProcPeak(); a.hdrPeakOrig = hdrPeak(); }
    // a.hdrPeaks（場面ごとの明るさ）は、計測の時間に入るように下で
    if (hdr_ && grade()) { a.gradeOn = 1; a.grade = *grade(); }
    if (renderedHdrOut_.on()) {
        a.hdrOutScale = hdr_ ? kHdrWhiteNit / renderedHdrOut_.whiteNit : 1.0f;
        a.hdrOutMax   = renderedHdrOut_.maxNit / kHdrWhiteNit;
    }
    if (!hdr_) a.sdrPrim = VideoInfo.color.sdrPrim;   // 原色が BT.709 でない SDR 素材は、BT.709 に直すか、HDR の canvas に広いまま出す
    a.look = hdrLook();
    renderedGamma_ = screenGamma();
    a.outGamma = renderedGamma_.power;
    a.outSrgb  = renderedGamma_.srgb ? 1 : 0;
    a.srcW = width_;
    a.srcH = height_;
    a.turn  = turn_;
    a.dispW = disp.width();
    a.dispH = disp.height();
    a.sx = float(src.x()); a.sy = float(src.y()); a.sw = float(src.width()); a.sh = float(src.height());
    a.out  = back_.tex.surf;
    a.outW = out.width();
    a.outH = out.height();
    a.nearest = out.width() / src.width() >= 1.5 ? 1 : 0;
    static const int taps = viewTapsFromEnv();
    a.maxTaps = taps;   // 元の 1 画素が画面の 1.5px 以上は最近傍（以前の Nearest と同じ）

    a.checkerOn = alphaStored_ ? 1 : 0;

    // 表示ツール（長さは元画像の画素。以前の表示専用パスと同じ値）
    const AppSettings& g = g_AppSettings;
    // 補正前を一部しか書いていないコマ: 書いたときの境目・道具で出す（変えた分は次のコマから）
    const bool partial = !inValid_;
    a.compareOn    = (partial ? areaCompareDir_ >= 0 : g.compareEnabled) ? 1 : 0;
    a.compareDir   = partial ? std::max(areaCompareDir_, 0) : std::clamp(g.compare_dir, 0, 1);
    a.comparePos   = partial ? areaComparePos_ : std::clamp(g.compare_pos10, 0, 1000) / 1000.0f;
    a.compareLineW = std::max(2.0f, height_ / 540.0f);          // 8K で 8px
    a.channel      = g.channelEnabled ? std::clamp(g.channel_mode, 0, 3) : -1;
    a.zebraOn      = (g.zebraEnabled && (g.zebra_high_on || g.zebra_low_on)) ? 1 : 0;
    a.zebraHighOn  = g.zebra_high_on ? 1 : 0;
    a.zebraHigh    = std::clamp(g.zebra_high_level, 0, 100) / 100.0f;
    a.zebraLowOn   = g.zebra_low_on ? 1 : 0;
    a.zebraLow     = std::clamp(g.zebra_low_level, 0, 100) / 100.0f;
    a.zebraPeriod  = std::max(8.0f, height_ / 108.0f);          // 縞の幅は映像の高さに比例（8K で約 40px）
    // タイル境界の段差（タイル分割された動画のときだけ）
    const int tileCols = std::max(1, VideoInfo.width_scale), tileRows = std::max(1, VideoInfo.height_scale);
    a.seamOn = ((!partial || area_.tileW > 0 || area_.tileH > 0) && g.seamEnabled && g.seam_highlight && tileCols * tileRows > 1
                && width_ % tileCols == 0 && height_ % tileRows == 0) ? 1 : 0;
    a.tileCols = tileCols;
    a.tileRows = tileRows;
    a.tileW    = width_ / tileCols;
    a.tileH    = height_ / tileRows;
    a.seamThr  = std::clamp(g.seam_threshold, 1, 64) / 255.0f;
    a.seamBand = std::max(3, height_ / 360);                    // 8K で ±12px
    // 強調の色（QML の Theme.seamColors と同じ順）
    static const float kSeamColors[][3] = {
        {0.31f, 0.82f, 0.77f}, {1.00f, 0.10f, 0.90f}, {1.00f, 0.23f, 0.19f},
        {0.20f, 0.78f, 0.35f}, {1.00f, 0.84f, 0.04f}, {1.00f, 1.00f, 1.00f},
    };
    const float* sc = kSeamColors[std::clamp(g.seam_highlight_color, 0, 5)];
    for (int c = 0; c < 3; ++c) a.seamColor[c] = sc[c];

    perf_.displayCudaBegin(interop_stream);
    a.hdrPeaks = scenePeaks();
    if (viewFiltered_ && !CUDA_IMG_Proc->proc_view(a, procParams_, rgba16_, hdr_, interop_stream)) {
        static int fails = 0;   // 理由は CUDA_OK / launch_check が出す
        if (++fails <= 5) qWarning() << "[VideoEngine] 表示の大きさのフィルタに失敗。このコマはフィルタなしで出す";
    }
    const bool ok = CUDA_IMG_Proc->display_view(a, rgba16_, hdr_, interop_stream);
    perf_.displayCudaEnd(interop_stream);
    if (ok) {
        back_.used = out;
        back_.view = src;
        back_.turn = turn_;
        back_.hdrWhite = renderedHdrOut_.whiteNit;
    }
    return ok;
}

// 今のコマを今の映す範囲で描き直す（setView から。新しいコマが来る再生中は次のコマに任せる）
void VideoEngine::redisplay()
{
    redisplayPending_ = false;
    if (!initialize_completed_flag || !frame_valid_ || !frames_.valid() || releasing_) return;
    if (encode_state != STATE_NOT_ENCODE) return;
    if (view_ == renderedView_ && hdrOut() == renderedHdrOut_ && screenGamma() == renderedGamma_) return;   // 最後に描いたコマがもう今の範囲・今の出し方
    auto retryLater = [this](int ms) {
        if (redisplayPending_) return;
        redisplayPending_ = true;
        QTimer::singleShot(ms, this, [this] { redisplay(); });
    };
    // 再生中（最近 upload した）: 次のコマが新しい範囲で描く。来なければ後でもう一度見る
    const qint64 sinceUpload = mono_now_ns() - lastUploadNs_;
    if (steady_ && sinceUpload < kRedisplayAfterUploadNs) {
        retryLater(int((kRedisplayAfterUploadNs - sinceUpload) / 1000000) + 1);
        return;
    }
    // 処理済みで表を待つコマがある: それが出てから（同じコマを 2 つ積まない）
    if (!ready_.empty()) {
        retryLater(2);
        return;
    }
    if (!acquireBack()) { retryLater(2); return; }

    // 処理後は変わっていない（最後に処理したコマ）。ヒストグラムと波形は組ごとに持つので積み直す
    scopesToBack();
    renderDisplay();

    // 同じコマの描き直し: 通し番号は変えない（表示の計測は新しいコマとして数えない。onFrameShown）
    ShownFrame shown = rendered_;
    shown.uploadNs   = mono_now_ns();
    shown.upSeq      = 0;
    shown.releaseNs  = 0;
    shown.releaseGen = 0;
    commitBack(shown, 0, 0);
    emit frameReady();
}
