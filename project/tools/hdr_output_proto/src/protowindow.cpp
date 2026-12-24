#include "protowindow.h"
#include "chartitem.h"

#include <QCoreApplication>
#include <QDebug>
#include <QFile>
#include <QKeyEvent>
#include <QMouseEvent>
#include <QQmlComponent>
#include <QQmlContext>
#include <QQmlEngine>
#include <QQuickGraphicsDevice>
#include <QQuickItem>
#include <QQuickRenderControl>
#include <QQuickRenderTarget>
#include <QQuickWindow>
#include <QWinEventNotifier>
#include <algorithm>
#include <cmath>

namespace {
constexpr int   kChartW = 1920, kChartH = 1080;
constexpr float kDefaultWhite = 203;   // Windows から取れないとき

class HostRenderControl : public QQuickRenderControl
{
public:
    explicit HostRenderControl(QWindow* host) : host_(host) {}
    QWindow* renderWindow(QPoint* offset) override
    {
        if (offset) *offset = QPoint(0, 0);
        return host_;
    }

private:
    QWindow* host_;
};
} // namespace

ProtoWindow::ProtoWindow()
{
    setSurfaceType(QSurface::Direct3DSurface);
    setTitle(QStringLiteral("HDR 出力の試作"));
    resize(1280, 720);
    setMinimumSize(QSize(1100, 700));
    poll_.setInterval(1000);
    connect(&poll_, &QTimer::timeout, this, &ProtoWindow::pollDisplay);
}

ProtoWindow::~ProtoWindow()
{
    // 合図 → QML の物（絵の包みを含む）→ QML → 窓 → RHI の順に消す。D3D の物（chart_ / swap_）は最後
    started_ = false;
    ready_.reset();
    root_.reset();
    component_.reset();
    engine_.reset();
    quick_.reset();
    control_.reset();
    if (chart_) chart_->Release();
}

QSize ProtoWindow::clientPx() const
{
    RECT r{};
    GetClientRect(reinterpret_cast<HWND>(winId()), &r);
    return QSize(int(r.right - r.left), int(r.bottom - r.top));
}

bool ProtoWindow::start(QString* error)
{
    auto fail = [error](const QString& m) { if (error) *error = m; return false; };
    const QSize px = clientPx();
    std::string e;
    if (!swap_.create(reinterpret_cast<HWND>(winId()), px.width(), px.height(), &e)) return fail(QString::fromStdString(e));

    D3D11_TEXTURE2D_DESC td{};
    td.Width = kChartW;
    td.Height = kChartH;
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    if (FAILED(swap_.device()->CreateTexture2D(&td, nullptr, &chart_))) return fail(QStringLiteral("chart texture could not be created"));

    control_ = std::make_unique<HostRenderControl>(this);
    quick_ = std::make_unique<QQuickWindow>(control_.get());
    quick_->setColor(Qt::black);
    quick_->setGraphicsDevice(QQuickGraphicsDevice::fromDeviceAndContext(swap_.device(), swap_.context()));
    if (!control_->initialize()) return fail(QStringLiteral("QQuickRenderControl::initialize failed (D3D11)"));

    engine_ = std::make_unique<QQmlEngine>();
    engine_->rootContext()->setContextProperty(QStringLiteral("proto"), this);
    component_ = std::make_unique<QQmlComponent>(engine_.get(), QUrl(QStringLiteral("qrc:/qml/main.qml")));
    QObject* obj = component_->create();
    root_.reset(qobject_cast<QQuickItem*>(obj));
    if (!root_) {
        delete obj;
        return fail(component_->errorString());
    }
    root_->setParentItem(quick_->contentItem());
    auto* item = root_->findChild<ChartItem*>(QStringLiteral("chart"));
    if (!item) return fail(QStringLiteral("main.qml: chart not found"));
    item->setTexture(chart_, QSize(kChartW, kChartH));

    started_ = true;
    info_ = HdrSwap::queryDisplay(reinterpret_cast<HWND>(winId()));
    applyOutput();
    updateTarget();
    poll_.start();

    ready_ = std::make_unique<QWinEventNotifier>(swap_.waitable());
    connect(ready_.get(), &QWinEventNotifier::activated, this, [this] {
        token_ = true;
        frame();
    });
    return true;
}

// ---- 状態 ----

float ProtoWindow::uiWhite() const
{
    if (uiWhiteSet_ > 0) return uiWhiteSet_;
    return info_.sdrWhiteNit > 0 ? info_.sdrWhiteNit : kDefaultWhite;
}

void ProtoWindow::applyOutput()
{
    const bool on = wantHdr_ && info_.hdrOn;   // Windows の HDR がオフなら SDR で出す
    if (on != swap_.hdr()) swap_.setHdr(on);
    updateChart();
    emit changed();
}

void ProtoWindow::updateChart()
{
    // 映像の明るさ（nit）は UI の白で割って入れるので、UI の白が変わったら作り直す（本体では表示の段の係数が変わるだけ）
    if (chartWhite_ == uiWhite()) return;
    chartWhite_ = uiWhite();
    const auto img = makeChart(kChartW, kChartH, chartWhite_);
    swap_.context()->UpdateSubresource(chart_, 0, nullptr, img.data(), kChartW * 8, 0);
}

void ProtoWindow::pollDisplay()
{
    const DisplayInfo now = HdrSwap::queryDisplay(reinterpret_cast<HWND>(winId()));
    if (now == info_) return;
    info_ = now;
    applyOutput();
}

QString ProtoWindow::infoText() const
{
    auto nit = [](float v) { return v > 0 ? QString::number(std::lround(v)) + QStringLiteral(" nit") : QStringLiteral("不明"); };
    QString out = swap_.hdr() ? QStringLiteral("HDR（PQ / BT.2020）") : QStringLiteral("SDR");
    if (wantHdr_ && !swap_.hdr())
        out += info_.hdrOn ? QStringLiteral("  ※ HDR に切り替えられない") : QStringLiteral("  ※ Windows の HDR がオフ");
    return QStringLiteral("出力: %1\nUI の白: %2%3\nWindows の HDR: %4 / SDR の白: %5\nモニターの最大: %6（全面 %7）/ %8 bit")
        .arg(out, nit(uiWhite()), uiWhiteSet_ > 0 ? QString() : QStringLiteral("（Windows に合わせる）"),
             info_.hdrOn ? QStringLiteral("オン") : QStringLiteral("オフ"), nit(info_.sdrWhiteNit),
             nit(info_.maxNit), nit(info_.maxFullNit), QString::number(info_.bits));
}

QVariantList ProtoWindow::patches() const
{
    QVariantList l;
    for (const Patch& p : chartPatches())
        l << QVariantMap{ { "label", QString::fromStdString(p.label) }, { "x", p.x }, { "y", p.y }, { "w", p.w }, { "h", p.h } };
    return l;
}

QVariantList ProtoWindow::ticks() const
{
    QVariantList l;
    for (int n : { 10, 100, 203, 400, 650, 1000, 1500 })
        l << QVariantMap{ { "label", QString::number(n) }, { "x", pqCode(float(n)) / pqCode(kRampTopNit) } };
    return l;
}

void ProtoWindow::toggleHdr()
{
    wantHdr_ = !wantHdr_;
    applyOutput();
}

void ProtoWindow::setUiWhite(double nit)
{
    uiWhiteSet_ = nit > 0 ? std::clamp(float(nit), 80.0f, 480.0f) : 0.0f;
    applyOutput();
}

// ---- 描画 ----

void ProtoWindow::updateTarget()
{
    const QSize px = clientPx();
    if (!started_ || px.isEmpty()) return;   // 最小化
    quick_->setRenderTarget({});             // canvas を作り直す前に、Qt が持つ参照を外す
    if (!swap_.resize(px.width(), px.height())) {
        qWarning() << "[proto] resize failed" << px;
        return;
    }
    const qreal dpr = devicePixelRatio();
    const QSizeF logical = QSizeF(px) / dpr;
    quick_->setGeometry(0, 0, int(std::ceil(logical.width())), int(std::ceil(logical.height())));
    quick_->contentItem()->setSize(logical);
    root_->setSize(logical);
    QQuickRenderTarget rt = QQuickRenderTarget::fromD3D11Texture(swap_.canvas(), uint(DXGI_FORMAT_R16G16B16A16_FLOAT), px);
    rt.setDevicePixelRatio(dpr);
    quick_->setRenderTarget(rt);
}

void ProtoWindow::renderScene()
{
    control_->polishItems();
    control_->beginFrame();
    control_->sync();
    control_->render();
    control_->endFrame();
}

void ProtoWindow::frame()
{
    if (!started_ || !token_ || !isExposed() || !swap_.canvas()) return;   // 見えていない間は合図を持ったまま待つ
    if (clientPx() != QSize(swap_.width(), swap_.height())) updateTarget();
    if (!swap_.canvas()) return;
    token_ = false;
    renderScene();
    if (!swap_.present(uiWhite())) qWarning() << "[proto] present failed";
}

void ProtoWindow::exposeEvent(QExposeEvent*) { frame(); }

void ProtoWindow::resizeEvent(QResizeEvent*)
{
    updateTarget();
    frame();
}

// ---- 自動の確かめ ----

Rgb ProtoWindow::wantCode(Rgb nit) const
{
    if (swap_.hdr()) return { pqCode(nit.r), pqCode(nit.g), pqCode(nit.b) };
    const float w = uiWhite();
    auto q = [w](float v) { return 1023.0f * std::clamp(extSrgb(v / w), 0.0f, 1.0f); };
    const Rgb c = nit2020To709(nit);
    return { q(c.r), q(c.g), q(c.b) };
}

std::vector<ProtoWindow::Probe> ProtoWindow::probes() const
{
    std::vector<Probe> v;
    const float W = float(swap_.width()), H = float(swap_.height());
    for (const Patch& p : chartPatches())   // 名札を避けて、上から 3 割の所
        v.push_back({ QStringLiteral("映像 ") + QString::fromStdString(p.label),
                      { int((p.x + p.w * 0.5f) * W), int((p.y + p.h * 0.3f) * H) }, wantCode(p.nit) });

    auto item = [&](const char* name, const QString& label, float nit) {
        const auto* it = root_->findChild<QQuickItem*>(QString::fromLatin1(name));
        if (!it) return;
        const QPointF c = it->mapToItem(root_.get(), QPointF(it->width() / 2, it->height() / 2)) * devicePixelRatio();
        v.push_back({ label, { int(c.x()), int(c.y()) }, wantCode({ nit, nit, nit }) });
    };
    const float w = uiWhite(), a = 128.0f / 255.0f;
    item("probeFlat",  QStringLiteral("映像 灰色 100 nit"), kFlatNit);
    item("probeWhite", QStringLiteral("UI の白"), w);
    // 半透明の白を灰色 100 nit に重ねた所: 今の画面と同じ空間（sRGB のカーブの上）で混ざる
    item("probeHalf",  QStringLiteral("UI の半透明の白 + 映像 100 nit"), extSrgbInv(a + (1 - a) * extSrgb(kFlatNit / w)) * w);
    return v;
}

void ProtoWindow::runCheck()
{
    if (!started_ || !isExposed()) return;
    const bool  keepHdr = wantHdr_;
    const float keepWhite = uiWhiteSet_;
    QString log = QStringLiteral("HDR 出力の試作: 自動の確かめ（Qt %1）\n%2\n").arg(QString::fromLatin1(qVersion()), infoText());
    int ok = 0, all = 0, hdrRuns = 0;
    for (int hdr = 0; hdr < 2; ++hdr) {
        for (float white : { 100.0f, 203.0f, 300.0f }) {
            wantHdr_ = hdr != 0;
            uiWhiteSet_ = white;
            applyOutput();
            if (swap_.hdr() != (hdr != 0)) continue;   // HDR で出せない
            hdrRuns += hdr;
            renderScene();
            const std::vector<Probe> ps = probes();
            std::vector<Px> at;
            for (const Probe& p : ps) at.push_back(p.at);
            std::vector<Rgb10> got;
            if (!swap_.present(uiWhite(), &at, &got) || got.size() != ps.size()) {
                log += QStringLiteral("\n読み戻しに失敗\n");
                ++all;
                continue;
            }
            log += QStringLiteral("\n[%1 出力 / UI の白 %2 nit]  出るはずの値 → 実際の値（10bit）\n").arg(hdr ? "HDR" : "SDR").arg(white);
            for (size_t i = 0; i < ps.size(); ++i) {
                const Rgb w = ps[i].want;
                const Rgb10 g = got[i];
                const bool pass = codeOk(g.r, w.r, hdr != 0) && codeOk(g.g, w.g, hdr != 0) && codeOk(g.b, w.b, hdr != 0);
                ++all;
                ok += pass;
                log += QStringLiteral("  %1  %2 %3 %4 → %5 %6 %7  %8\n").arg(pass ? "OK" : "NG")
                           .arg(std::lround(w.r), 4).arg(std::lround(w.g), 4).arg(std::lround(w.b), 4)
                           .arg(g.r, 4).arg(g.g, 4).arg(g.b, 4).arg(ps[i].name);
            }
        }
    }
    wantHdr_ = keepHdr;
    uiWhiteSet_ = keepWhite;

    const QString path = QCoreApplication::applicationDirPath() + QStringLiteral("/hdr_check.txt");
    result_ = QStringLiteral("自動の確かめ: %1 / %2 OK%3").arg(ok).arg(all)
                  .arg(hdrRuns ? QString() : QStringLiteral("（SDR だけ。HDR は Windows の HDR をオンにしてから）"));
    log += QStringLiteral("\n") + result_ + QStringLiteral("\n");
    QFile f(path);
    if (f.open(QIODevice::WriteOnly)) {
        f.write(log.toUtf8());
        result_ += QStringLiteral("\n") + path;
    } else {
        result_ += QStringLiteral("\nファイルに書けない: ") + path;
    }
    qInfo().noquote() << log;
    applyOutput();
}

// ---- 操作 ----

void ProtoWindow::keyPressEvent(QKeyEvent* e)
{
    switch (e->key()) {
    case Qt::Key_H: toggleHdr(); break;
    case Qt::Key_1: setUiWhite(100); break;
    case Qt::Key_2: setUiWhite(203); break;
    case Qt::Key_3: setUiWhite(300); break;
    case Qt::Key_0: setUiWhite(0); break;
    case Qt::Key_Up:   setUiWhite(uiWhite() + 10); break;
    case Qt::Key_Down: setUiWhite(uiWhite() - 10); break;
    case Qt::Key_C: if (!e->isAutoRepeat()) runCheck(); break;
    case Qt::Key_A: animating_ = !animating_; emit changed(); break;
    case Qt::Key_F11: if (visibility() == QWindow::FullScreen) showNormal(); else showFullScreen(); break;
    case Qt::Key_Escape: close(); break;
    default: QWindow::keyPressEvent(e);
    }
}

void ProtoWindow::mousePressEvent(QMouseEvent* e)   { if (started_) QCoreApplication::sendEvent(quick_.get(), e); }
void ProtoWindow::mouseReleaseEvent(QMouseEvent* e) { if (started_) QCoreApplication::sendEvent(quick_.get(), e); }
