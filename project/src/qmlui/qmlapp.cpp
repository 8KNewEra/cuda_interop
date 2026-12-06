#include "src/qmlui/qmlapp.h"
#include "src/main/renderdebug.h"
#include "src/qmlui/playercontroller.h"
#include "src/qmlui/videoengine.h"
#include "src/qmlui/videoitem.h"
#include "src/qmlui/sparklineitem.h"
#include "src/qmlui/vblankclock.h"
#include "src/qmlui/windowchrome.h"
#include "src/qmlui/encodecontroller.h"
#include "src/qmlui/screenshotsettings.h"
#include "src/qmlui/decodesettings.h"
#include "src/qmlui/displayprobe.h"
#include "src/qmlui/presenthost.h"
#include "src/qmlui/guistallwatch.h"
#include "src/main/__global__.h"

#include <QApplication>
#include <QMessageBox>
#include <QSurfaceFormat>
#include <QQmlEngine>
#include <QQmlComponent>
#include <QQmlContext>
#include <QQuickItem>
#include <QQuickWindow>
#include <QQuickStyle>
#include <QDebug>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dwmapi.h>
#pragma comment(lib, "dwmapi.lib")

namespace {

// GL の既定フォーマット。GL を使うのは engine の GL の文脈だけ（GL 版の処理パスと比べるとき・CUDA_VIEWER_FRAMES=gl。
//   画面の描画は D3D11）
QSurfaceFormat defaultSurfaceFormat()
{
    QSurfaceFormat fmt;
    fmt.setRenderableType(QSurfaceFormat::OpenGL);
    fmt.setVersion(4, 5);
    fmt.setProfile(QSurfaceFormat::CompatibilityProfile);   // ヒストグラムの描画が固定機能（glBegin など）を使う
    fmt.setDepthBufferSize(24);
    fmt.setStencilBufferSize(8);
    fmt.setSwapInterval(g_vsync_swap_interval);
    // 文脈の既定の色バッファ: 10:10:10:2（以前の Qt の窓の 10bit 化の名残。文脈の形式を揃えるため変えていない）。
    //   画面に出る深さはスワップチェーンの形式で決まる（DxgiSwapChain）。CUDA_VIEWER_DISPLAY_BITS=8 で 8bit（問題が出たとき用）
    if (qgetenv("CUDA_VIEWER_DISPLAY_BITS") != "8") {
        fmt.setRedBufferSize(10);
        fmt.setGreenBufferSize(10);
        fmt.setBlueBufferSize(10);
        fmt.setAlphaBufferSize(2);
    }
    return fmt;
}

// vsync は NVIDIA ドライバの「垂直同期」設定に合わせる（DisplayProbe::vsyncPolicy。設定の変更は再起動で反映）
//   オン: 表示のペース（docs/RENDER_CORE.md 2）がどのコマをどの vblank に出すかを決める
//   オフ・高速: 表示のペースは使わない（届いたらすぐ描く。ティアリングは覚悟。g_vsync_paced、__global__.h）
void applyVsyncPolicy()
{
    const DisplayProbe::VsyncPolicy vp = DisplayProbe::vsyncPolicy();
    g_vsync_swap_interval = vp.swapInterval;
    g_vsync_paced         = vp.paced;
    g_vsync_text          = vp.text;
    DisplayProbe::logPowerPolicy();   // 表示用 GPU のクロック（電源管理モード）。ログだけ
}

void registerQmlTypes()
{
    qmlRegisterType<VideoItem>("CudaViewer", 1, 0, "VideoItem");
    qmlRegisterType<HistogramItem>("CudaViewer", 1, 0, "HistogramItem");
    qmlRegisterType<SparklineItem>("CudaViewer", 1, 0, "SparklineItem");   // qml/Sparkline.qml の中身
}

// QML から見える C++ の窓口（context property）
void exposeToQml(QQmlContext* ctx, PlayerController& player, WindowChrome& chrome)
{
    ctx->setContextProperty("player", &player);
    ctx->setContextProperty("chrome", &chrome);
    ctx->setContextProperty("encoder", player.encoder());
    ctx->setContextProperty("shotSettings", player.screenshotSettings());
    ctx->setContextProperty("decodeSettings", player.decodeSettings());
}

// engine への知らせ: 拍（kickPresent）の UpdateRequest の宛先。
//   描画の前後の知らせ（フェンス・GPU の時刻）と Present が画面に入った知らせは PresentHost が直接出す
void connectEngineHooks(QQuickWindow* w)
{
    if (VideoEngine* eng = VideoEngine::instance()) eng->setPresentWindow(w);
}

// 見える窓につなぐもの: タイトルバー、vblank の計測、画面に出るまでの深さ、ダークの枠
//   d3d: 表示の D3D11 のデバイス（DisplayProbe が画面合成を調べるのに使い回す）
void attachVisibleWindow(QWindow* w, PlayerController& player, WindowChrome& chrome, ID3D11Device* d3d)
{
    chrome.attach(w);
    VblankClock::instance().setWindow(w);   // 窓があるモニターの vblank（DWM は画面全体＝メインのモニターの値しか返さない）
    DisplayProbe::install(w, &player, d3d);
    // ダーク（タイトルバーは消しているが、システムメニュー等の配色用に残す）
    const HWND hwnd = reinterpret_cast<HWND>(w->winId());
    BOOL dark = TRUE;
    DwmSetWindowAttribute(hwnd, 20, &dark, sizeof(dark)); // Windows 11
    DwmSetWindowAttribute(hwnd, 19, &dark, sizeof(dark)); // Windows 10 fallback
}

int execAndStop(QApplication& app)
{
    const int rc = app.exec();
    VblankClock::instance().stop();
    if (VideoEngine* eng = VideoEngine::instance()) eng->setPresentWindow(nullptr);
    return rc;
}

// ---- 自前の表示（PresentHost）。host.initialize が済んでいること ----
int runWithPresentHost(QApplication& app, PlayerController& player, WindowChrome& chrome, PresentHost& host)
{
    QQuickWindow* qw = host.quickWindow();
    QQmlEngine qml;
    qml.setIncubationController(qw->incubationController());
    QObject::connect(&qml, &QQmlEngine::quit, &app, &QCoreApplication::quit);
    exposeToQml(qml.rootContext(), player, chrome);

    QQmlComponent comp(&qml, QUrl(QStringLiteral("qrc:/qml/MainView.qml")));
    QObject* obj = comp.isReady()
        ? comp.createWithInitialProperties({ { QStringLiteral("hostWindow"), QVariant::fromValue<QObject*>(&host) } })
        : nullptr;
    auto* root = qobject_cast<QQuickItem*>(obj);
    if (!root) {
        qWarning() << "[main] MainView.qml を読めない:" << comp.errors();
        delete obj;
        return -1;
    }
    host.setRootItem(root);

    connectEngineHooks(qw);
    attachVisibleWindow(&host, player, chrome, host.d3dDevice());
    player.setDisplayBits(host.displayBits());
    RENDER_LOG << "[main] 表示の色深度:" << host.displayBits() << "bit";

    host.show();
    const int rc = execAndStop(app);
    host.shutdown();
    delete root;   // QML のエンジンより先に
    return rc;
}

} // namespace

void QmlApp::prepare()
{
    applyVsyncPolicy();
    QSurfaceFormat::setDefaultFormat(defaultSurfaceFormat());

    // Qt Quick は D3D11 で描く（PresentHost が swapchain のデバイスを渡す。engine の組のテクスチャもそのデバイスに作る）
    QQuickWindow::setGraphicsApi(QSGRendererInterface::Direct3D11);

    // 表示まわりの環境（環境ごとの挙動の違いを追うため）
    RENDER_LOG << QString("[env] Qt %1、表示 %2、垂直同期 %3、swap interval %4、表示のペース %5")
                          .arg(QString::fromLatin1(qVersion()))
                          .arg(QStringLiteral("自前の DXGI スワップチェーン（PresentHost）"))
                          .arg(g_vsync_text)
                          .arg(g_vsync_swap_interval)
                          .arg(g_vsync_paced ? "使う" : "使わない（届いたらすぐ描く）");

    // カスタマイズ可能なスタイル（Windows スタイルは背景差し替えを嫌う）
    QQuickStyle::setStyle("Basic");
}

int QmlApp::run(QApplication& app)
{
    PlayerController player;
    if (!player.initialize()) {
        QMessageBox::critical(nullptr, QObject::tr("初期化エラー"),
                              QObject::tr("CUDA の初期化に失敗しました。\n"
                                          "Widgets 版（引数なし）で起動してください。"));
        return 1;
    }
    registerQmlTypes();
    // 診断（RENDER_DEBUG=1 のときだけ）: GUI スレッドが止まったら呼び出し履歴を取る（render_stalls.txt）
    GuiStallWatch stallWatch;

    // player より後に宣言する（QML を先に破棄し、その後に engine を破棄する）
    // OS のタイトルバーを消してヘッダーをタイトルバーにする
    WindowChrome chrome;

    PresentHost host;
    host.setTitle(QStringLiteral("CUDA Master VideoViewer"));
    host.setMinimumSize(QSize(1200, 600));   // 操作行（ジャンプ・再生ボタン・速度など）が重ならない幅
    host.resize(1440, 900);
    QString err;
    if (!host.initialize(&err)) {
        // 以前は Qt の窓（描画スレッド）に切り替えていたが、その経路は削除した（対象は NVIDIA の GPU の Windows だけ）
        qWarning().noquote() << "[present] 表示を作れない:" << err;
        QMessageBox::critical(nullptr, QObject::tr("表示の初期化エラー"),
                              QObject::tr("画面への表示（DXGI のスワップチェーンと CUDA の連携）を作れませんでした。\n"
                                          "NVIDIA のドライバを最新にしてから、もう一度起動してください。\n\n詳細: %1").arg(err));
        return 1;
    }
    return runWithPresentHost(app, player, chrome, host);
}
