#include "src/qmlui/qmlapp.h"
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
#ifdef CUDA_VIEWER_DISPLAY_VERIFY
#include "src/qmlui/displayverify.h"   // 検証用ビルドだけ（CONFIG+=display_verify）
#endif
#include "src/main/__global__.h"

#include <QApplication>
#include <QMessageBox>
#include <QSurfaceFormat>
#include <QQmlApplicationEngine>
#include <QQmlEngine>
#include <QQmlComponent>
#include <QQmlContext>
#include <QQuickItem>
#include <QQuickWindow>
#include <QQuickStyle>
#include <QOpenGLContext>
#include <QOpenGLFunctions>
#include <QDebug>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dwmapi.h>
#pragma comment(lib, "dwmapi.lib")

namespace {

// 表示の経路: 既定は自前の DXGI スワップチェーン（PresentHost）。CUDA_VIEWER_PRESENT=qt で従来の Qt の窓（診断用）
bool usePresentHost()
{
    return qEnvironmentVariable("CUDA_VIEWER_PRESENT").trimmed().toLower() != "qt";
}

// GL の既定フォーマット。VideoEngine・共有の文脈・表示（どちらの経路も）はすべてこれで作る（共有には同じ形式が要る）
QSurfaceFormat defaultSurfaceFormat()
{
    QSurfaceFormat fmt;
    fmt.setRenderableType(QSurfaceFormat::OpenGL);
    fmt.setVersion(4, 5);
    fmt.setProfile(QSurfaceFormat::CompatibilityProfile);   // ヒストグラムの描画が固定機能（glBegin など）を使う
    fmt.setDepthBufferSize(24);
    fmt.setStencilBufferSize(8);
    fmt.setSwapInterval(g_vsync_swap_interval);
    // 表示の 10bit 化（従来の経路のウィンドウの色バッファ）: 10:10:10:2 を要求する。取れなければ 8bit に落ちるだけ。
    //   アルファも 2bit で指定する（RGB だけだと WGL が 8bit の形式を選ぶ。実機（NVIDIA）で確認済み）。
    //   自前の表示ではスワップチェーンの形式で決まる（DxgiSwapChain）。CUDA_VIEWER_DISPLAY_BITS=8 で 8bit（問題が出たとき用）
    if (qgetenv("CUDA_VIEWER_DISPLAY_BITS") != "8") {
        fmt.setRedBufferSize(10);
        fmt.setGreenBufferSize(10);
        fmt.setBlueBufferSize(10);
        fmt.setAlphaBufferSize(2);
    }
    return fmt;
}

// vsync は NVIDIA ドライバの「垂直同期」設定に合わせる（DisplayProbe::vsyncPolicy。設定の変更は再起動で反映）
//   オン: 表示のペース（docs/DECODE_CORE.md 3.6）がどのコマをどの vblank に出すかを決める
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

// engine への知らせ（どちらの経路も同じ）。従来の経路では描画スレッド、自前の表示では GUI スレッドで来る
//   sync の始め: sync の回数（拍が済んだ swap に応えて待たないため）
//   描画の前: 計測（描画の GPU の時刻。CSV の rnd_*）
//   描画の後（swap / Present の前）: 表から外した組に engine が書く前に待つフェンス（displayDoneFence）
//   swap が戻った知らせ（onRenderThreadSwapped）は経路ごと（従来: frameSwapped、自前: 待機ハンドルの合図）
void connectEngineHooks(QQuickWindow* w)
{
    QObject::connect(w, &QQuickWindow::beforeSynchronizing, w, [] {
        if (VideoEngine* eng = VideoEngine::instance()) eng->noteBeforeSync();
    }, Qt::DirectConnection);
    QObject::connect(w, &QQuickWindow::beforeRendering, w, [w] {
        if (VideoEngine* eng = VideoEngine::instance()) eng->noteBeforeRendering(w);
    }, Qt::DirectConnection);
    QObject::connect(w, &QQuickWindow::afterRendering, w, [w] {
        if (VideoEngine* eng = VideoEngine::instance()) eng->noteAfterRendering(w);
    }, Qt::DirectConnection);
    // 拍（kickPresent）の UpdateRequest の宛先
    if (VideoEngine* eng = VideoEngine::instance()) eng->setPresentWindow(w);
}

// 見える窓につなぐもの（どちらの経路も同じ）: タイトルバー、vblank の計測、画面に出るまでの深さ、ダークの枠
void attachVisibleWindow(QWindow* w, PlayerController& player, WindowChrome& chrome)
{
    chrome.attach(w);
    VblankClock::instance().setWindow(w);   // 窓があるモニターの vblank（DWM は画面全体＝メインのモニターの値しか返さない）
    DisplayProbe::install(w, &player);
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

    VideoEngine::setPresentOnGuiThread(true);   // 描画も GUI スレッド（swap の排他は要らない）
    connectEngineHooks(qw);
    attachVisibleWindow(&host, player, chrome);
    player.setDisplayBits(host.displayBits());
    qDebug() << "[main] 表示の色深度:" << host.displayBits() << "bit";

    host.show();
    const int rc = execAndStop(app);
    host.shutdown();
    delete root;   // QML のエンジンより先に
    return rc;
}

// ---- 従来の Qt の窓（threaded render loop）----
// 診断（従来の経路だけ。最後のリファクタで外す）:
//   CUDA_VIEWER_SWAP_FINISH=1   … swap の直後に glFinish（ドライバの待ち行列の切り分け。効果なし）
//   CUDA_VIEWER_PRESWAP_FINISH=1 … swap の前にこのフレームの描画の完了を glFinish で待つ（ちらつきが減った）
void connectQtWindowDiagnostics(QQuickWindow* w)
{
    static const bool swapFinish = qEnvironmentVariableIntValue("CUDA_VIEWER_SWAP_FINISH") == 1;
    static const bool preSwapFinish = qEnvironmentVariableIntValue("CUDA_VIEWER_PRESWAP_FINISH") == 1;
    if (swapFinish) qDebug() << "[diag] CUDA_VIEWER_SWAP_FINISH=1: swap の直後に glFinish";
    if (preSwapFinish) qDebug() << "[diag] CUDA_VIEWER_PRESWAP_FINISH=1: swap の前に glFinish";
    if (preSwapFinish) {
        QObject::connect(w, &QQuickWindow::afterRendering, w, [w] {
            w->beginExternalCommands();   // ためていたこのフレームの描画を GL へ出させる
            if (QOpenGLContext* c = QOpenGLContext::currentContext()) c->functions()->glFinish();
            w->endExternalCommands();
        }, Qt::DirectConnection);
    }
    // swap が戻った知らせ（描画スレッド。表示の計測と拍）
    QObject::connect(w, &QQuickWindow::frameSwapped, w, [] {
        if (swapFinish) {
            if (QOpenGLContext* c = QOpenGLContext::currentContext()) c->functions()->glFinish();
        }
        if (VideoEngine* eng = VideoEngine::instance()) eng->onRenderThreadSwapped();
    }, Qt::DirectConnection);
}

// 実際に取れた色バッファの深さ（10 / 8）を動画情報へ。sceneGraphInitialized は描画スレッドで来るので player へは Queued
void reportQtWindowBits(QQuickWindow* w, PlayerController& player)
{
    auto report = [w, &player] {
        QOpenGLContext* c = QOpenGLContext::currentContext();
        const int bits = c ? c->format().redBufferSize() : w->format().redBufferSize();
        QMetaObject::invokeMethod(&player, [&player, bits] { player.setDisplayBits(bits); }, Qt::QueuedConnection);
        qDebug() << "[main] 表示の色深度:" << bits << "bit";
    };
    if (w->isSceneGraphInitialized()) report();
    else QObject::connect(w, &QQuickWindow::sceneGraphInitialized, w, report, Qt::DirectConnection);
}

int runWithQtWindow(QApplication& app, PlayerController& player, WindowChrome& chrome)
{
    QQmlApplicationEngine qml;
    exposeToQml(qml.rootContext(), player, chrome);
    qml.load(QUrl(QStringLiteral("qrc:/qml/Main.qml")));
    if (qml.rootObjects().isEmpty()) return -1;
    auto* window = qobject_cast<QQuickWindow*>(qml.rootObjects().first());
    if (!window) return -1;

    connectEngineHooks(window);
    connectQtWindowDiagnostics(window);
    attachVisibleWindow(window, player, chrome);
    reportQtWindowBits(window, player);
#ifdef CUDA_VIEWER_DISPLAY_VERIFY
    DisplayVerify::install(window);   // 表示の 10bit 検証（Ctrl+Shift+D）。検証用ビルドだけ
#endif
    return execAndStop(app);
}

} // namespace

void QmlApp::prepare()
{
    // VideoEngine とシーングラフのコンテキストでテクスチャを共有するために必須
    QCoreApplication::setAttribute(Qt::AA_ShareOpenGLContexts);
    applyVsyncPolicy();
    QSurfaceFormat::setDefaultFormat(defaultSurfaceFormat());

    // Windows の Qt 6 は既定で D3D11 なので OpenGL を明示する（Qt Quick は GL で描く。自前の表示でも同じ）
    QQuickWindow::setGraphicsApi(QSGRendererInterface::OpenGL);

    // 従来の経路の描画スレッド（threaded render loop）。自前の表示では使わない（GUI スレッドが描く）。
    //   以前は GUI スレッドで描いていた（basic）。vsync オンのウィンドウ表示では swap が前のコマが画面に出るまで止まることがあり、
    //   その間 GUI スレッドのコマの受け取り・upload・デコードへの返事も止まって 54〜56fps に張り付いていた
    if (qEnvironmentVariableIsEmpty("QSG_RENDER_LOOP"))
        qputenv("QSG_RENDER_LOOP", "threaded");

    // 表示まわりの環境（環境ごとの挙動の違いを追うため）
    qDebug().noquote() << QString("[env] Qt %1、表示 %2、垂直同期 %3、swap interval %4、表示のペース %5")
                          .arg(QString::fromLatin1(qVersion()))
                          .arg(usePresentHost() ? QStringLiteral("自前の DXGI スワップチェーン（PresentHost）")
                                                : QString("Qt の窓（render loop %1）").arg(QString::fromLocal8Bit(qgetenv("QSG_RENDER_LOOP"))))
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
                              QObject::tr("OpenGL / CUDA の初期化に失敗しました。\n"
                                          "Widgets 版（引数なし）で起動してください。"));
        return 1;
    }
    registerQmlTypes();

    // player より後に宣言する（QML を先に破棄し、その後に engine を破棄する）
    // OS のタイトルバーを消してヘッダーをタイトルバーにする
    WindowChrome chrome;

    if (usePresentHost()) {
        PresentHost host;
        host.setTitle(QStringLiteral("CUDA Master VideoViewer"));
        host.setMinimumSize(QSize(1200, 600));   // 操作行（ジャンプ・再生ボタン・速度など）が重ならない幅
        host.resize(1440, 900);
        QString err;
        if (host.initialize(&err))
            return runWithPresentHost(app, player, chrome, host);
        qWarning().noquote() << "[present] 自前の表示を作れないので、従来の Qt の窓で出す:" << err;
    }
    return runWithQtWindow(app, player, chrome);
}
