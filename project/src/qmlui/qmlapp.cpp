#include "src/qmlui/qmlapp.h"
#include "src/main/renderdebug.h"
#include "src/qmlui/player/playercontroller.h"
#include "src/qmlui/engine/videoengine.h"
#include "src/qmlui/engine/videoitem.h"
#include "src/qmlui/diag/sparklineitem.h"
#include "src/qmlui/engine/waveformitem.h"
#include "src/qmlui/present/vblankclock.h"
#include "src/qmlui/present/windowchrome.h"
#include "src/qmlui/settings/encodecontroller.h"
#include "src/qmlui/settings/screenshotsettings.h"
#include "src/qmlui/settings/decodesettings.h"
#include "src/qmlui/diag/displayprobe.h"
#include "src/qmlui/present/presenthost.h"
#include "src/qmlui/hmd/hmdlibrary.h"
#include "src/qmlui/hmd/hmdoutput.h"
#include "src/videoprocess/audio_route.h"
#include "src/qmlui/diag/guistallwatch.h"
#include "src/main/__global__.h"

#include <QApplication>
#include <QClipboard>
#include <QMessageBox>
#include <QQmlEngine>
#include <QQmlComponent>
#include <QQmlContext>
#include <QQuickItem>
#include <QQuickWindow>
#include <QQuickStyle>
#include "src/main/openrequest.h"
#include "src/main/startupfile.h"
#include <QAbstractNativeEventFilter>
#include <QCoreApplication>
#include <QDebug>
#include <QFileInfo>
#include <QUrl>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dwmapi.h>
#pragma comment(lib, "dwmapi.lib")

namespace {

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
    qmlRegisterType<WaveformItem>("CudaViewer", 1, 0, "WaveformItem");
    qmlRegisterType<SparklineItem>("CudaViewer", 1, 0, "SparklineItem");   // qml/controls/Sparkline.qml の中身
}

// QML から見える C++ の窓口（context property）
void exposeToQml(QQmlContext* ctx, PlayerController& player, WindowChrome& chrome, HmdOutput& hmd, AudioRoute& audio, HmdLibrary& library)
{
    ctx->setContextProperty("hmd", &hmd);
    ctx->setContextProperty("audioRoute", &audio);
    ctx->setContextProperty("hmdLibrary", &library);
    ctx->setContextProperty("player", &player);
    ctx->setContextProperty("chrome", &chrome);
    ctx->setContextProperty("encoder", player.encoder());
    ctx->setContextProperty("shotSettings", player.screenshotSettings());
    ctx->setContextProperty("decodeSettings", player.decodeSettings());
}

// HMD のボタンと操作パネル → player、player の状態 → 操作パネル、HMD に映している間の音の出力先
void connectHmd(HmdOutput& hmd, PlayerController& player, AudioRoute& audio, HmdLibrary& library)
{
    QObject::connect(&hmd, &HmdOutput::playPause, &player, [&player] { if (player.controlsEnabled() && !player.encoding()) player.togglePlay(); });
    QObject::connect(&hmd, &HmdOutput::seek, &player, &PlayerController::seekBy);
    QObject::connect(&hmd, &HmdOutput::seekTo, &player, &PlayerController::seekTo);
    QObject::connect(&hmd, &HmdOutput::openNeighbor, &player, &PlayerController::openNeighbor);
    QObject::connect(&hmd, &HmdOutput::setVolume, &player, &PlayerController::setVolume);
    QObject::connect(&hmd, &HmdOutput::setSpeed, &player, &PlayerController::setSpeed);
    QObject::connect(&hmd, &HmdOutput::setVrProj, &player, &PlayerController::setVrProj);
    QObject::connect(&hmd, &HmdOutput::setVrStereo, &player, &PlayerController::setVrStereo);
    QObject::connect(&hmd, &HmdOutput::nextAudio, &audio, &AudioRoute::nextHmdOutput);
    QObject::connect(&hmd, &HmdOutput::failed, &player, [&player](const QString& text) {
        emit player.alertRequested(QStringLiteral("warning"), QObject::tr("HMD に表示できません"), text);
    });
    QObject::connect(&hmd, &HmdOutput::changed, &audio, [&hmd, &audio] { audio.setHmdOn(hmd.showing()); });

    // ファイル一覧
    QObject::connect(&hmd, &HmdOutput::openFiles, &library, &HmdLibrary::open);
    QObject::connect(&hmd, &HmdOutput::setFileTab, &library, &HmdLibrary::setTab);
    QObject::connect(&hmd, &HmdOutput::turnFilePage, &library, &HmdLibrary::turnPage);
    QObject::connect(&hmd, &HmdOutput::pickFile, &library, &HmdLibrary::pick);
    QObject::connect(&library, &HmdLibrary::filesChanged, &hmd, &HmdOutput::setFiles);
    QObject::connect(&library, &HmdLibrary::fileChosen, &player, &PlayerController::requestOpen);
    QObject::connect(&player, &PlayerController::stateChanged, &library, [&player, &library] {   // 開けたら「最近」に入れる
        if (player.fileOpen() && player.controlsEnabled() && !player.stillImage() && !player.sequenceOpen())
            library.noteOpened(QString::fromStdString(DecodeInfoManager::getInstance().getSettings().Path));
    });

    auto show = [&hmd, &player, &audio] {
        if (!hmd.on() || (player.opening() && !player.fileOpen())) return;   // 開いている途中は、前の表示のまま
        HmdPlayer p;
        p.audio = audio.hmdOutputName();
        p.volume = player.volume();
        if (player.fileOpen()) {
            const DecodeInfo& info = DecodeInfoManager::getInstance().getSettings();
            p.name = QFileInfo(QString::fromStdString(info.Path)).fileName();
            p.seekable = player.controlsEnabled() && !player.stillImage() && !player.encoding();
            p.playing = player.playing();
            p.prev = !player.encoding() && !player.prevVideo().isEmpty();
            p.next = !player.encoding() && !player.nextVideo().isEmpty();
            p.frame = player.frameNo();
            p.first = player.rangeStart();
            p.last = player.rangeEnd();
            p.fps = info.fps;
            p.speed = player.speed();
            p.vrProj = player.vrProj();
            p.vrStereo = player.vrStereo();
            p.vrView = player.vrProjected();
        }
        hmd.setPlayer(p);
    };
    QObject::connect(&hmd, &HmdOutput::changed, &hmd, show);
    QObject::connect(&audio, &AudioRoute::changed, &hmd, show);
    for (auto signal : { &PlayerController::stateChanged, &PlayerController::frameChanged, &PlayerController::rangeChanged, &PlayerController::speedChanged,
                         &PlayerController::volumeChanged, &PlayerController::vrChanged })
        QObject::connect(&player, signal, &hmd, show);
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

// ほかの起動（エクスプローラーから開いたファイル）からの受け渡し（src/main/openrequest.h）。返事は 1 = 受けた
class OpenRequestFilter : public QAbstractNativeEventFilter
{
public:
    OpenRequestFilter(void* hwnd, PlayerController& player, HmdOutput& hmd) : hwnd_(hwnd), player_(player), hmd_(hmd) { QCoreApplication::instance()->installNativeEventFilter(this); }
    ~OpenRequestFilter() override { QCoreApplication::instance()->removeNativeEventFilter(this); }
    bool nativeEventFilter(const QByteArray& type, void* message, qintptr* result) override
    {
        std::wstring path;
        if (type != "windows_generic_MSG" || !readOpenRequest(message, hwnd_, path)) return false;
        bool ok;
        if (path == kOpenRequestHmd) {
            hmd_.show();
            ok = hmd_.on() || hmd_.busy();   // 終わりの途中なら、終わってから映す
        } else ok = player_.requestOpen(QString::fromStdWString(path));
        if (ok) bringToFront(hwnd_);
        *result = ok ? 1 : 0;
        return true;
    }
private:
    void* hwnd_;
    PlayerController& player_;
    HmdOutput& hmd_;
};

int execAndStop(QApplication& app)
{
    const int rc = app.exec();
    VblankClock::instance().stop();
    if (VideoEngine* eng = VideoEngine::instance()) eng->setPresentWindow(nullptr);
    return rc;
}

// ---- 自前の表示（PresentHost）。host.initialize が済んでいること ----
int runWithPresentHost(QApplication& app, PlayerController& player, WindowChrome& chrome, PresentHost& host,
                       const StartupArgs& args)
{
    QQuickWindow* qw = host.quickWindow();
    AudioRoute audio;
    HmdLibrary library;
    HmdOutput hmd(VideoEngine::instance());   // QML のエンジンより先に作る（後に消える）
    connectHmd(hmd, player, audio, library);
    QQmlEngine qml;
    qml.setIncubationController(qw->incubationController());
    QObject::connect(&qml, &QQmlEngine::quit, &app, &QCoreApplication::quit);
    exposeToQml(qml.rootContext(), player, chrome, hmd, audio, library);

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
    // 書き出し中に閉じる操作が来たら確認を出す（「はい」なら中断してファイルを閉じてから閉じる。docs/ENCODE_CORE.md 3）
    host.setCloseGuard([&player] { return player.allowWindowClose(); });
    QObject::connect(&player, &PlayerController::quitRequested, &host, [&host] { host.close(); }, Qt::QueuedConnection);
    // HDR 素材の表示モード → host、モニターの HDR の状態 → 画面
    auto applyHdrMode = [&host, &player] {
        host.setHdrMaxNit(player.hdrMaxManual() ? player.hdrMaxSet() : 0);
        host.setHdrMode(player.hdrMode());
        host.setSdrExpand(player.sdrExpand() ? player.sdrExpandLevel() : 0);
    };
    auto applyHdrState = [&host, &player] { player.setHdrMonitor(host.hdrState().hdrOn, qRound(host.hdrState().maxNit)); };
    QObject::connect(&player, &PlayerController::hdrChanged, &host, applyHdrMode);
    QObject::connect(&host, &PresentHost::hdrStateChanged, &player, applyHdrState);
    applyHdrMode();
    applyHdrState();
    player.setDisplayBits(host.displayBits());
    RENDER_LOG << "[main] 表示の色深度:" << host.displayBits() << "bit";

    host.show();
    void* const hwnd = reinterpret_cast<void*>(host.winId());
    OpenRequestFilter openRequests(hwnd, player, hmd);
    // 起動時に渡されたファイル（exec に入ってから開く）。ほかの起動から渡される分と同じ道で、先に入れる（最後に渡されたものが残る）
    if (!args.file.isEmpty()) player.requestOpen(args.file);
    if (args.hmd) {
        hmd.show();
        // SteamVR の一覧から起動したときは、HMD の側から終えたらアプリも終える（PC に残ると、気づかないまま GPU のメモリを使い続ける）。書き出しは続ける
        QObject::connect(&hmd, &HmdOutput::ended, &host, [&host, &player] { if (!player.encoding()) host.close(); }, Qt::QueuedConnection);
    }
    else if (!openRequestWindowExists()) hmd.restore();   // 窓が 2 つのとき、HMD を取り合わない（印を付ける前なので、自分は数えない）
    markOpenRequestWindow(hwnd);
    openRequestStartupDone();   // 同時に起動したほかのプロセスは、この窓へ渡せる
    const int rc = execAndStop(app);
    host.shutdown();
    delete root;   // QML のエンジンより先に
    return rc;
}

} // namespace

void QmlApp::prepare()
{
    applyVsyncPolicy();

    // Qt Quick は D3D11 で描く（PresentHost が swapchain のデバイスを渡す。engine の組のテクスチャもそのデバイスに作る）
    QQuickWindow::setGraphicsApi(QSGRendererInterface::Direct3D11);

    // 表示まわりの環境（環境ごとの挙動の違いを追うため）
    RENDER_LOG << QString("[env] Qt %1、表示 %2、垂直同期 %3、swap interval %4、表示のペース %5")
                          .arg(QString::fromLatin1(qVersion()))
                          .arg(QStringLiteral("自前の DXGI スワップチェーン（PresentHost）"))
                          .arg(g_vsync_text)
                          .arg(g_vsync_swap_interval)
                          .arg(g_vsync_paced ? "使う" : "使わない（届いたらすぐ描く。HMD で見ている間は使う）");

    // カスタマイズ可能なスタイル（Windows スタイルは背景差し替えを嫌う）
    QQuickStyle::setStyle("Basic");
}

int QmlApp::run(QApplication& app, const StartupArgs& args)
{
    // ほかのアプリのコピーやスクリーンショットのたびに、入力欄（TextInput）が 1 つずつクリップボードの中身を読みに行き、
    //   画面が 70〜90 ms 止まる（2027-01-02。render_stalls.txt の q_canPasteChanged）。知らせを止める。貼り付けはそのとき読むので動く
    if (QClipboard* cb = QGuiApplication::clipboard()) cb->blockSignals(true);

    PlayerController player;
    if (!player.initialize()) {
        QMessageBox::critical(nullptr, QObject::tr("初期化エラー"),
                              QObject::tr("CUDA の初期化に失敗しました。NVIDIA のドライバを確認してください。"));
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
    return runWithPresentHost(app, player, chrome, host, args);
}
