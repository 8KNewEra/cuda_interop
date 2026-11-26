#include "src/main/mainwindow.h"
#include "src/main/__global__.h"
#include "src/qmlui/qmlapp.h"
#include "src/main/driverprofile.h"

#include <QApplication>
#include <QLocale>
#include <QTranslator>
#include <QStyleFactory>
#include <QDebug>
#include <cstring>
#include <QFile>
#include <QMutex>
#include <QThread>
#include <QDateTime>

// ---- 診断: ログをファイルへ（CUDA_VIEWER_LOG_FILE=<パス>）----
//   Qt Creator の出力は長いと省略されるので、Qt のログ（QT_LOGGING_RULES の qt.scenegraph.renderloop など）を丸ごと残すため。
//   各行の先頭は mono_now_ns の ms（CSV の t_ms の起点は「表示のログ」の行に出る t0）とスレッド。コンソールへも従来どおり出す
namespace {
QFile*           g_logFile = nullptr;
QMutex           g_logMutex;
QtMessageHandler g_prevHandler = nullptr;
void fileMessageHandler(QtMsgType type, const QMessageLogContext& ctx, const QString& msg)
{
    {
        QMutexLocker lock(&g_logMutex);
        if (g_logFile) {
            const QByteArray line = QString::asprintf("%.3f [%p] ", mono_now_ns() / 1e6, (void*)QThread::currentThreadId()).toUtf8()
                                  + (ctx.category && std::strcmp(ctx.category, "default") != 0 ? QByteArray(ctx.category) + ": " : QByteArray())
                                  + msg.toUtf8() + '\n';
            g_logFile->write(line);
            if (type != QtDebugMsg) g_logFile->flush();
        }
    }
    if (g_prevHandler) g_prevHandler(type, ctx, msg);
}
void installFileLog()
{
    const QString path = qEnvironmentVariable("CUDA_VIEWER_LOG_FILE").trimmed();
    if (path.isEmpty()) return;
    g_logFile = new QFile(path);
    if (!g_logFile->open(QIODevice::WriteOnly | QIODevice::Truncate)) { delete g_logFile; g_logFile = nullptr; return; }
    g_prevHandler = qInstallMessageHandler(fileMessageHandler);
    qDebug().noquote() << "[main] ログをファイルへ:" << path << QDateTime::currentDateTime().toString(Qt::ISODateWithMs);
}
void closeFileLog()
{
    QMutexLocker lock(&g_logMutex);
    if (g_logFile) { g_logFile->flush(); g_logFile->close(); delete g_logFile; g_logFile = nullptr; }
}
}


std::vector<GPUInfo> g_GPUInfo;
AppSettings g_AppSettings{};
int g_openglDeviceID=0;

// --qml で Qt Quick 版 UI、引数なしなら従来の Widgets 版
//   環境変数 CUDA_VIEWER_UI=qml でも切り替えられる（Qt Creator の実行設定用）
static bool useQmlUi(int argc, char *argv[])
{
    for (int i = 1; i < argc; i++) {
        if (std::strcmp(argv[i], "--qml") == 0) return true;
        if (std::strcmp(argv[i], "--widgets") == 0) return false;
    }
    return qgetenv("CUDA_VIEWER_UI").toLower() == "qml";
}

int main(int argc, char *argv[])
{
    // 管理者の権限で起動された子（起動時の最適化の書き込み）・インストーラーから: 画面を出さずに書いて終わる
    if (DriverProfile::isApplyCommand(argc, argv)) {
        QCoreApplication app(argc, argv);
        return DriverProfile::applyFromCommandLine();
    }

    installFileLog();
    const bool qmlUi = useQmlUi(argc, argv);
    if (qmlUi)
        QmlApp::prepare();   // QApplication を作る前
    g_AppSettings.gui_reads_packed_tiles = qmlUi;   // Widgets 版（GLWidget）は詰めたタイルを読めない

    QApplication app(argc, argv);

    qRegisterMetaType<QByteArray>();
    qRegisterMetaType<QByteArray>("QByteArray");
    app.setStyle(QStyleFactory::create("Fusion"));

    QTranslator translator;
    const QStringList uiLanguages = QLocale::system().uiLanguages();
    for (const QString &locale : uiLanguages) {
        const QString baseName = "realtime_render_" + QLocale(locale).name();
        if (translator.load(":/i18n/" + baseName)) {
            app.installTranslator(&translator);
            break;
        }
    }

    // 性能にかかわる NVIDIA ドライバの設定（このアプリのプロファイル）を確かめ、違えば最適化を勧める。
    //   書き込んだら反映のため終了する（ドライバは起動時に設定を読む）
    if (DriverProfile::offerOptimization()) {
        closeFileLog();
        return 0;
    }

    if (qmlUi) {
        const int rc = QmlApp::run(app);
        closeFileLog();
        return rc;
    }

    MainWindow w;
    w.show();
    return app.exec();
}
