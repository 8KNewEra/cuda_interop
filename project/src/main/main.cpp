#include "src/main/startupfile.h"
#include "src/main/openrequest.h"
#include "src/main/__global__.h"
#include "src/qmlui/qmlapp.h"
#include "src/main/driverprofile.h"
#include "src/main/ffmpeglog.h"

#include <QApplication>
#include <QStyleFactory>
#include <QDebug>
#include <cstring>
#include <QFile>
#include <QMutex>
#include <QThread>
#include <QDateTime>

// ---- 診断: ログをファイルへ（CUDA_VIEWER_LOG_FILE=<パス>）----
//   Qt Creator の出力は長いと省略されるので、Qt のログ（QT_LOGGING_RULES の qt.scenegraph.renderloop など）を丸ごと残すため。
//   各行の先頭は mono_now_ns の ms（RENDER_DEBUG の CSV の時刻と同じ値）とスレッド。コンソールへも従来どおり出す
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
            g_logFile->flush();   // 毎行。固まって強制終了されたとき、直前までの行（qDebug も）を残すため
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

int main(int argc, char *argv[])
{
    // 管理者の権限で起動された子（起動時の最適化の書き込み）・インストーラーから: 画面を出さずに書いて終わる
    if (DriverProfile::isApplyCommand(argc, argv)) {
        QCoreApplication app(argc, argv);
        return DriverProfile::applyFromCommandLine();
    }

    const StartupArgs args = takeStartupArgs();   // ログ・設定より先（作業フォルダを移す）
    // もう動いている窓があれば、そこで開いてもらって終わる（ログのファイルを作り直すより前に）
    if (args.hmd) {
        if (sendOpenRequest(kOpenRequestHmd)) {
            if (!args.file.isEmpty()) sendOpenRequest(args.file.toStdWString());
            return 0;
        }
    } else if (!args.file.isEmpty() && sendOpenRequest(args.file.toStdWString())) return 0;
    installFileLog();
    FfmpegLog::install();   // FFmpeg のログも Qt のログへ（同じ内容はファイルごとに 1 回）
    QmlApp::prepare();   // QApplication を作る前（vsync の方針・グラフィックス API・スタイル）

    QApplication app(argc, argv);

    qRegisterMetaType<QByteArray>();
    qRegisterMetaType<QByteArray>("QByteArray");
    app.setStyle(QStyleFactory::create("Fusion"));

    // 性能にかかわる NVIDIA ドライバの設定（このアプリのプロファイル）を確かめ、違えば最適化を勧める。
    //   書き込んだら反映のため終了する（ドライバは起動時に設定を読む）
    if (DriverProfile::offerOptimization()) {
        openRequestStartupDone();
        closeFileLog();
        return 0;
    }

    const int rc = QmlApp::run(app, args);
    closeFileLog();
    return rc;
}
