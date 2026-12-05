// d3d11_proto: 移行の 0 段階の試作（NVDEC → CUDA → D3D11 の表示の形を、本体を変えずに確かめる）
//   確かめること（README.md）
//     1. Qt Quick を D3D11 の RHI で、自前のフリップ型スワップチェーン（待ち行列 1 枚・待機ハンドル）へ描けるか
//     2. CUDA で全解像度（既定 16K）の元画像を画面の大きさへ縮小し、QML の映像として出すまでの時間
//     3. CUDA と D3D11 の順番: map / unmap（--mode map）と共有フェンス（--mode fence）の比べ
#include "protooptions.h"
#include "protowindow.h"
#include "videotex.h"

#include <QGuiApplication>
#include <QQuickWindow>
#include <QSGRendererInterface>
#include <QtQml/qqml.h>
#include <QDebug>
#include <cstdio>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

int main(int argc, char* argv[])
{
    SetConsoleOutputCP(CP_UTF8);
    // Qt Quick は D3D11 で描く（QQuickWindow を作る前に決める）
    QQuickWindow::setGraphicsApi(QSGRendererInterface::Direct3D11);
    QGuiApplication app(argc, argv);

    ProtoOptions opt;
    QString err;
    if (!ProtoOptions::parse(app.arguments(), opt, &err)) {
        std::fprintf(stderr, "%s\n%s\n", err.toUtf8().constData(), ProtoOptions::usage().toUtf8().constData());
        return 2;
    }

    qmlRegisterType<VideoTex>("Proto", 1, 0, "VideoTex");

    ProtoWindow w(opt);
    if (opt.fullscreen) w.showFullScreen();
    else w.show();
    if (!w.start(&err)) {
        std::fprintf(stderr, "[proto] start failed: %s\n", err.toUtf8().constData());
        return 1;
    }
    return app.exec();
}
