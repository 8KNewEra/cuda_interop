// hdr_output_proto: HDR 出力の試作（本体を変えずに確かめる）
//   確かめること（README.md）
//     1. HDR の映像と Qt Quick の UI を同じ画面に重ねて、両方が正しい明るさで出るか
//     2. HDR 出力と SDR 出力を切り替えても、UI の見た目が変わらないか
#include "protowindow.h"
#include "chartitem.h"

#include <QDebug>
#include <QGuiApplication>
#include <QQuickWindow>
#include <QSGRendererInterface>
#include <QtQml/qqml.h>

int main(int argc, char* argv[])
{
    QQuickWindow::setGraphicsApi(QSGRendererInterface::Direct3D11);
    QGuiApplication app(argc, argv);
    qmlRegisterType<ChartItem>("Proto", 1, 0, "ChartItem");

    ProtoWindow w;
    w.show();
    QString err;
    if (!w.start(&err)) {
        qCritical().noquote() << "[proto] start failed:" << err;
        MessageBoxW(nullptr, reinterpret_cast<const wchar_t*>(err.utf16()), L"hdr_output_proto", MB_ICONERROR);
        return 1;
    }
    return app.exec();
}
