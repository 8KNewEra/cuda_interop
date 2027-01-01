#ifndef QMLAPP_H
#define QMLAPP_H

// ==============================================================
// QmlApp（Qt Quick 版 UI の起動）
//
//   責任: Qt Quick 版を起動して終わるまで回すこと（main.cpp から呼ぶ）。
//     ・prepare: QApplication を作る前の設定（vsync の方針・グラフィックス API（D3D11）・スタイル）
//     ・run    : PlayerController を作り、QML を読み、表示の窓につないで exec
//   表示の窓は自前の表示 PresentHost（presenthost.h）。中身は qml/MainView.qml。作れなければ理由を出して終わる
//   （以前あった Qt の窓（Main.qml の ApplicationWindow・描画スレッド）の経路は削除した）
// ==============================================================

class QApplication;
struct StartupArgs;   // src/main/startupfile.h

namespace QmlApp {
void prepare();
int  run(QApplication& app, const StartupArgs& args);   // args: 窓が出たらすること
}

#endif // QMLAPP_H
