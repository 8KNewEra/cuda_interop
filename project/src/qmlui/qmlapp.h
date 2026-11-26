#ifndef QMLAPP_H
#define QMLAPP_H

// ==============================================================
// QmlApp（Qt Quick 版 UI の起動）
//
//   責任: Qt Quick 版を起動して終わるまで回すこと（main.cpp から呼ぶ）。
//     ・prepare: QApplication を作る前の設定（GL の既定フォーマット・vsync の方針・グラフィックス API・スタイル）
//     ・run    : PlayerController を作り、QML を読み、表示の窓につないで exec
//   表示の窓は 2 通り:
//     ・自前の表示（既定）: PresentHost（presenthost.h）
//     ・従来の Qt の窓（CUDA_VIEWER_PRESENT=qt、または自前の表示を作れなかったとき）: Main.qml の ApplicationWindow
//   どちらも中身は qml/MainView.qml。engine への知らせ（sync・描画の前後）は同じ関数（connectEngineHooks）
// ==============================================================

class QApplication;

namespace QmlApp {
void prepare();
int  run(QApplication& app);
}

#endif // QMLAPP_H
