import QtQuick
import QtQuick.Controls
import CudaViewer

// 従来の Qt の窓（CUDA_VIEWER_PRESENT=qt のとき、または自前の表示を初期化できなかったとき）
//   中身は MainView.qml。既定の自前の表示（PresentHost）では、この ApplicationWindow は使わない
ApplicationWindow {
    id: appWin
    width: 1440
    height: 900
    minimumWidth: 1200      // 操作行（ジャンプ・再生ボタン・速度など）が重ならない幅
    minimumHeight: 600
    visible: true
    title: "CUDA Master VideoViewer"
    color: Theme.bg
    font.family: Theme.font

    MainView {
        anchors.fill: parent
        hostWindow: appWin
    }
}
