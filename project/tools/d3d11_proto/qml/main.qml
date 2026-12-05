// 試作の画面: 映像（CUDA が書いた D3D11 のテクスチャ）の上に、動く目印と数値を重ねる
//   目印が毎コマなめらかに動けば、Qt Quick の描画が毎 vblank 進んでいる
import QtQuick
import Proto 1.0

Item {
    id: root
    property string statsText: ""

    Rectangle {
        anchors.fill: parent
        color: "#101014"
    }

    VideoTex {
        objectName: "video"
        anchors.fill: parent
    }

    // 横に往復する白い棒（コマ落ちがあると止まって見える）
    Rectangle {
        property real phase: 0   // 0 → 1 → 0（窓の幅が変わっても端から端まで動く）
        width: 12
        height: 80
        y: 24
        x: phase * Math.max(0, root.width - width)
        color: "white"
        SequentialAnimation on phase {
            loops: Animation.Infinite
            NumberAnimation { from: 0; to: 1; duration: 2000 }
            NumberAnimation { from: 1; to: 0; duration: 2000 }
        }
    }

    // 回る四角（半透明。映像の上へ重ねる合成の確認）
    Rectangle {
        width: 120
        height: 120
        radius: 12
        x: 40
        y: root.height - height - 40
        color: "#4040c0ff"
        border.color: "#80c0ff"
        border.width: 2
        RotationAnimation on rotation {
            from: 0; to: 360; duration: 3000
            loops: Animation.Infinite
        }
    }

    Rectangle {
        anchors.right: parent.right
        anchors.top: parent.top
        anchors.margins: 16
        width: stats.implicitWidth + 24
        height: stats.implicitHeight + 16
        radius: 6
        color: "#b0000000"
        Text {
            id: stats
            x: 12
            y: 8
            text: root.statsText
            color: "white"
            font.family: "Consolas"
            font.pixelSize: 14
        }
    }
}
