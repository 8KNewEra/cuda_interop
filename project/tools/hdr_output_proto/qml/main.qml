import QtQuick
import Proto 1.0

// 映像の代わりの絵の上に、本体と同じように UI を重ねる
//   UI の色は普通の SDR の色のまま（#ffffff = UI の白）。HDR のための書き分けは無い
Item {
    id: root

    ChartItem {
        objectName: "chart"
        anchors.fill: parent
    }

    // 色見本の名札（下側。自動の確かめは名札の無い上側を読む）
    Repeater {
        model: proto.patches
        Item {
            x: modelData.x * root.width
            y: modelData.y * root.height
            width: modelData.w * root.width
            height: modelData.h * root.height
            Tag { text: modelData.label; anchors.horizontalCenter: parent.horizontalCenter; anchors.bottom: parent.bottom; anchors.bottomMargin: 8 }
        }
    }

    // 階調（左 0 → 右 2000 nit）の目盛り
    Repeater {
        model: proto.ticks
        Item {
            x: modelData.x * root.width
            y: root.height * 0.40
            height: root.height * 0.14
            Rectangle { width: 1; height: parent.height; color: "#80000000" }
            Tag { text: modelData.label; x: 3; anchors.bottom: parent.bottom; anchors.bottomMargin: 6 }
        }
    }

    // 本体の操作パネルと同じ半透明の板を、とても明るい映像の上に置く（文字が読めるかを見る）
    Rectangle {
        x: root.width * 0.76
        y: root.height * 0.40 + 14
        width: root.width * 0.22
        height: 36
        radius: 8
        color: "#b0101418"
        Text { anchors.centerIn: parent; text: "明るい映像の上の半透明パネル"; color: "#ffffff"; font.pixelSize: 14 }
    }

    // ---- 一様な灰色（映像 100 nit）の上の UI ----
    Row {
        id: samples
        x: 24
        y: root.height * 0.54 + 20
        spacing: 16
        Sample { objectName: "probeWhite"; color: "#ffffff"; caption: "UI の白" }
        Sample { objectName: "probeHalf";  color: "#80ffffff"; caption: "半透明の白" }
        Sample { objectName: "probeFlat";  color: "transparent"; caption: "映像 100 nit" }
    }

    // 動く物（重ねても映像が乱れないか、コマ落ちしないかを見る）
    Rectangle {
        y: root.height - 10
        width: 120
        height: 4
        radius: 2
        color: "#ffffff"
        NumberAnimation on x { from: 0; to: Math.max(1, root.width - 120); duration: 4000; loops: Animation.Infinite; paused: !proto.animating }
    }

    // 本体の操作パネルに似せた半透明の板
    Rectangle {
        x: 24
        anchors.top: samples.bottom
        anchors.topMargin: 36
        width: buttons.width + 32
        height: buttons.height + 28
        radius: 10
        color: "#b0101418"
        border.color: "#30ffffff"
        Row {
            id: buttons
            anchors.centerIn: parent
            spacing: 8
            Btn { text: proto.hdrOutput ? "SDR へ (H)" : "HDR へ (H)"; accent: true; onClicked: proto.toggleHdr() }
            Btn { text: "100 (1)"; onClicked: proto.setUiWhite(100) }
            Btn { text: "203 (2)"; onClicked: proto.setUiWhite(203) }
            Btn { text: "300 (3)"; onClicked: proto.setUiWhite(300) }
            Btn { text: "Windows (0)"; onClicked: proto.setUiWhite(0) }
        }
    }

    Rectangle {
        anchors.right: parent.right
        anchors.rightMargin: 24
        y: root.height * 0.54 + 20
        width: Math.min(460, root.width * 0.45)
        height: info.height + 28
        radius: 10
        color: "#b0101418"
        border.color: "#30ffffff"
        Column {
            id: info
            x: 16
            y: 14
            width: parent.width - 32
            spacing: 10
            Text { text: proto.infoText; color: "#ffffff"; font.pixelSize: 15; lineHeight: 1.25; width: parent.width; wrapMode: Text.Wrap }
            Btn { text: "自動の確かめ (C)"; onClicked: proto.runCheck() }
            Text { visible: text !== ""; text: proto.resultText; color: "#8fd0ff"; font.pixelSize: 13; width: parent.width; wrapMode: Text.WrapAnywhere }
            Text { text: "↑↓ UI の白を 10 nit ずつ   A 動きを止める   F11 全画面   Esc 終了"; color: "#a8b0b8"; font.pixelSize: 12; width: parent.width; wrapMode: Text.Wrap }
        }
    }

    component Tag: Rectangle {
        property alias text: t.text
        width: t.width + 10
        height: t.height + 4
        radius: 3
        color: "#202428"
        Text { id: t; anchors.centerIn: parent; color: "#ffffff"; font.pixelSize: 13 }
    }

    component Sample: Rectangle {
        property alias caption: cap.text
        width: 110
        height: 70
        border.width: 1
        border.color: "#60000000"
        Tag { id: cap; anchors.top: parent.bottom; anchors.topMargin: 4; anchors.horizontalCenter: parent.horizontalCenter }
    }

    component Btn: Rectangle {
        property alias text: b.text
        property bool accent: false
        signal clicked()
        width: b.width + 24
        height: 32
        radius: 6
        color: m.pressed ? "#60ffffff" : accent ? "#2f7fd6" : "#28ffffff"
        Text { id: b; anchors.centerIn: parent; color: "#ffffff"; font.pixelSize: 14 }
        MouseArea { id: m; anchors.fill: parent; onClicked: parent.clicked() }
    }
}
