import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import ".."

// スポイト（映像の上にマウスを置くと、その画素の座標と値を表示）
ColumnLayout {
    id: root
    readonly property var p: player.filterParams
    spacing: 10

    RowLayout {
        Layout.fillWidth: true
        spacing: 8
        Text { text: "表示"; Layout.preferredWidth: 44; color: enabled ? Theme.muted : Theme.faint; font.family: Theme.font; font.pixelSize: 12 }
        Segmented {
            Layout.fillWidth: true
            options: [{ text: "補正後", value: 0, tip: "画像処理を適用した値" }, { text: "補正前", value: 1, tip: "デコード直後の値" }, { text: "両方", value: 2, tip: "補正前後の値を並べて表示" }]
            value: root.p.eyedropperMode
            onPicked: (v) => player.setFilterParam("eyedropperMode", v)
        }
    }
}
