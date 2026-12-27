import QtQuick
import QtQuick.Controls
import ".."

// 向き（回転・反転）。押すと一覧が出る。開いたときはファイルに書かれた向き（スマホの縦の動画・写真）になっている
//   見た目と画像保存だけが変わる。動画の書き出しは絵をそのまま書き、再生するときに回す印を付ける（EncodePanel）
ChipButton {
    id: root
    visible: (player.fileOpen || player.opening) && !player.vrOn
    implicitWidth: 40
    paths: ["M20 12a8 8 0 1 1-2.6-5.9", "M20.5 3v4.5H16"]
    checkedLook: player.turnedByUser
    tip: "回転・反転"
    onClicked: pop.opened ? pop.close() : pop.open()

    Popup {
        id: pop
        y: -height - 8
        x: (parent.width - width) / 2
        padding: 6
        margins: 8      // 窓の外へはみ出さない
        background: Rectangle { radius: 10; color: Theme.panel2; border.color: Theme.border }
        contentItem: Column {
            spacing: 2
            Repeater {
                // 続けて押せるように、選んでも閉じない（向きを戻すときだけ閉じる）
                model: [{ op: "right", t: "右へ 90° 回転", key: "R" }, { op: "left", t: "左へ 90° 回転", key: "Shift+R" },
                        { op: "mirrorH", t: "左右反転", key: "H" }, { op: "mirrorV", t: "上下反転", key: "V" },
                        { op: "reset", t: "開いたときの向きに戻す", key: "" }]
                delegate: AbstractButton {
                    id: item
                    required property var modelData
                    width: 230; height: 32
                    enabled: modelData.op !== "reset" || player.turnedByUser
                    opacity: enabled ? 1.0 : 0.4
                    hoverEnabled: true
                    focusPolicy: Qt.NoFocus
                    onClicked: { player.turnView(modelData.op); if (modelData.op === "reset") pop.close() }
                    background: Rectangle { radius: 6; color: item.down ? Theme.selected : (item.hovered ? Theme.hover : "transparent") }
                    contentItem: Item {
                        Text {
                            x: 10; anchors.verticalCenter: parent.verticalCenter
                            text: item.modelData.t
                            color: Theme.text; font.family: Theme.font; font.pixelSize: 13
                        }
                        Text {
                            anchors.right: parent.right; anchors.rightMargin: 10; anchors.verticalCenter: parent.verticalCenter
                            text: item.modelData.key
                            color: Theme.muted; font.family: Theme.mono; font.pixelSize: 11
                        }
                    }
                }
            }
        }
    }
}
