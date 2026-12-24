import QtQuick
import QtQuick.Controls
import ".."

// 透明な所の背景の切り替え（透明度のある画像を開いているときだけ出す。ControlPanel）
//   市松模様は画面だけ。画像保存は PNG / TIFF なら透明のまま、JPEG / BMP と動画の書き出しは黒。
//   黒・白は画像保存・書き出しにも入る
ChipButton {
    id: root
    readonly property var names: ["なし", "黒", "白", "市松"]
    visible: player.hasAlpha
    text: "背景: " + names[player.alphaBackground]
    tip: "透明な部分の背景"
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
                model: [{ v: 3, t: "市松模様（PNG・TIFF は透明のまま保存）" }, { v: 1, t: "黒" }, { v: 2, t: "白" }, { v: 0, t: "透明度を無視" }]
                delegate: AbstractButton {
                    id: item
                    required property var modelData
                    readonly property bool sel: player.alphaBackground === modelData.v
                    width: 290; height: 32
                    hoverEnabled: true
                    focusPolicy: Qt.NoFocus
                    onClicked: { player.alphaBackground = modelData.v; pop.close() }
                    background: Rectangle { radius: 6; color: item.sel ? Theme.selected : (item.hovered ? Theme.hover : "transparent") }
                    contentItem: Text {
                        text: item.modelData.t
                        leftPadding: 10
                        verticalAlignment: Text.AlignVCenter
                        color: item.sel ? Theme.accent : Theme.text
                        font.family: Theme.font; font.pixelSize: 13
                    }
                }
            }
        }
    }
}
