import QtQuick
import QtQuick.Controls
import ".."

// EXR のレイヤーの切り替え（Blender のマルチレイヤーなど、2 つ以上入っている画像を開いているときだけ出す。ControlPanel）
//   選ぶと今のコマのまま開き直す。深度・法線などは、見える明るさに直して出す（値の範囲は画像情報の Layer）
ChipButton {
    id: root
    readonly property var layers: player.imageLayers
    readonly property string current: {
        for (const l of layers) if (l.value === player.imageLayer) return l.text
        return ""
    }
    readonly property bool shown: layers.length > 1
    visible: shown
    text: "レイヤー: " + fm.elidedText
    tip: current
    onClicked: pop.opened ? pop.close() : pop.open()
    // 選ぶと一覧が作り直されて、押した行も消えるので、行の中では続きをしない
    function pick(v) { pop.close(); player.setImageLayer(v) }

    TextMetrics { id: fm; font.family: Theme.font; font.pixelSize: 13; elide: Text.ElideMiddle; elideWidth: 92; text: root.current.replace(/（[^）]*）$/, "") }

    Popup {
        id: pop
        y: -height - 8
        x: (parent.width - width) / 2
        padding: 6
        margins: 8      // 窓の外へはみ出さない
        background: Rectangle { radius: 10; color: Theme.panel2; border.color: Theme.border }
        contentItem: ListView {
            id: list
            implicitWidth: 300
            implicitHeight: Math.min(contentHeight, 352)
            clip: true
            boundsBehavior: Flickable.StopAtBounds
            ScrollBar.vertical: ScrollBar { policy: list.contentHeight > list.height ? ScrollBar.AlwaysOn : ScrollBar.AlwaysOff }
            model: pop.visible ? root.layers : []
            delegate: AbstractButton {
                id: item
                required property var modelData
                readonly property bool sel: player.imageLayer === modelData.value
                width: list.width; height: 32
                hoverEnabled: true
                focusPolicy: Qt.NoFocus
                onClicked: root.pick(modelData.value)
                background: Rectangle { radius: 6; color: item.sel ? Theme.selected : (item.hovered ? Theme.hover : "transparent") }
                contentItem: Text {
                    text: item.modelData.text
                    leftPadding: 10
                    rightPadding: 14
                    verticalAlignment: Text.AlignVCenter
                    elide: Text.ElideMiddle
                    color: item.sel ? Theme.accent : Theme.text
                    font.family: Theme.font; font.pixelSize: 13
                }
            }
        }
    }
}
