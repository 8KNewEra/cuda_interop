import QtQuick
import QtQuick.Controls
import ".."

// 小さなセグメント切り替え [ A | B | C ]
//   options = [{text, value, tip}]、value = 選択中。押すと picked(v)。tip（省ける）はマウスを載せたときの説明
Rectangle {
    id: root
    property var options: []
    property var value
    property bool mono: false
    property bool fit: false      // 幅を文字の長さに合わせて分ける（長い名前があるとき）。false なら等分
    signal picked(var v)

    implicitHeight: 30
    radius: 7
    color: Theme.panel2
    border.color: Theme.border
    opacity: enabled ? 1.0 : 0.45

    FontMetrics { id: fm; font.family: root.mono ? Theme.mono : Theme.font; font.pixelSize: root.mono ? 11 : 12 }
    readonly property real textSum: options.reduce((s, o) => s + fm.advanceWidth(o.text), 0)

    Row {
        anchors.fill: parent
        anchors.margins: 2
        Repeater {
            model: root.options
            delegate: AbstractButton {
                id: seg
                required property var modelData
                readonly property bool on: root.value == modelData.value
                width: root.fit ? fm.advanceWidth(modelData.text) + Math.max(0, parent.width - root.textSum) / Math.max(1, root.options.length)
                                : parent.width / Math.max(1, root.options.length)
                height: parent.height
                hoverEnabled: true
                focusPolicy: Qt.NoFocus
                onClicked: root.picked(modelData.value)
                ToolTip.visible: hovered && !!modelData.tip
                ToolTip.delay: 400
                ToolTip.text: modelData.tip || ""
                background: Rectangle { radius: 5; color: seg.on ? Theme.selected : (seg.hovered ? Theme.hover : "transparent") }
                contentItem: Text {
                    text: seg.modelData.text
                    horizontalAlignment: Text.AlignHCenter
                    verticalAlignment: Text.AlignVCenter
                    elide: Text.ElideRight
                    color: seg.on ? "#FFFFFF" : Theme.muted2
                    font.family: root.mono ? Theme.mono : Theme.font
                    font.pixelSize: root.mono ? 11 : 12
                }
            }
        }
    }
}
