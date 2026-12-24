import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import ".."

// 警告・エラーの知らせ（player.alertRequested。MainView が順に出す）
//   level: "warning"（橙）/ "error"（赤）。OK・Enter で closed、Esc は cancelText があれば canceled（無ければ closed）
//   確かめるとき（書き出し中に閉じる）は okText / cancelText を入れる（「はい」/「いいえ」）
Item {
    id: root
    property string level: "warning"
    property string title: ""
    property string text: ""
    property string okText: "OK"
    property string cancelText: ""   // 空ならボタンを出さない
    signal closed()
    signal canceled()

    readonly property color tone: level === "error" ? Theme.danger : Theme.warn

    Keys.onEscapePressed: root.cancelText !== "" ? root.canceled() : root.closed()
    Keys.onReturnPressed: root.closed()
    Keys.onEnterPressed:  root.closed()

    // ---- 暗幕（後ろは触れない）----
    Rectangle {
        anchors.fill: parent
        color: Qt.rgba(0, 0, 0, 0.6)
        MouseArea {
            anchors.fill: parent
            acceptedButtons: Qt.AllButtons
            onWheel: (w) => w.accepted = true
        }
    }

    // ---- 本体 ----
    Rectangle {
        anchors.centerIn: parent
        width: Math.min(parent.width - 48, 520)
        height: col.implicitHeight
        radius: 14
        color: Theme.bg
        border.color: Theme.border
        clip: true

        // 左端の色の帯（警告 / エラー）
        Rectangle { width: 3; height: parent.height; color: root.tone }

        ColumnLayout {
            id: col
            anchors.left: parent.left
            anchors.right: parent.right
            spacing: 0

            RowLayout {
                Layout.fillWidth: true
                Layout.margins: 24
                Layout.bottomMargin: 0
                spacing: 14

                Rectangle {
                    Layout.alignment: Qt.AlignTop
                    implicitWidth: 40; implicitHeight: 40
                    radius: 20
                    color: Qt.rgba(root.tone.r, root.tone.g, root.tone.b, 0.14)
                    Icon {
                        anchors.centerIn: parent
                        size: 22
                        color: root.tone
                        paths: root.level === "error"
                               ? ["M12 3a9 9 0 1 0 0 18a9 9 0 1 0 0-18z", "M15 9l-6 6", "M9 9l6 6"]
                               : ["M10.3 3.9L1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z", "M12 9v4", "M12 17h.01"]
                    }
                }

                ColumnLayout {
                    Layout.fillWidth: true
                    spacing: 10
                    Text {
                        Layout.fillWidth: true
                        Layout.topMargin: 8
                        text: root.title
                        color: Theme.text
                        font.family: Theme.font; font.pixelSize: 17; font.bold: true
                        wrapMode: Text.Wrap
                    }
                    Text {
                        Layout.fillWidth: true
                        text: root.text
                        color: Theme.text2
                        font.family: Theme.font; font.pixelSize: 14
                        lineHeight: 1.3
                        wrapMode: Text.Wrap
                    }
                }
            }

            RowLayout {
                Layout.fillWidth: true
                Layout.margins: 24
                Layout.topMargin: 22
                Item { Layout.fillWidth: true }
                AbstractButton {
                    id: cancel
                    visible: root.cancelText !== ""
                    text: root.cancelText
                    implicitHeight: 40
                    implicitWidth: 112
                    hoverEnabled: true
                    focusPolicy: Qt.NoFocus
                    background: Rectangle {
                        radius: 10
                        color: cancel.hovered ? Theme.hover : Theme.panel2
                        border.color: Theme.border
                    }
                    contentItem: Text {
                        text: cancel.text
                        horizontalAlignment: Text.AlignHCenter
                        verticalAlignment: Text.AlignVCenter
                        color: Theme.text
                        font.family: Theme.font; font.pixelSize: 14
                    }
                    onClicked: root.canceled()
                }
                AbstractButton {
                    id: ok
                    text: root.okText
                    implicitHeight: 40
                    implicitWidth: 112
                    hoverEnabled: true
                    focusPolicy: Qt.NoFocus
                    background: Rectangle {
                        radius: 10
                        color: ok.hovered ? Qt.lighter(Theme.accent, 1.08) : Theme.accent
                    }
                    contentItem: Text {
                        text: ok.text
                        horizontalAlignment: Text.AlignHCenter
                        verticalAlignment: Text.AlignVCenter
                        color: Theme.accentInk
                        font.family: Theme.font; font.pixelSize: 14; font.bold: true
                    }
                    onClicked: root.closed()
                }
            }
        }
    }
}
