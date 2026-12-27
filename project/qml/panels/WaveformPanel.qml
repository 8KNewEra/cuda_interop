import QtQuick
import QtQuick.Layouts
import CudaViewer
import ".."

// 波形モニター。線は WaveformItem が表のコマの画像を貼る、目盛りと横線はここで描く
//   横 = 画面の左右の位置、縦 = 明るさ（SDR は %、HDR は nit）
Rectangle {
    id: root
    width: 360
    implicitHeight: col.implicitHeight + 28
    radius: Theme.radius
    color: Theme.overlay
    border.color: Theme.border

    ColumnLayout {
        id: col
        anchors.fill: parent
        anchors.margins: 14
        anchors.leftMargin: 16
        anchors.rightMargin: 16
        spacing: 8

        RowLayout {
            Layout.fillWidth: true
            spacing: 8
            Text { text: "波形"; color: Theme.text; font.family: Theme.font; font.pixelSize: 13; font.bold: true }
            Text { text: player.hdrSource ? "nit" : "%"; color: Theme.muted2; font.family: Theme.mono; font.pixelSize: 12 }
            Item { Layout.fillWidth: true }
            Segmented {
                Layout.preferredWidth: 180
                implicitHeight: 26
                options: [{ text: "輝度", value: 0, tip: "輝度の波形" }, { text: "RGB", value: 1, tip: "R・G・B を重ねて表示" },
                          { text: "パレード", value: 2, tip: "R・G・B を横に並べて表示" }]
                value: player.waveMode
                onPicked: (v) => player.waveMode = v
            }
        }

        Item {
            id: plotArea
            Layout.fillWidth: true
            readonly property int tickPx: Math.max(11, Math.min(13, Math.round(root.width / 42)))
            readonly property int gutter: tickPx * 3 + 8
            Layout.preferredHeight: Math.round((width - gutter) / 1.7) + tickPx

            Rectangle {
                id: plotBg
                x: plotArea.gutter
                y: Math.round(plotArea.tickPx / 2)
                width: parent.width - plotArea.gutter
                height: parent.height - plotArea.tickPx
                radius: 6
                color: Theme.bg
                border.color: Theme.border
            }
            // 線のまわりに少し余白を取る（0% と 100% の線が枠に隠れない）
            Item {
                id: plot
                x: plotBg.x + 2; y: plotBg.y + 4
                width: plotBg.width - 4
                height: plotBg.height - 8

                Repeater {
                    model: player.waveTicks
                    delegate: Item {
                        required property var modelData
                        y: Math.round(plot.height * (1 - modelData.pos))
                        width: plot.width
                        Rectangle { width: parent.width; height: 1; color: "#FFFFFF"; opacity: 0.14 }
                        Text {
                            x: -plotArea.gutter - 2
                            width: plotArea.gutter - 6
                            horizontalAlignment: Text.AlignRight
                            y: -implicitHeight / 2
                            text: parent.modelData.text
                            color: Theme.muted2; font.family: Theme.mono; font.pixelSize: plotArea.tickPx
                        }
                    }
                }
                WaveformItem { anchors.fill: parent }
                Repeater {   // パレードの R / G / B の境目
                    model: player.waveMode === 2 ? 2 : 0
                    delegate: Rectangle { required property int index; x: Math.round(plot.width * (index + 1) / 3); width: 1; height: plot.height; color: "#FFFFFF"; opacity: 0.2 }
                }
            }
        }
    }
}
