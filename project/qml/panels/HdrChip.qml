import QtQuick
import QtQuick.Controls
import ".."

// HDR 素材の表示の切り替え（PQ / HLG の動画を開いているときだけ出す。ControlPanel）
//   画像保存・書き出し・ヒストグラム・スポイトは、どちらを選んでも SDR に圧縮した値
ChipButton {
    id: root
    visible: player.hdrSource
    text: "HDR: " + (player.hdrMode === 1 && player.hdrMonitor ? "そのまま" : "SDR で表示")
    tip: !player.hdrMonitor ? "Windows の HDR がオフなので SDR で表示しています" : "HDR の動画の表示のしかた"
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
                model: [{ v: 0, t: "SDR で表示", d: "明るい所を圧縮して、普通の画面の明るさに収める" },
                        { v: 1, t: "そのまま", d: player.hdrMonitor
                              ? "素材の明るさのまま出す" + (player.hdrMaxNit > 0 ? "（モニターの最大 " + player.hdrMaxNit + " nit を超える所は白くつぶれる）" : "")
                              : "Windows の HDR をオンにすると使えます（それまでは SDR で表示）" }]
                delegate: AbstractButton {
                    id: item
                    required property var modelData
                    readonly property bool sel: player.hdrMode === modelData.v
                    width: 430; height: 48
                    hoverEnabled: true
                    focusPolicy: Qt.NoFocus
                    onClicked: { player.hdrMode = modelData.v; pop.close() }
                    background: Rectangle { radius: 6; color: item.sel ? Theme.selected : (item.hovered ? Theme.hover : "transparent") }
                    contentItem: Column {
                        leftPadding: 10
                        topPadding: 4
                        spacing: 2
                        Text { text: item.modelData.t; color: item.sel ? Theme.accent : Theme.text; font.family: Theme.font; font.pixelSize: 13 }
                        Text { text: item.modelData.d; color: Theme.muted; font.family: Theme.font; font.pixelSize: 11 }
                    }
                }
            }
        }
    }
}
