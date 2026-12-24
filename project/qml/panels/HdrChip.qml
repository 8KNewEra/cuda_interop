import QtQuick
import QtQuick.Controls
import ".."

// HDR 素材の表示モードの切り替え（PQ / HLG の動画を開いているときだけ出す。ControlPanel）。docs/RENDER_CORE.md 1.5
//   v は HdrDisplayMode（__global__.h）。モニターの HDR がオフの間は、どれを選んでも SDR で表示する
//   画像保存・書き出し・ヒストグラム・スポイトは、どれを選んでも SDR に圧縮した値
ChipButton {
    id: root
    visible: player.hdrSource
    readonly property string maxText: player.hdrMaxNit > 0 ? player.hdrMaxNit + " nit" : "明るさ"
    readonly property string offNote: "このモニターは HDR がオフか、非対応です（SDR で表示します）"
    text: "HDR: " + (!player.hdrMonitor || player.hdrMode === 0 ? "SDR で表示" : player.hdrMode === 1 ? "そのまま" : "モニターに合わせる")
    tip: !player.hdrMonitor ? offNote : "HDR の動画の表示のしかた"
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
                model: [{ v: 2, t: "モニターに合わせる（標準）", d: player.hdrMonitor ? "明るい所だけをなだらかに縮めて、モニターの最大（" + root.maxText + "）に収める" : root.offNote },
                        { v: 1, t: "そのまま", d: player.hdrMonitor ? "素材の明るさのまま出す（モニターの最大を超える所は白くつぶれる）" : root.offNote },
                        { v: 0, t: "SDR で表示", d: "明るい所を圧縮して、普通の画面の明るさに収める" }]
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
