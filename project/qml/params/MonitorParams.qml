import QtQuick
import QtQuick.Layouts
import ".."

// 「モニター」タブの中身: 開いている素材を画面にどう出すか（FilterPanel。docs/RENDER_CORE.md 1.5・1.6）
//   HDR 素材（PQ / HLG）のときだけ項目を出す。SDR 素材は今は設定が無いので、どう出しているかだけを書く
//   動かすとすぐ映像に効く。表示の切り替えは D キーでもできる（MainView）
ColumnLayout {
    id: root
    spacing: 14

    component Note: Text {
        Layout.fillWidth: true
        wrapMode: Text.WordWrap
        color: Theme.muted2; font.family: Theme.font; font.pixelSize: 11
        lineHeight: 1.25
    }
    component Head: Text { color: Theme.muted; font.family: Theme.font; font.pixelSize: 12 }

    // ---- SDR 素材 ----
    Note {
        visible: !player.hdrSource
        font.pixelSize: 12
        color: player.wideSdr !== "" ? Theme.warn : Theme.muted2
        text: player.wideSdr !== "" ? "この動画は色の範囲が広い SDR（" + player.wideSdr + "）です。画面では普通の色（BT.709）として出すので、色が少し薄く見えます。"
                                    : "SDR の動画・画像です。そのままの色で出しています。設定する項目はありません。"
    }

    // ---- HDR 素材 ----
    ColumnLayout {
        visible: player.hdrSource
        Layout.fillWidth: true
        spacing: 6
        Head { text: "表示（D キーで切り替え）" }
        Repeater {
            model: [{ v: 2, t: "モニターに合わせる", d: "明るい所だけをなだらかに縮めて、モニターの最大" + (player.hdrMaxNit > 0 ? "（" + player.hdrMaxNit + " nit）" : "") + "に収める" },
                    { v: 1, t: "そのまま",           d: "素材の明るさのまま出す。モニターの最大を超える所は白くつぶれる" },
                    { v: 0, t: "SDR で表示",         d: "明るい所を縮めて、普通の画面の明るさに収める" }]
            delegate: Rectangle {
                id: mode
                required property var modelData
                readonly property bool sel: player.hdrMode === modelData.v
                Layout.fillWidth: true
                implicitHeight: modeCol.implicitHeight + 16
                radius: 8
                color: sel ? Theme.selected : (modeArea.containsMouse ? Theme.hover : Theme.panel2)
                border.color: sel ? Theme.accent : Theme.border
                opacity: enabled ? 1.0 : 0.45
                ColumnLayout {
                    id: modeCol
                    x: 10; y: 8
                    width: parent.width - 20
                    spacing: 2
                    Text { text: mode.modelData.t; color: mode.sel ? Theme.accent : Theme.text; font.family: Theme.font; font.pixelSize: 13 }
                    Note { text: mode.modelData.d }
                }
                MouseArea { id: modeArea; anchors.fill: parent; hoverEnabled: true; onClicked: player.hdrMode = mode.modelData.v }
            }
        }
        Note {
            visible: !player.hdrMonitor
            color: Theme.warn
            text: "このモニターは HDR がオフか、非対応です。どれを選んでも SDR で表示します。"
        }
    }

    ColumnLayout {
        visible: player.hdrSource
        Layout.fillWidth: true
        spacing: 6
        Head { text: "明るさの基準" }
        Segmented {
            Layout.fillWidth: true
            options: [{ text: "場面ごと", value: true }, { text: "動画全体", value: false }]
            value: player.hdrPeakScene
            onPicked: (v) => player.hdrPeakScene = v
        }
        Note {
            text: player.hdrPeakScene ? "今の場面の最大の明るさを測り、それに合わせて縮めます。暗い場面が必要以上に抑えられません。"
                                      : "動画に書かれた最大の明るさで、いつも同じように縮めます。場面で明るさの出方が変わりません。"
        }
        Note {
            text: "動画全体 " + player.hdrMovieNit + " nit" + (player.hdrSceneNit > 203 ? "　·　今の場面 " + player.hdrSceneNit + " nit"
                                                                  : player.hdrSceneNit > 0 ? "　·　今の場面 203 nit 以下" : "")   // 基準の下限（SDR の白）
            color: Theme.text2
        }
        MiniSlider {
            visible: player.hdrPeakScene
            Layout.fillWidth: true
            Layout.topMargin: 4
            labelWidth: 84
            fieldWidth: 62
            label: "暗くなる時間"
            unit: "秒"
            decimals: 1
            from: 1; to: 50; defaultValue: 5
            value: player.hdrPeakDown10
            onMoved: (v) => player.hdrPeakDown10 = v
        }
        Note {
            visible: player.hdrPeakScene
            text: "同じ場面の中で暗くなったとき、基準を下げるのにかける時間です。明るさがふらついて見えるなら長くします。場面が切り替わったときは、すぐ合わせます。"
        }
        Note {
            visible: player.hdrMode === 1 && player.hdrMonitor
            text: "「そのまま」では画面を縮めないので、この設定は SDR での保存・書き出しなどにだけ効きます。"
        }
    }
}
