import QtQuick
import QtQuick.Layouts
import ".."

// 「モニター」タブの中身: 開いている素材を画面にどう出すか（FilterPanel。docs/RENDER_CORE.md 1.5・1.6）
//   並び: 素材の種類・色の範囲（いつも）、表示・モニターの最大・明るさの基準（HDR 素材）、画面のガンマ（SDR で出しているとき）
//   動かすとすぐ映像に効く。表示の切り替えは D キーでもできる（MainView）
ColumnLayout {
    id: root
    spacing: 14
    readonly property int maxNit: player.hdrMaxManual ? player.hdrMaxSet : player.hdrMaxNit
    readonly property bool hdrOut: player.hdrSource && player.hdrMonitor && player.hdrMode !== 0   // HDR で出している

    component Note: Text {
        Layout.fillWidth: true
        wrapMode: Text.WordWrap
        color: Theme.muted2; font.family: Theme.font; font.pixelSize: 11
        lineHeight: 1.25
    }
    component Head: Text { color: Theme.muted; font.family: Theme.font; font.pixelSize: 12 }

    Note {
        visible: player.dolbyOnly > 0
        color: Theme.warn
        text: "Dolby Vision（プロファイル " + player.dolbyOnly + "）専用の動画です。対応していないので、色が正しく出ません。"
    }

    // ---- 素材の種類（いつも。選ぶと下の項目が入れ替わるので、ボタンが動かないよう一番上に置く）----
    ColumnLayout {
        Layout.fillWidth: true
        spacing: 6
        Head { text: "素材の種類" }
        Segmented {
            Layout.fillWidth: true
            enabled: player.sourceHighBit
            options: [{ text: "自動", value: 0 }, { text: "SDR", value: 1 }, { text: "PQ", value: 2 }, { text: "HLG", value: 3 }]
            value: player.sourceKind
            onPicked: (v) => player.sourceKind = v
        }
        Note {
            text: !player.sourceHighBit ? "8bit の素材なので選べません（HDR は 10bit 以上）。"
                : player.sourceKind === 0 ? "ファイルに書いてあるとおり（" + player.sourceTag + "）に読みます。色が灰色っぽい・明るすぎるときは、書いてある種類が違うかもしれません。"
                : "ファイルの記載（" + player.sourceTag + "）を使わず、選んだ種類として読みます。保存・エンコードにも効きます。別のファイルを開くと自動に戻ります。"
            color: player.sourceKind !== 0 ? Theme.warn : Theme.muted2
        }
    }

    // ---- 色の範囲（いつも。8bit でも選べる）----
    ColumnLayout {
        Layout.fillWidth: true
        spacing: 6
        Head { text: "素材の色の範囲" }
        Segmented {
            Layout.fillWidth: true
            enabled: player.sourcePrimTag !== ""
            options: [{ text: "自動", value: 0 }, { text: "BT.709", value: 1 }, { text: "P3", value: 2 }, { text: "BT.2020", value: 3 }]
            value: player.sourcePrim
            onPicked: (v) => player.sourcePrim = v
        }
        Note {
            text: player.sourcePrim !== 0 ? (player.sourcePrimTag === "記載なし" ? "" : "ファイルの記載（" + player.sourcePrimTag + "）を使わず、") + "選んだ範囲として読みます。"
                  + (player.hdrSource ? "保存・エンコードにも効きます。" : "エンコードでは、この範囲をファイルに書きます。") + "別のファイルを開くと自動に戻ります。"
                : player.sourcePrimTag === "記載なし" ? "ファイルに書いていないので、" + (player.hdrSource ? "BT.2020" : "BT.709（普通の色）") + "とみなします。色が薄い・濃すぎるときに選びます。"
                : "ファイルに書いてあるとおり" + (player.sourcePrimTag !== "" ? "（" + player.sourcePrimTag + "）" : "") + "に読みます。色が薄い・濃すぎるときに選びます。"
            color: player.sourcePrim !== 0 ? Theme.warn : Theme.muted2
        }
    }

    // ---- SDR 素材 ----
    Note {
        visible: !player.hdrSource
        font.pixelSize: 12
        color: Theme.muted2
        text: player.wideSdr !== "" ? "色の範囲が広い SDR（" + player.wideSdr + "）です。"
                                      + (player.hdrMonitor ? "モニターの HDR がオンなので、広い色のまま出しています。" : "画面には BT.709 に直して出します。")
                                      + "画像保存とエンコードの色の値は変えません。"
                                    : "SDR の動画・画像です。そのままの色で出しています。"
    }

    // ---- HDR 素材 ----
    ColumnLayout {
        visible: player.hdrSource
        Layout.fillWidth: true
        spacing: 6
        Head { text: "表示（D キーで切り替え）" }
        Repeater {
            model: [{ v: 2, t: "モニターに合わせる", d: "明るい所だけをなだらかに縮めて、モニターの最大" + (root.maxNit > 0 ? "（" + root.maxNit + " nit）" : "") + "に収める" },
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
        visible: root.hdrOut && player.hdrMode === 2
        Layout.fillWidth: true
        spacing: 6
        Head { text: "モニターの最大の明るさ" }
        Segmented {
            Layout.fillWidth: true
            options: [{ text: "自動" + (player.hdrMaxNit > 0 ? "（" + player.hdrMaxNit + " nit）" : ""), value: false }, { text: "手動", value: true }]
            value: player.hdrMaxManual
            onPicked: (v) => player.hdrMaxManual = v
        }
        MiniSlider {
            visible: player.hdrMaxManual
            Layout.fillWidth: true
            labelWidth: 40
            fieldWidth: 78
            label: "最大"
            unit: "nit"
            from: 100; to: 4000; defaultValue: player.hdrMaxNit > 0 ? player.hdrMaxNit : 1000
            value: player.hdrMaxSet
            onMoved: (v) => player.hdrMaxSet = v
        }
        Note {
            text: player.hdrMaxManual ? "モニターの説明書の値などに合わせます。ダブルクリックで Windows の値に戻ります。"
                                      : "Windows が伝える値を使います。明るい所がつぶれる・暗すぎるときは、手動で合わせます。"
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
            text: (player.hdrPeakScene ? "今の場面の最大の明るさを測り、それに合わせて縮めます。暗い場面が必要以上に抑えられません。"
                                      : "動画に書かれた最大の明るさで、いつも同じように縮めます。場面で明るさの出方が変わりません。")
                  + "SDR での保存・エンコードにも効きます（HDR のままのエンコードは変わりません）。"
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

    // ---- 明るい所の縮め方・はみ出す色 ----
    ColumnLayout {
        visible: player.hdrSource
        Layout.fillWidth: true
        spacing: 6
        Head { text: "明るい所の縮め方" }
        Segmented {
            Layout.fillWidth: true
            options: [{ text: "BT.2390", value: 0 }, { text: "Spline", value: 1 }]
            value: player.hdrCurve
            onPicked: (v) => player.hdrCurve = v
        }
        Note {
            text: (player.hdrCurve === 0 ? "放送の資料にある標準の縮め方です。中間の明るさを保ちます。"
                                         : "中間の上のほうから少しずつ縮めます。そこは少し暗くなりますが、明るい所の階調が残ります。")
                  + "SDR での保存・エンコードにも効きます。"
        }
    }
    ColumnLayout {
        visible: player.hdrSource || (player.wideSdr !== "" && !player.hdrMonitor)
        Layout.fillWidth: true
        spacing: 6
        Head { text: "BT.709 からはみ出す色" }
        Segmented {
            Layout.fillWidth: true
            options: [{ text: "色合いを保つ", value: true }, { text: "切る", value: false }]
            value: player.gamutSoft
            onPicked: (v) => player.gamutSoft = v
        }
        Note {
            text: (player.gamutSoft ? "色合いを保って、出せる一番濃い色まで薄めます。" : "赤・緑・青を別々に切ります。濃く見えますが、色合いと明るさがずれます。")
                  + (root.hdrOut ? "HDR で表示中の画面には効かず、SDR での保存・エンコードに効きます。"
                     : player.hdrSource ? "SDR での保存・エンコードにも効きます。" : "画面だけに効きます。")
        }
    }

    // ---- SDR で出しているとき ----
    ColumnLayout {
        visible: !root.hdrOut
        Layout.fillWidth: true
        spacing: 6
        Head { text: "画面のガンマ" }
        Segmented {
            Layout.fillWidth: true
            options: [{ text: "そのまま", value: 0 }, { text: "2.2", value: 22 }, { text: "2.4", value: 24 }]
            value: player.screenGamma
            onPicked: (v) => player.screenGamma = v
        }
        Note {
            text: (player.screenGamma === 0 ? "変えずに出します。"
                 : player.screenGamma === 22 ? (player.hdrMonitor ? "普通の SDR モニターの見え方に合わせます。Windows の HDR で浮いて見える暗い所が締まります。"
                                                                  : "普通の SDR モニターの見え方です。このモニターでは「そのまま」と同じです。")
                 : "暗い部屋で見る映像の基準です。中間の明るさが少し暗くなります。") + "画面だけに効き、保存・エンコードには入りません。"
        }
    }
}
