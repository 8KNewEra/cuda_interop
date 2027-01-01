import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import ".."

// 「モニター」タブの中身: 開いている素材を画面にどう出すか（FilterPanel。docs/RENDER_CORE.md 1.5〜1.9）
//   1 項目 = 名前と今の値の 1 行 ＋ ボタン。説明は常には出さず、マウスを載せたときのツールチップにする。
//   常に出すのは、今の状態（値）と、知らないと困ること（Dolby Vision・モニターの HDR がオフ）だけ
//   並び: 素材の読み方（いつも。選ぶと下の項目が入れ替わるので、ボタンが動かないよう一番上）→ 画面への出し方（関係のあるものだけ）
//   動かすとすぐ映像に効く。表示の切り替えは D キーでもできる（MainView）
ColumnLayout {
    id: root
    spacing: 12
    readonly property bool hdrOut: player.hdrSource && player.hdrMonitor && player.hdrMode !== 0   // HDR で出している
    readonly property bool expand: !player.hdrSource && player.hdrMonitor && player.sdrExpand          // HDR 化している
    readonly property bool wide: player.wideSdr !== ""
    readonly property int  maxNit: player.hdrMaxManual ? player.hdrMaxSet : player.hdrMaxNit   // 合わせる先のモニターの最大

    // 1 項目。status = 右に出す今の値、warn = 手で変えている（値を警告色に）、tip = 名前に載せたときの説明
    component Choice: ColumnLayout {
        id: item
        property string title
        property string status: ""
        property bool   warn: false
        property string tip: ""
        property alias  options: seg.options
        property alias  value: seg.value
        property alias  fit: seg.fit
        property bool   pickable: true
        signal picked(var v)
        Layout.fillWidth: true
        spacing: 5
        RowLayout {
            Layout.fillWidth: true
            HoverHandler { id: titleHover }
            ToolTip.visible: titleHover.hovered && item.tip !== ""
            ToolTip.delay: 400
            ToolTip.text: item.tip
            Text { text: item.title; color: Theme.muted; font.family: Theme.font; font.pixelSize: 12 }
            Text {
                Layout.fillWidth: true
                horizontalAlignment: Text.AlignRight
                elide: Text.ElideRight
                text: item.status
                color: item.warn ? Theme.warn : Theme.faint; font.family: Theme.font; font.pixelSize: 11
            }
        }
        Segmented { id: seg; Layout.fillWidth: true; enabled: item.pickable; onPicked: (v) => item.picked(v) }
    }
    component Warn: Text {
        Layout.fillWidth: true
        wrapMode: Text.WordWrap
        color: Theme.warn; font.family: Theme.font; font.pixelSize: 11
        lineHeight: 1.2
    }

    readonly property bool log: player.sourceKind === 4 && player.sourceCanBeHdr   // Log として読んでいる

    // ---- 素材の読み方 ----
    Warn { visible: player.dolbyOnly > 0; text: "Dolby Vision " + player.dolbyOnly + " は未対応のため、正しい色で表示できません" }
    Choice {
        title: "素材の種類"
        status: player.sourceTag === "" ? "" : player.sourceCanBeHdr ? "ファイルの記載: " + player.sourceTag : "SDR のみ"
        warn: player.sourceKind !== 0
        tip: "伝達特性（SDR / PQ / HLG / Log）の指定\n保存・エンコードにも適用。ファイルごとに自動へリセット"
        pickable: player.sourceCanBeHdr
        options: [{ text: "自動", value: 0, tip: "ファイルのメタデータに従う" }, { text: "SDR", value: 1, tip: "SDR として再生" },
                  { text: "PQ", value: 2, tip: "PQ（HDR10）として再生" }, { text: "HLG", value: 3, tip: "HLG として再生" },
                  { text: "Log", value: 4, tip: "カメラの Log 素材として再生" }]
        value: player.sourceKind
        onPicked: (v) => player.sourceKind = v
    }
    ColumnLayout {
        visible: root.log
        Layout.fillWidth: true
        spacing: 5
        Text { text: "Log の形式"; color: Theme.muted; font.family: Theme.font; font.pixelSize: 12 }
        Select {
            Layout.fillWidth: true
            implicitHeight: 30
            options: player.logFormats
            value: player.logFormat
            onPicked: (v) => player.logFormat = v
        }
    }
    MiniSlider {
        visible: root.log
        Layout.fillWidth: true
        labelWidth: 40
        fieldWidth: 78
        label: "露出"
        unit: "段"
        decimals: 1
        from: -40; to: 40; defaultValue: 0
        value: player.logStops10
        onMoved: (v) => player.logStops10 = v
        tip: "撮影時の露出の補正。ダブルクリックで 0"
    }
    RowLayout {
        visible: root.log
        Layout.fillWidth: true
        spacing: 8
        Choice {
            title: "LUT"
            status: player.logLutName
            tip: "カメラの Log 用の 3D LUT（.cube）"
            options: [{ text: "オフ", value: false, tip: "LUT を使わず、標準の変換で表示" }, { text: "オン", value: true, tip: "LUT で変換" }]
            value: player.logLut
            onPicked: (v) => player.logLut = v
        }
        ChipButton { Layout.alignment: Qt.AlignBottom; implicitHeight: 30; text: "開く…"; onClicked: player.pickLogLut() }
    }
    Choice {
        visible: root.log && player.logLut
        title: "LUT の出力"
        tip: "LUT が出力する信号の種類"
        options: [{ text: "SDR", value: 1, tip: "Rec.709 向けの LUT" }, { text: "PQ", value: 2, tip: "Rec.2100 PQ 向けの LUT" },
                  { text: "HLG", value: 3, tip: "Rec.2100 HLG 向けの LUT" }]
        value: player.logLutOut
        onPicked: (v) => player.logLutOut = v
    }
    Choice {
        visible: root.log && player.logLut
        title: "LUT のレンジ"
        tip: "LUT の入出力 0〜1 に対応する 10bit の範囲\n黒が浮く・つぶれるときに切り替え"
        options: [{ text: "ビデオ", value: false, tip: "64〜940（一般的な LUT）" }, { text: "フル", value: true, tip: "0〜1023" }]
        value: player.logLutFull
        onPicked: (v) => player.logLutFull = v
    }
    RowLayout {
        visible: root.log
        Layout.fillWidth: true
        Text { Layout.fillWidth: true; text: "次のファイルにも使う"; color: Theme.muted; font.family: Theme.font; font.pixelSize: 12 }
        ToggleSwitch { checked: player.logKeep; onToggled: player.logKeep = checked }
    }
    Choice {
        visible: !root.log
        title: "色域"
        status: player.sourcePrimTag !== "" ? "ファイルの記載: " + (player.sourcePrimTag === "記載なし" ? "なし" : player.sourcePrimTag) : ""
        warn: player.sourcePrim !== 0
        tip: "色域の指定\nエンコードにも適用。ファイルごとに自動へリセット"
        pickable: player.sourcePrimTag !== ""
        options: [{ text: "自動", value: 0, tip: "ファイルのメタデータに従う" }, { text: "BT.709", value: 1, tip: "SDR 映像の標準色域" },
                  { text: "P3", value: 2, tip: "Display P3" }, { text: "BT.2020", value: 3, tip: "HDR 映像の標準色域" }]
        value: player.sourcePrim
        onPicked: (v) => player.sourcePrim = v
    }
    readonly property int vrOther: player.vrOthers[0].value   // これ以上は「その他」の中
    Choice {
        title: "VR"
        status: player.vrProjFrom
        warn: player.vrProj !== 0
        tip: "VR 映像の展開表示\nドラッグで向き、ホイールで画角、ダブルクリックで正面"
        options: [{ text: "自動", value: 0, tip: "ファイルの記載とファイル名から判定" }, { text: "オフ", value: 1, tip: "展開せず元の画像を表示" },
                  { text: "360°", value: 2, tip: "360° の正距円筒として展開" }, { text: "180°", value: 3, tip: "180° の正距円筒として展開" },
                  { text: "その他", value: root.vrOther, tip: "魚眼・キューブマップ・EAC" }]
        value: Math.min(player.vrProj, root.vrOther)
        onPicked: (v) => { if (v !== root.vrOther || player.vrProj < v) player.vrProj = v }   // もう「その他」なら、中の選択を変えない
    }
    Select {
        visible: player.vrProj >= root.vrOther
        Layout.fillWidth: true
        Layout.topMargin: -6
        implicitHeight: 30
        tip: "魚眼の角度は、円の直径が写す範囲"
        options: player.vrOthers
        value: player.vrProj
        onPicked: (v) => player.vrProj = v
    }
    Choice {
        title: "立体"
        status: player.vrStereoFrom
        warn: player.vrStereo !== 0
        tip: "左目用と右目用の絵の並び。片目だけを表示"
        options: [{ text: "自動", value: 0, tip: "ファイルの記載・ファイル名・縦横比から判定" }, { text: "なし", value: 1, tip: "立体ではない映像" },
                  { text: "左右", value: 2, tip: "左右に並んだ映像（サイドバイサイド）" }, { text: "上下", value: 3, tip: "上下に並んだ映像（トップアンドボトム）" }]
        value: player.vrStereo
        onPicked: (v) => player.vrStereo = v
    }
    Choice {
        visible: player.vrTwoEyes
        title: "表示する目"
        options: [{ text: "左目", value: 0 }, { text: "右目", value: 1 }]
        value: player.vrEye
        onPicked: (v) => player.vrEye = v
    }

    Rectangle { Layout.fillWidth: true; Layout.topMargin: 2; Layout.bottomMargin: 2; height: 1; color: Theme.border }

    // ---- 画面への出し方 ----
    Choice {
        visible: player.hdrSource
        title: "表示"
        status: "D キーで切り替え"
        tip: "HDR 映像の表示方法"
        fit: true
        options: [{ text: "モニターに合わせる", value: 2, tip: "モニターの最大輝度に合わせてトーンマッピング（推奨）" },
                  { text: "そのまま", value: 1, tip: "トーンマッピングなし。最大輝度を超える部分は白飛び" },
                  { text: "SDR で表示", value: 0, tip: "SDR に変換して表示" }]
        value: player.hdrMode
        onPicked: (v) => player.hdrMode = v
    }
    Warn { visible: player.hdrSource && !player.hdrMonitor; text: "モニターの HDR がオフのため、SDR で表示中" }

    Choice {
        visible: !player.hdrSource
        title: "HDR 化"
        status: player.hdrMonitor ? "D キーで切り替え" : "モニターの HDR がオフ"
        pickable: player.hdrMonitor
        tip: "SDR 映像の明るい部分をモニターの最大輝度まで拡張\n表示のみに適用"
        options: [{ text: "オフ", value: false, tip: "SDR のまま表示" }, { text: "オン", value: true, tip: "ハイライトを HDR の明るさで表示" }]
        value: player.sdrExpand && player.hdrMonitor
        onPicked: (v) => player.sdrExpand = v
    }
    MiniSlider {
        visible: root.expand
        Layout.fillWidth: true
        Layout.topMargin: -6
        labelWidth: 40
        fieldWidth: 78
        label: "強さ"
        unit: "%"
        from: 10; to: 100; defaultValue: 100
        value: player.sdrExpandLevel
        onMoved: (v) => player.sdrExpandLevel = v
    }

    readonly property bool fits: (root.hdrOut && player.hdrMode === 2) || root.expand   // モニターの最大輝度を使う
    Choice {
        visible: root.fits
        title: "モニターの最大輝度"
        status: root.maxNit > 0 ? root.maxNit + " nit" : ""
        warn: player.hdrMaxManual
        tip: root.expand ? "HDR 化の目標輝度" : "トーンマッピングの目標輝度"
        options: [{ text: "自動", value: false, tip: "Windows から取得した値を使用" }, { text: "手動", value: true, tip: "輝度を手動で指定" }]
        value: player.hdrMaxManual
        onPicked: (v) => player.hdrMaxManual = v
    }
    MiniSlider {
        visible: root.fits && player.hdrMaxManual
        Layout.fillWidth: true
        Layout.topMargin: -6
        labelWidth: 40
        fieldWidth: 78
        label: "最大"
        unit: "nit"
        from: 100; to: 4000; defaultValue: player.hdrMaxNit > 0 ? player.hdrMaxNit : 1000
        value: player.hdrMaxSet
        onMoved: (v) => player.hdrMaxSet = v
    }

    Choice {
        visible: player.hdrSource
        title: "ピーク輝度"
        status: (player.hdrSceneNit > 0 ? "現在のシーン " + (player.hdrSceneNit > 203 ? player.hdrSceneNit : "203 以下") + " / " : "") + "全体 " + player.hdrMovieNit + " nit"   // 203 = 基準の下限（SDR の白）
        tip: "トーンマッピングの基準にする最大輝度\nSDR での保存・エンコードにも適用"
        options: [{ text: "シーンごと", value: true, tip: "シーンの最大輝度をリアルタイムに検出" },
                  { text: "動画全体", value: false, tip: "動画全体の最大輝度で固定" }]
        value: player.hdrPeakScene
        onPicked: (v) => player.hdrPeakScene = v
    }
    MiniSlider {
        visible: player.hdrSource && player.hdrPeakScene
        Layout.fillWidth: true
        Layout.topMargin: -6
        labelWidth: 84
        fieldWidth: 62
        label: "追従時間"
        unit: "秒"
        decimals: 1
        from: 1; to: 50; defaultValue: 5
        value: player.hdrPeakDown10
        onMoved: (v) => player.hdrPeakDown10 = v
        tip: "暗いシーンへの追従時間。長いほど緩やかに変化"
    }

    Choice {
        visible: player.hdrSource
        title: "トーンマッピング"
        tip: "トーンマッピングの方式\nSDR での保存・エンコードにも適用"
        options: [{ text: "BT.2390", value: 0, tip: "標準。中間調の明るさを維持" }, { text: "Spline", value: 1, tip: "ハイライトの階調を重視。中間調はやや暗め" }]
        value: player.hdrCurve
        onPicked: (v) => player.hdrCurve = v
    }
    Choice {
        visible: player.hdrSource || (root.wide && !player.hdrMonitor)
        title: "色域外の色"
        status: root.hdrOut ? "SDR 出力時のみ" : ""
        tip: "BT.709 の色域外にある色の処理\n" + (player.hdrSource ? "SDR での表示・保存・エンコードに適用" : "表示のみに適用")
        options: [{ text: "色相を維持", value: true, tip: "色相を維持して彩度を下げる" }, { text: "クリップ", value: false, tip: "RGB を個別にクリップ。色相がずれる場合あり" }]
        value: player.gamutSoft
        onPicked: (v) => player.gamutSoft = v
    }
    Choice {
        visible: !root.hdrOut
        title: "画面のガンマ"
        tip: "SDR 表示時のガンマ。表示のみに適用"
        options: [{ text: "そのまま", value: 0, tip: "補正なし" },
                  { text: "2.2", value: 22, tip: "標準的な SDR モニター相当" },
                  { text: "2.4", value: 24, tip: "暗室での視聴向け" }]
        value: player.screenGamma
        onPicked: (v) => player.screenGamma = v
    }

    Rectangle { Layout.fillWidth: true; Layout.topMargin: 2; Layout.bottomMargin: 2; height: 1; color: Theme.border }

    // ---- HMD ----
    Choice {
        title: "HMD に表示"
        status: hmd.status
        tip: "SteamVR でつないだ HMD に表示（Ctrl + H）\nオンのまま終了すると、次の起動でもオン\nトリガー: 操作パネル、A / X: 再生 / 一時停止、B / Y: 正面を合わせる\nスティック 左右: 10 秒移動、上下: スクリーンの大きさ"
        pickable: !hmd.busy
        options: [{ text: "オフ", value: false }, { text: "オン", value: true, tip: "VR 映像は頭の向きに合わせて、普通の映像は正面のスクリーンに表示" }]
        value: hmd.on
        onPicked: (v) => hmd.on = v
    }
    RowLayout {
        Layout.fillWidth: true
        spacing: 12
        Text { text: "HMD の音"; color: Theme.muted; font.family: Theme.font; font.pixelSize: 12 }
        Select {
            Layout.fillWidth: true
            tip: "HMD に表示している間の音の出力先\nオフにすると Windows の既定に戻る"
            options: audioRoute.options
            value: audioRoute.hmdOutput
            onPicked: (v) => audioRoute.hmdOutput = v
        }
    }
    RowLayout {
        Layout.fillWidth: true
        spacing: 12
        Text { Layout.fillWidth: true; text: "レーザーを下げる角度"; color: Theme.muted; font.family: Theme.font; font.pixelSize: 12 }
        NumberSpin {
            from: 0; to: 60; stepSize: 5
            unit: "°"
            value: hmd.rayDown
            onMoved: (v) => hmd.rayDown = v
        }
    }
    RowLayout {
        Layout.fillWidth: true
        spacing: 12
        Text { Layout.fillWidth: true; text: "HMD の登録フォルダ"; color: Theme.muted; font.family: Theme.font; font.pixelSize: 12 }
        ChipButton { implicitHeight: 30; text: "追加…"; onClicked: hmdLibrary.addFolder() }
    }
    Repeater {
        model: hmdLibrary.folders
        RowLayout {
            id: folderRow
            required property string modelData
            required property int index
            Layout.fillWidth: true
            Layout.topMargin: -4
            spacing: 6
            Text {
                Layout.fillWidth: true
                text: folderRow.modelData
                elide: Text.ElideMiddle
                color: Theme.text2; font.family: Theme.font; font.pixelSize: 12
            }
            IconButton {
                implicitWidth: 28; implicitHeight: 28; iconSize: 12
                paths: ["M6 6l12 12M18 6L6 18"]
                tip: "一覧から外す（フォルダは消えない）"
                onClicked: hmdLibrary.removeFolder(folderRow.index)
            }
        }
    }
}
