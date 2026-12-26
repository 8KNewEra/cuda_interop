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
    readonly property bool wide: player.wideSdr !== ""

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

    // ---- 素材の読み方 ----
    Warn { visible: player.dolbyOnly > 0; text: "Dolby Vision " + player.dolbyOnly + " は未対応のため、正しい色で表示できません" }
    Choice {
        title: "素材の種類"
        status: !player.sourceHighBit ? "8bit は SDR のみ" : player.sourceTag !== "" ? "ファイルの記載: " + player.sourceTag : ""
        warn: player.sourceKind !== 0
        tip: "伝達特性（SDR / PQ / HLG）の指定\n保存・エンコードにも適用。ファイルごとに自動へリセット"
        pickable: player.sourceHighBit
        options: [{ text: "自動", value: 0, tip: "ファイルのメタデータに従う" }, { text: "SDR", value: 1, tip: "SDR として再生" },
                  { text: "PQ", value: 2, tip: "PQ（HDR10）として再生" }, { text: "HLG", value: 3, tip: "HLG として再生" }]
        value: player.sourceKind
        onPicked: (v) => player.sourceKind = v
    }
    Choice {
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
        visible: root.hdrOut && player.hdrMode === 2
        title: "モニターの最大輝度"
        status: (player.hdrMaxManual ? player.hdrMaxSet : player.hdrMaxNit) > 0 ? (player.hdrMaxManual ? player.hdrMaxSet : player.hdrMaxNit) + " nit" : ""
        warn: player.hdrMaxManual
        tip: "トーンマッピングの目標輝度"
        options: [{ text: "自動", value: false, tip: "Windows から取得した値を使用" }, { text: "手動", value: true, tip: "輝度を手動で指定" }]
        value: player.hdrMaxManual
        onPicked: (v) => player.hdrMaxManual = v
    }
    MiniSlider {
        visible: root.hdrOut && player.hdrMode === 2 && player.hdrMaxManual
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
        id: down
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
}
