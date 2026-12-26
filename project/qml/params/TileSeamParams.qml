import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import ".."

// タイル境界チェック（境界線の表示 ＋ つなぎ目の段差の強調）
ColumnLayout {
    id: root
    readonly property var p: player.filterParams
    readonly property int cols: player.videoInfo.tileCols || 1
    readonly property int rows: player.videoInfo.tileRows || 1
    readonly property bool tiled: cols * rows > 1
    spacing: 10

    Text {
        Layout.fillWidth: true
        text: root.tiled ? "タイル構成  " + root.cols + " × " + root.rows + "（" + (root.cols * root.rows) + " タイル）"
                         : "タイル分割なし"
        color: enabled ? Theme.text2 : Theme.faint; font.family: Theme.font; font.pixelSize: 12
    }

    RowLayout {
        Layout.fillWidth: true
        enabled: root.tiled
        spacing: 8
        Text { Layout.fillWidth: true; text: "境界線を表示"; color: enabled ? Theme.text2 : Theme.faint; font.family: Theme.font; font.pixelSize: 12 }
        ToggleSwitch { checked: root.p.seamGrid; onToggled: player.setFilterParam("seamGrid", checked) }
    }
    RowLayout {
        Layout.fillWidth: true
        enabled: root.tiled && root.p.seamGrid
        spacing: 8
        Text { text: "色"; Layout.preferredWidth: 40; color: enabled ? Theme.muted : Theme.faint; font.family: Theme.font; font.pixelSize: 12 }
        ColorSwatches {
            spacing: 6
            colors: Theme.seamColors
            value: root.p.seamGridColor
            onPicked: (v) => player.setFilterParam("seamGridColor", v)
        }
    }

    Rectangle { Layout.fillWidth: true; height: 1; color: Theme.borderSoft }

    RowLayout {
        Layout.fillWidth: true
        enabled: root.tiled
        spacing: 8
        Text {
            Layout.fillWidth: true
            text: "段差を強調"; color: enabled ? Theme.text2 : Theme.faint; font.family: Theme.font; font.pixelSize: 12
            HoverHandler { id: seamHover }
            ToolTip.visible: seamHover.hovered
            ToolTip.delay: 400
            ToolTip.text: "タイルの継ぎ目の不自然な段差を指定色で表示\n補正前の映像で判定。平坦な領域では検出できない場合あり"
        }
        ToggleSwitch { checked: root.p.seamHighlight; onToggled: player.setFilterParam("seamHighlight", checked) }
    }
    RowLayout {
        Layout.fillWidth: true
        enabled: root.tiled && root.p.seamHighlight
        spacing: 8
        Text { text: "色"; Layout.preferredWidth: 40; color: enabled ? Theme.muted : Theme.faint; font.family: Theme.font; font.pixelSize: 12 }
        ColorSwatches {
            spacing: 6
            colors: Theme.seamColors
            value: root.p.seamHighlightColor
            onPicked: (v) => player.setFilterParam("seamHighlightColor", v)
        }
    }
    MiniSlider {
        Layout.fillWidth: true
        enabled: root.tiled && root.p.seamHighlight
        labelWidth: 64
        fieldWidth: 58
        label: "しきい値"
        tip: "検出する段差の大きさ（8bit 階調）"
        from: 1; to: 64; defaultValue: 8
        value: root.p.seamThreshold
        onMoved: (v) => player.setFilterParam("seamThreshold", v)
    }
}
