import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import CudaViewer

// メイン画面（QML 版 UI の中身）
//   構成: ヘッダー（自前タイトルバー＋メニュー）/ 本体（映像＋画像処理パネル）/ 操作パネル
//   映像の上に重ねる表示: タイル境界・画素グリッド・スポイト・比較表示の境目
//   画面全体を覆うダイアログ: エンコード設定・画像保存設定・プロパティ
//   C++ 側の窓口は context property（player / encoder / shotSettings）
//
//   載せ先は PresentHost（C++。QQuickRenderControl で描いて自前の DXGI スワップチェーンで出す）。
//   hostWindow に見える窓を渡す（最小化・最大化・全画面・閉じるはそこへ頼む）。
//   窓の大きさ・最小サイズ・タイトル・背景色は載せ先が持つ
Page {
    id: win
    // 見える窓（QWindow）。showFullScreen / showNormal / showMinimized / showMaximized / close / visibility を使う
    property var hostWindow: null
    padding: 0
    focus: true
    background: Rectangle { color: Theme.bg }
    // スポイトの 1 行（色見本・ラベル・R/G/B/輝度）。値は maxv 段階（8bit 経路 255、10bit 経路 1023）
    // 注意: inline component はファイル直下に置く（入れ子にすると Qt 6.9 で解決できない）
    component EyeRow: Row {
        property string label
        property int r; property int g; property int b
        property int maxv: 255
        spacing: 8
        Rectangle { width: 12; height: 12; radius: 3; anchors.verticalCenter: parent.verticalCenter
                    color: Qt.rgba(r / maxv, g / maxv, b / maxv, 1); border.color: Theme.border }
        Text { text: label; width: 44; color: Theme.muted; font.family: Theme.font; font.pixelSize: 11; anchors.verticalCenter: parent.verticalCenter }
        Text {
            anchors.verticalCenter: parent.verticalCenter
            textFormat: Text.StyledText
            // 桁をそろえるため &nbsp; で詰める（リッチテキストでは通常の空白が縮む）
            function p3(v) { const t = String(v); return "&nbsp;".repeat(Math.max(0, String(maxv).length - t.length)) + t }
            text: '<font color="#FF7A7A">R</font>&nbsp;' + p3(r)
                + '&nbsp;&nbsp;<font color="#6EE7A0">G</font>&nbsp;' + p3(g)
                + '&nbsp;&nbsp;<font color="#7AB8FF">B</font>&nbsp;' + p3(b)
                + '&nbsp;&nbsp;<font color="#9BA3AE">Y</font>&nbsp;' + p3(Math.round(0.2126 * r + 0.7152 * g + 0.0722 * b))
            color: Theme.text; font.family: Theme.mono; font.pixelSize: 12
        }
    }

    // ツールチップの見た目と位置。アプリ中の ToolTip（attached）は 1 つの部品を使い回すので、ここで 1 回変えれば全部に効く
    //   位置: 載せた項目のすぐ上、横は中央。ポインターは先端から下へ伸びるので、大きくしていても隠れない
    //   上に入らない項目（ヘッダーのボタン）だけは、ポインターの高さの分を空けて下に出す
    HoverHandler { id: cursor }
    Component {
        id: tipBackground
        Rectangle { color: Theme.panel2; border.color: Theme.dashed; radius: 6 }
    }
    function styleToolTip() {
        const t = ToolTip.toolTip
        t.background = tipBackground.createObject(win)
        t.contentItem.color = Theme.text2
        t.contentItem.lineHeight = 1.15
        t.font.family = Theme.font
        t.font.pixelSize = 12
        t.leftPadding = t.rightPadding = 10
        t.topPadding = t.bottomPadding = 6
        t.x = Qt.binding(() => {
            const p = t.parent
            if (!p || !t.visible) return 0
            const left = win.mapFromItem(p, 0, 0).x     // 窓の左右からはみ出す分は内側へ寄せる
            const x = left + (p.width - t.implicitWidth) / 2
            return Math.max(t.margins, Math.min(x, win.width - t.implicitWidth - t.margins)) - left
        })
        t.y = Qt.binding(() => {
            const p = t.parent
            if (!p || !t.visible) return 0
            const above = -t.implicitHeight - 4
            if (win.mapFromItem(p, 0, above).y >= t.margins) return above
            return Math.max(p.height + 6, win.mapToItem(p, cursor.point.position).y + chrome.cursorHeight())
        })
    }
    Component.onCompleted: styleToolTip()

    property bool panelOpen: false      // 画像処理パネルは起動時は閉じておく
    property bool fullscreenVideo: false   // 映像だけを全画面表示

    font.family: Theme.font

    // タイトルバーのウィンドウ操作ボタン
    component WinButton: AbstractButton {
        id: wb
        property var  paths: []
        property bool danger: false
        width: 46
        height: parent.height
        hoverEnabled: true
        focusPolicy: Qt.NoFocus
        background: Rectangle {
            color: wb.danger ? (wb.down ? "#A52A1E" : (wb.hovered ? "#C42B1C" : "transparent"))
                             : (wb.down ? Theme.selected : (wb.hovered ? Theme.hover : "transparent"))
        }
        contentItem: Item {
            Icon {
                anchors.centerIn: parent
                size: 16
                strokeWidth: 1.4
                paths: wb.paths
                color: wb.danger && wb.hovered ? "#FFFFFF" : Theme.text2
            }
        }
    }

    function toggleFullscreenVideo() {
        fullscreenVideo = !fullscreenVideo
        if (fullscreenVideo) win.hostWindow.showFullScreen()
        else win.hostWindow.showNormal()
    }

    // 再生系のショートカット。ダイアログ表示中・重い処理中は止める（canOperate）
    //   context は既定の Qt.WindowShortcut のまま（ApplicationShortcut にしない）: この QML の窓は見えない QQuickWindow
    //   （QQuickRenderControl で PresentHost に描く）で、Qt Quick Controls の判定は ApplicationShortcut を「その item の窓が
    //   見えているか」で決め、見える窓（renderWindow）に置き換えないので、見えない窓の ApplicationShortcut は一度も効かない
    //   （F11 / Esc / Space / Ctrl+Shift+P が効かなかった。2026-11-29）。WindowShortcut は見える窓に置き換えて、その窓が
    //   アクティブかで決める
    Shortcut { sequence: "Space"; enabled: win.canOperate && player.fileOpen; onActivated: player.togglePlay() }
    // 1 枚の画像: 前後の画像へ（開いている途中の分は player がためておく）
    Shortcut { sequence: "Left";  enabled: !win.modalOpen && player.stillImage && !player.encoding; onActivated: player.openNeighbor(-1) }
    Shortcut { sequence: "Right"; enabled: !win.modalOpen && player.stillImage && !player.encoding; onActivated: player.openNeighbor(1) }
    // 前後の動画・画像へ（同上）
    Shortcut { sequence: "PgUp";   enabled: !win.modalOpen && !player.encoding; onActivated: player.openNeighbor(-1) }
    Shortcut { sequence: "PgDown"; enabled: !win.modalOpen && !player.encoding; onActivated: player.openNeighbor(1) }
    // 向き（TurnChip）
    Shortcut { sequence: "R";       enabled: win.canOperate && player.fileOpen && !player.vrOn; onActivated: player.turnView("right") }
    Shortcut { sequence: "Shift+R"; enabled: win.canOperate && player.fileOpen && !player.vrOn; onActivated: player.turnView("left") }
    Shortcut { sequence: "H";       enabled: win.canOperate && player.fileOpen && !player.vrOn; onActivated: player.turnView("mirrorH") }
    Shortcut { sequence: "V";       enabled: win.canOperate && player.fileOpen && !player.vrOn; onActivated: player.turnView("mirrorV") }
    // HDR 素材の表示の切り替え（モニターに合わせる → そのまま → SDR で表示。全画面ではパネルが出ないので、これで変える）
    Shortcut { sequence: "D";       enabled: win.canOperate && (player.hdrSource || player.hdrMonitor)
               onActivated: { if (player.hdrSource) player.hdrMode = (player.hdrMode + 2) % 3; else player.sdrExpand = !player.sdrExpand; hdrNotice.show() } }
    Shortcut { sequence: "Ctrl+H"; enabled: !win.modalOpen && !hmd.busy; onActivated: hmd.on = !hmd.on }
    Shortcut { sequence: "F11";   enabled: win.canOperate; onActivated: win.toggleFullscreenVideo() }
    Shortcut {
        sequence: "Esc"
        enabled: win.fullscreenVideo
        onActivated: win.toggleFullscreenVideo()
    }
    Shortcut { sequence: "Ctrl+I"; enabled: win.canOperate && player.fileOpen; onActivated: player.showProperties() }
    // 性能 HUD（映像の左下。処理段ごとの時間）。全画面中も使える
    Shortcut { sequence: "Ctrl+Shift+P"; enabled: !win.modalOpen; onActivated: player.perfVisible = !player.perfVisible }
    Shortcut { sequences: [StandardKey.Open]; enabled: win.canOperate && player.ready; onActivated: player.openFileDialog() }

    // ---- エンコード設定（再生画面の上に重ねる）----
    property bool encodeOpen: false
    Connections { target: player;  function onEncodeSettingsOpened() { win.encodeOpen = true } }
    Connections { target: encoder; function onClosed() { win.encodeOpen = false } }

    // ---- 画像保存設定（同じく重ねて出す）----
    property bool shotOpen: false
    Connections { target: shotSettings; function onOpened() { win.shotOpen = true } function onClosed() { win.shotOpen = false } }

    // ---- プロパティ（ファイルの詳細情報）----
    property bool propsOpen: false
    Connections { target: player.mediaInfo; function onOpened() { win.propsOpen = true } }

    // ダイアログ表示中はヘッダーとショートカットを止める
    // デコード設定（マルチ GPU デコード）
    property bool decodeOpen: false
    Connections { target: decodeSettings; function onOpened() { win.decodeOpen = true } function onClosed() { win.decodeOpen = false } }
    // 警告・エラーの知らせ（player.alertRequested）。出している間に来たものは順番待ち
    property var alertCur: null
    property var alertQueue: []
    //   HMD の中にも同じものを出す（かぶっていると PC の画面は見えない）。どちらで閉じても次へ進む
    onAlertCurChanged: hmd.setAlert(alertCur !== null && alertCur.level === "error", alertCur ? alertCur.title : "", alertCur ? alertCur.text : "")
    Connections { target: hmd; function onAlertClosed() { win.nextAlert() } }
    Connections {
        target: player
        function onAlertRequested(level, title, text) {
            const a = { level: level, title: title, text: text }
            if (win.alertCur === null) win.alertCur = a
            else win.alertQueue = win.alertQueue.concat([a])
        }
    }
    // 書き出し中に閉じる操作が来た（player.closeConfirmRequested）。「はい」で中断してから閉じる
    property bool closeConfirmOpen: false
    Connections { target: player; function onCloseConfirmRequested() { win.closeConfirmOpen = true } }
    function nextAlert() {
        win.alertCur = win.alertQueue.length > 0 ? win.alertQueue[0] : null
        win.alertQueue = win.alertQueue.slice(1)
    }
    readonly property bool modalOpen: encodeOpen || shotOpen || propsOpen || decodeOpen || alertCur !== null || closeConfirmOpen
    // 操作可能か（ダイアログなし かつ 重い処理中でない）
    // busy: 高精度シーク・画像保存などの重い処理中。controlsEnabled は未オープン時も
    //   false なので「ファイルを開いていて操作不可」のときだけ busy とする。
    //   busy 中に使えるのは「ファイルを閉じる」とウィンドウ操作だけ。
    readonly property bool busy: player.fileOpen && !player.controlsEnabled
    readonly property bool canOperate: !modalOpen && !busy

    ColumnLayout {
        anchors.fill: parent
        spacing: 0

        // ===== ヘッダー（= タイトルバー）=====
        //   OS のタイトルバーは WindowChrome が消している。ボタン以外をドラッグで移動、
        //   ダブルクリックで最大化／元に戻す。
        Rectangle {
            id: titleBar
            visible: !win.fullscreenVideo
            Layout.fillWidth: true
            implicitHeight: 48
            color: Theme.bar
            Rectangle { anchors.bottom: parent.bottom; width: parent.width; height: 1; color: Theme.borderSoft }

            Component.onCompleted: if (chrome.active) chrome.titleBar = titleBar

            // ウィンドウ操作ボタン（最小化・最大化・閉じる）
            Row {
                id: windowButtons
                visible: chrome.active
                anchors.right: parent.right
                anchors.top: parent.top
                height: parent.height - 1

                WinButton {
                    paths: ["M6 12h12"]
                    ToolTip.visible: hovered; ToolTip.delay: 800; ToolTip.text: "最小化"
                    onClicked: win.hostWindow.showMinimized()
                }
                WinButton {
                    readonly property bool maxed: win.hostWindow !== null && win.hostWindow.visibility === Window.Maximized
                    paths: maxed ? ["M8.5 8.5h9v9h-9z", "M6.5 15.5v-9h9"] : ["M6.5 6.5h11v11h-11z"]
                    ToolTip.visible: hovered; ToolTip.delay: 800; ToolTip.text: maxed ? "元に戻す" : "最大化"
                    onClicked: maxed ? win.hostWindow.showNormal() : win.hostWindow.showMaximized()
                }
                WinButton {
                    danger: true
                    paths: ["M6.5 6.5l11 11M17.5 6.5l-11 11"]
                    ToolTip.visible: hovered; ToolTip.delay: 800; ToolTip.text: "閉じる"
                    onClicked: win.hostWindow.close()
                }
            }

            RowLayout {
                anchors.left: parent.left
                anchors.top: parent.top
                anchors.bottom: parent.bottom
                anchors.right: windowButtons.visible ? windowButtons.left : parent.right
                // ダイアログ表示中はメニュー・トグルを止める（ウィンドウ操作ボタンとドラッグは残す）
                enabled: !win.modalOpen
                anchors.leftMargin: 16
                anchors.rightMargin: windowButtons.visible ? 12 : 16
                spacing: 16

                Row {
                    spacing: 10
                    Icon {
                        anchors.verticalCenter: parent.verticalCenter
                        size: 22; color: Theme.accent
                        paths: ["M6 5h12a3 3 0 0 1 3 3v8a3 3 0 0 1-3 3H6a3 3 0 0 1-3-3V8a3 3 0 0 1 3-3z", "M10 9.5v5l4.5-2.5z"]
                    }
                    Text {
                        anchors.verticalCenter: parent.verticalCenter
                        text: "CUDA Master VideoViewer"
                        color: Theme.text; font.pixelSize: 14; font.bold: true; font.letterSpacing: 0.3
                    }
                }

                // ファイルメニュー
                AbstractButton {
                    id: fileMenuBtn
                    implicitHeight: 32
                    implicitWidth: fileLbl.implicitWidth + 24
                    hoverEnabled: true
                    focusPolicy: Qt.NoFocus
                    onClicked: fileMenu.opened ? fileMenu.close() : fileMenu.open()
                    background: Rectangle { radius: 6; color: fileMenuBtn.hovered || fileMenu.opened ? Theme.hover : "transparent" }
                    contentItem: Text {
                        id: fileLbl
                        text: "ファイル"
                        horizontalAlignment: Text.AlignHCenter
                        verticalAlignment: Text.AlignVCenter
                        color: Theme.text2; font.pixelSize: 13; font.weight: Font.Medium
                    }
                    AppMenu {
                        id: fileMenu
                        y: fileMenuBtn.height + 4
                        // hint = 右端のキー表示（キー操作自体は上の Shortcut で処理）
                        Action { property string hint: "Ctrl+O"; text: "ファイルを開く…"; enabled: player.ready && !win.busy; onTriggered: player.openFileDialog() }
                        Action {
                            text: "ファイルを保存…"
                            enabled: player.fileOpen && player.controlsEnabled && !player.encoding && !player.stillImage
                            onTriggered: player.openEncodeSettings()
                        }
                        Action { text: "ファイルを閉じる"; enabled: player.fileOpen; onTriggered: player.closeFile() }
                        AppMenuSeparator {}
                        Action { property string hint: "Ctrl+I"; text: "プロパティ…"; enabled: player.fileOpen && !win.busy; onTriggered: player.showProperties() }
                        AppMenuSeparator {}
                        // マルチ GPU デコード（GPU ごとの重み）
                        Action { text: "デコード設定…"; enabled: player.ready && !win.busy && !player.encoding; onTriggered: player.openDecodeSettings() }
                        AppMenuSeparator {}
                        Action { property string hint: "F11"; text: "全画面"; enabled: !win.busy; onTriggered: win.toggleFullscreenVideo() }
                    }
                }

                // 表示トグル
                Rectangle {
                    implicitWidth: dispRow.implicitWidth + 6
                    implicitHeight: 34
                    radius: 9
                    color: Theme.panel2
                    border.color: Theme.border
                    Row {
                        id: dispRow
                        anchors.centerIn: parent
                        spacing: 2
                        Repeater {
                            model: [
                                { label: player.stillImage ? "画像情報" : "動画情報", key: "infoVisible", paths: ["M21 12a9 9 0 1 1-18 0a9 9 0 1 1 18 0z", "M12 11v6M12 7.5v.5"] },
                                { label: "ヒストグラム", key: "histVisible", paths: ["M4 20h16M7 20v-6M11 20V8M15 20v-9M19 20v-4"] },
                                { label: "波形",         key: "waveVisible", paths: ["M3 12h3l3-7 4 14 3-9 2 2h3"] },
                                { label: "性能",         key: "perfVisible", paths: ["M4 18a8 8 0 1 1 16 0", "M12 18l4-5"] }
                            ]
                            delegate: AbstractButton {
                                id: dispBtn
                                required property var modelData
                                // 未オープン時は押せず OFF 表示。重い処理中は押せないが ON/OFF の見た目は保つ
                                readonly property bool on: player[modelData.key] && player.fileOpen
                                enabled: player.fileOpen && player.controlsEnabled
                                implicitHeight: 28
                                implicitWidth: dispInner.implicitWidth + 20
                                hoverEnabled: true
                                focusPolicy: Qt.NoFocus
                                onClicked: player[modelData.key] = !player[modelData.key]
                                opacity: enabled ? 1.0 : 0.4
                                background: Rectangle { radius: 6; color: dispBtn.on ? Theme.selected : (dispBtn.hovered ? Theme.hover : "transparent") }
                                contentItem: Item {
                                    Row {
                                        id: dispInner
                                        anchors.centerIn: parent
                                        spacing: 6
                                        Icon { anchors.verticalCenter: parent.verticalCenter; size: 15; paths: dispBtn.modelData.paths; color: dispBtn.on ? "#FFFFFF" : Theme.muted2 }
                                        Text {
                                            anchors.verticalCenter: parent.verticalCenter
                                            text: dispBtn.modelData.label
                                            color: dispBtn.on ? "#FFFFFF" : Theme.muted2
                                            font.pixelSize: 12; font.weight: Font.Medium
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                Text {
                    Layout.fillWidth: true
                    horizontalAlignment: Text.AlignHCenter
                    elide: Text.ElideMiddle
                    text: player.fileOpen || player.opening ? (player.videoInfo.fileName || "") : "動画・画像ファイルをドロップするか、［ファイル］メニューから開いてください"
                    color: Theme.muted; font.pixelSize: 13
                }

                ChipButton {
                    text: "映像設定"
                    paths: ["M4 6h10M18 6h2M4 12h4M12 12h8M4 18h12", "M18 6a2 2 0 1 1-4 0a2 2 0 1 1 4 0z", "M12 12a2 2 0 1 1-4 0a2 2 0 1 1 4 0z"]
                    badge: (player.imageAdjust ? 1 : 0) + (player.colorCorrect ? 1 : 0) + (player.toneCurve ? 1 : 0) + (player.gaussian ? 1 : 0) + (player.sobel ? 1 : 0) + (player.averaging ? 1 : 0) + (player.compare ? 1 : 0) + (player.channelView ? 1 : 0) + (player.tileSeam ? 1 : 0) + (player.eyedropper ? 1 : 0) + (player.zebra ? 1 : 0)
                    checkedLook: win.panelOpen && player.fileOpen
                    enabled: player.fileOpen && player.controlsEnabled
                    tip: "映像設定パネルの表示 / 非表示"
                    onClicked: win.panelOpen = !win.panelOpen
                }

                Rectangle { width: 1; height: 20; color: Theme.border }

                ChipButton {
                    primary: true
                    text: "ファイルを保存"
                    paths: ["M12 4v11", "M7 10l5 5 5-5", "M5 20h14"]
                    enabled: player.fileOpen && player.controlsEnabled && !player.encoding && !player.stillImage
                    tip: "エンコード設定を開きます"
                    onClicked: player.openEncodeSettings()
                }
            }
        }

        // ===== 本体（映像 + 操作パネル）=====
        //   エンコード設定を開いている間は、開いた瞬間の画面を 1 枚のテクスチャにして
        //   表示し本体は描かない（hideSource）。後ろの映像やスライダーは止まって見える。
        Item {
            Layout.fillWidth: true
            Layout.fillHeight: true

        ColumnLayout {
            id: body
            anchors.fill: parent
            spacing: 0

        // ===== 映像 + 画像処理パネル =====
        RowLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.margins: win.fullscreenVideo ? 0 : 12
            Layout.bottomMargin: 0
            spacing: 12

            Rectangle {
                id: videoFrame
                Layout.fillWidth: true
                Layout.fillHeight: true
                Layout.minimumHeight: 240
                radius: win.fullscreenVideo ? 0 : Theme.radius
                color: "#000000"
                border.color: win.fullscreenVideo ? "transparent" : Theme.borderSoft
                clip: true

                VideoItem {
                    id: video
                    anchors.fill: parent
                    anchors.margins: win.fullscreenVideo ? 0 : 1
                    interactive: player.fileOpen && !player.encoding
                }

                // 未オープン時の案内
                Column {
                    anchors.centerIn: parent
                    spacing: 8
                    visible: !video.hasVideo
                    Icon {
                        anchors.horizontalCenter: parent.horizontalCenter
                        size: 40; strokeWidth: 1.5; color: "#5F6670"
                        paths: ["M5 5h14a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V7a2 2 0 0 1 2-2z", "M3 9h18M8 5v4M16 5v4"]
                    }
                    Text {
                        anchors.horizontalCenter: parent.horizontalCenter
                        text: player.fileOpen || player.opening ? "読み込み中…" : (player.ready ? "動画・画像ファイルをここへドロップ" : "GPU を初期化しています…")
                        color: "#8A919B"; font.pixelSize: 15; font.weight: Font.Medium
                    }
                    Text {
                        anchors.horizontalCenter: parent.horizontalCenter
                        visible: !player.fileOpen && !player.opening
                        text: "mp4 / mkv / mov / avi　·　png / jpg / tiff / exr / dpx"
                        color: Theme.faint; font.pixelSize: 12
                    }
                }

                DropArea {
                    anchors.fill: parent
                    onEntered: (drag) => { drag.accepted = win.canOperate && drag.hasUrls && player.isSupportedFile(drag.urls[0]) }
                    onDropped: (drop) => { if (drop.hasUrls) { drop.accept(Qt.CopyAction); player.openFile(drop.urls[0]) } }
                }

                // 動画情報（左上）と性能 HUD（左下）の置き方。縦に両方入らなければ HUD を動画情報の右に並べ、
                //   横にも入らなければ（右のヒストグラム・ズームの案内の分も見る）縦に分け合う（どちらも中をスクロール）
                readonly property real panelRoomH: height - 32 - 8     // 上下の余白と、2 つの間
                readonly property bool panelsClash: infoPanel.visible && perfHud.visible && infoPanel.implicitHeight + perfHud.implicitHeight > panelRoomH
                readonly property real panelsRight: Math.max((histPanel.visible ? histPanel.width + 12 : 0) + (wavePanel.visible && (wavePanel.beside || !histPanel.visible) ? wavePanel.width + 12 : 0), zoomNav.visible ? zoomNav.width + 12 : 0)
                readonly property bool panelsBeside: panelsClash && infoPanel.width + 12 + perfHud.implicitWidth + 32 + panelsRight <= width
                readonly property bool panelsShare: panelsClash && !panelsBeside

                // 上の中央に出す知らせの x。左の 2 つと右のズームの案内に重なるなら、その間へずらす（入る幅が無ければ中央のまま）
                function noticeX(w, below) {
                    const minX = 16 + Math.max(infoPanel.visible ? infoPanel.x + infoPanel.width : 0,
                                               perfHud.visible && perfHud.y < below ? perfHud.x + perfHud.width : 0)
                    const maxX = width - 16 - w - (zoomNav.visible ? zoomNav.width + 16 : 0)
                    const mid = (width - w) / 2
                    return minX > maxX ? mid : Math.max(minX, Math.min(mid, maxX))
                }

                InfoPanel {
                    id: infoPanel
                    z: 2      // 重なり順: タイル境界(1) < 各パネル(2) < 比較表示の境目(3)
                    visible: player.infoVisible && player.fileOpen   // 全画面でも表示トグルどおりに出す
                    anchors.top: parent.top
                    anchors.left: parent.left
                    anchors.margins: 16
                    width: Math.min(360, parent.width - 32)
                    height: Math.min(implicitHeight, videoFrame.panelsShare ? Math.max(120, videoFrame.panelRoomH * 0.45) : parent.height - 32)   // 入りきらなければ中をスクロール
                    info: player.videoInfo
                    gpus: player.gpus
                    fileOpen: player.fileOpen
                    frameNo: player.frameNo
                    speed: player.speed
                    playing: player.renderActive
                    still: player.stillImage
                }

                // 性能 HUD（左下。全画面中も出す。エンコード中は後ろが止まるので出さない）
                PerfHud {
                    id: perfHud
                    z: 2      // 重なり順は上と同じ
                    visible: player.perfVisible && player.fileOpen && !player.encoding
                    x: videoFrame.panelsBeside ? infoPanel.x + infoPanel.width + 12 : 16
                    anchors.bottom: parent.bottom
                    anchors.bottomMargin: 16
                    width: Math.min(implicitWidth, parent.width - 32)   // 幅は HUD が文字の大きさから決める（最小 320）
                    height: Math.min(implicitHeight, videoFrame.panelsShare ? videoFrame.panelRoomH - infoPanel.height : parent.height - 32)   // 入りきらなければ中をスクロール
                    perf: player.perf
                    fileOpen: player.fileOpen
                    fileKey: player.fileOpen ? (player.videoInfo.fileName || "") : ""
                }

                ZoomNavigator {
                    z: 2      // 重なり順は上と同じ
                    id: zoomNav
                    visible: video.zoom > 1.0001
                    anchors.top: parent.top
                    anchors.right: parent.right
                    anchors.margins: 16
                    // 映像枠に比例
                    width: Math.max(200, Math.min(360, videoFrame.width * 0.2))
                    zoom: video.zoom
                    view: video.viewRect
                    source: video.sourceSize
                }

                HistogramPanel {
                    id: histPanel
                    z: 2      // 重なり順は上と同じ
                    visible: player.histVisible && player.fileOpen   // 全画面でも表示トグルどおりに出す
                    anchors.right: parent.right
                    anchors.bottom: parent.bottom
                    anchors.margins: 16
                    // 映像枠に比例（360〜640）。小さいウィンドウでは高さ側で頭打ち
                    width: Math.min(parent.width - 32,
                                    1.5 * (videoFrame.height - 32 - 180 - (zoomNav.visible ? zoomNav.height + 16 : 0)) + 84,
                                    Math.max(360, Math.min(640, videoFrame.width * 0.32)))
                    height: implicitHeight
                    stats: player.histogram
                }

                // 波形モニター。右下（ヒストグラムがあればその上、縦に入らなければその左）
                WaveformPanel {
                    id: wavePanel
                    z: 2      // 重なり順は上と同じ
                    visible: player.waveVisible && player.fileOpen
                    readonly property bool beside: histPanel.visible
                        && histPanel.height + implicitHeight + 12 + 32 + (zoomNav.visible ? zoomNav.height + 16 : 0) > videoFrame.height
                    x: videoFrame.width - 16 - width - (beside ? histPanel.width + 12 : 0)
                    y: videoFrame.height - 16 - height - (histPanel.visible && !beside ? histPanel.height + 12 : 0)
                    width: Math.max(260, histPanel.width)   // 260 = 見出しの行が入る幅
                    height: implicitHeight
                }

                // ---- タイル境界線とタイル番号（タイル境界チェック）----
                //   ズーム・パンに追従（viewRect から画面座標に変換）。映像の外（黒い余白）に当たる線は出さない
                //   VR・立体は線が曲がる・並びが違うので、線だけカーネルが描く（display_view.cu の gridOn）
                Item {
                    id: tileGrid
                    z: 1          // 各パネルより下
                    anchors.fill: video
                    clip: true
                    readonly property int cols: player.videoInfo.tileCols || 1
                    readonly property int rows: player.videoInfo.tileRows || 1
                    visible: player.tileSeam && (player.filterParams.seamGrid ?? true) && cols * rows > 1
                             && player.fileOpen && video.hasVideo && !player.encoding && !player.vrOn
                    readonly property rect vr: video.videoRect
                    readonly property rect sr: video.viewRect
                    readonly property color lineColor: (Theme.seamColors[player.filterParams.seamGridColor ?? 0] || Theme.seamColors[0]).c
                    function sx(f) { return vr.x + (f - sr.x) / Math.max(1e-6, sr.width)  * vr.width }
                    function sy(f) { return vr.y + (f - sr.y) / Math.max(1e-6, sr.height) * vr.height }

                    Repeater {          // 縦線
                        model: tileGrid.visible ? tileGrid.cols - 1 : 0
                        delegate: Rectangle {
                            required property int index
                            x: Math.round(tileGrid.sx((index + 1) / tileGrid.cols)); y: tileGrid.vr.y
                            width: 1; height: tileGrid.vr.height
                            visible: x >= tileGrid.vr.x && x < tileGrid.vr.x + tileGrid.vr.width
                            color: tileGrid.lineColor
                            opacity: 0.85
                        }
                    }
                    Repeater {          // 横線
                        model: tileGrid.visible ? tileGrid.rows - 1 : 0
                        delegate: Rectangle {
                            required property int index
                            x: tileGrid.vr.x; y: Math.round(tileGrid.sy((index + 1) / tileGrid.rows))
                            width: tileGrid.vr.width; height: 1
                            visible: y >= tileGrid.vr.y && y < tileGrid.vr.y + tileGrid.vr.height
                            color: tileGrid.lineColor
                            opacity: 0.85
                        }
                    }
                    Repeater {          // タイル番号（左上。デコード順＝元の向きの左上から行ごと）
                        model: tileGrid.visible ? tileGrid.cols * tileGrid.rows : 0
                        delegate: Rectangle {
                            required property int index
                            readonly property real lx: tileGrid.sx((index % tileGrid.cols) / tileGrid.cols)
                            readonly property real ly: tileGrid.sy(Math.floor(index / tileGrid.cols) / tileGrid.rows)
                            x: Math.max(tileGrid.vr.x, lx) + 8
                            y: Math.max(tileGrid.vr.y, ly) + 8
                            // タイルが画面外なら出さない
                            visible: lx < tileGrid.vr.x + tileGrid.vr.width && ly < tileGrid.vr.y + tileGrid.vr.height
                                     && tileGrid.sx(((index % tileGrid.cols) + 1) / tileGrid.cols) > tileGrid.vr.x
                                     && tileGrid.sy((Math.floor(index / tileGrid.cols) + 1) / tileGrid.rows) > tileGrid.vr.y
                            width: tileLbl.implicitWidth + 12; height: 20; radius: 4
                            color: Qt.rgba(0, 0, 0, 0.6)
                            Text { id: tileLbl; anchors.centerIn: parent; text: "Tile " + (player.videoInfo.tileNumbers?.[parent.index] ?? parent.index); color: tileGrid.lineColor; font.family: Theme.mono; font.pixelSize: 11 }
                        }
                    }
                }

                // ---- 画素グリッド: 1 画素が 12px 以上に拡大されたとき画素の境目を描く ----
                Canvas {
                    z: 1
                    anchors.fill: video
                    readonly property rect vr: video.videoRect
                    readonly property rect sr: video.viewRect
                    readonly property size src: video.sourceSize
                    // 画面上での 1 画素の大きさ（px）
                    readonly property real pxSize: src.width > 0 ? vr.width / (sr.width * src.width) : 0
                    visible: video.hasVideo && player.fileOpen && !player.vrOn && pxSize >= 12
                    onVisibleChanged: requestPaint()
                    onPxSizeChanged: requestPaint()
                    onSrChanged: requestPaint()
                    onVrChanged: requestPaint()
                    onPaint: {
                        const g = getContext("2d")
                        g.reset()
                        if (!visible) return
                        const x0 = sr.x * src.width, y0 = sr.y * src.height     // 表示中の左上（元画像の画素）
                        const nx = Math.ceil(sr.width * src.width) + 1, ny = Math.ceil(sr.height * src.height) + 1
                        g.strokeStyle = Qt.rgba(0.5, 0.5, 0.5, 0.35)
                        g.lineWidth = 1
                        g.beginPath()
                        for (let i = 0; i <= nx; i++) {
                            const x = Math.round(vr.x + (Math.floor(x0) + i - x0) * pxSize) + 0.5
                            if (x < vr.x || x > vr.x + vr.width) continue
                            g.moveTo(x, vr.y); g.lineTo(x, vr.y + vr.height)
                        }
                        for (let j = 0; j <= ny; j++) {
                            const y = Math.round(vr.y + (Math.floor(y0) + j - y0) * pxSize) + 0.5
                            if (y < vr.y || y > vr.y + vr.height) continue
                            g.moveTo(vr.x, y); g.lineTo(vr.x + vr.width, y)
                        }
                        g.stroke()
                    }
                }

                // ---- スポイト：マウス位置の画素の値をカーソルの横に出す ----
                //   マウスボタンは受けない（パン・ズームはそのまま使える）。
                //   値は C++ が描画フレームごとに CUDA で読み、pickUpdated で届く
                Item {
                    id: eye
                    z: 4
                    anchors.fill: video
                    readonly property bool active: player.eyedropper && player.fileOpen && video.hasVideo && !player.encoding
                    readonly property rect vr: video.videoRect
                    readonly property rect sr: video.viewRect
                    readonly property int  mode: player.filterParams.eyedropperMode ?? 2
                    // 最新の値（C++ から描画フレームごとに更新）
                    readonly property var px: active ? player.pick : ({})
                    property point at: Qt.point(0, 0)

                    HoverHandler {
                        id: eyeHover
                        enabled: eye.active
                        cursorShape: Qt.CrossCursor
                        // 位置を渡すだけ。読み取りは C++ 側が描画フレームごとに行う
                        onPointChanged: { eye.at = point.position; eye.pick() }
                        onHoveredChanged: if (!hovered) player.pickPixel(-1, -1)   // 映像から外れたら読み取りを止める
                    }
                    onActiveChanged: if (!active) player.pickPixel(-1, -1)
                    // 一時停止中など描画が止まっている間も値を受け取るためのポーリング
                    Timer {
                        interval: 100; repeat: true
                        running: eye.active && eyeHover.hovered
                        onTriggered: eye.pick()
                    }
                    function pick() {
                        // 画面座標 → 映像上の位置（0..1）。映像外なら読み取りを止める
                        const fx = sr.x + (at.x - vr.x) / Math.max(1, vr.width)  * sr.width
                        const fy = sr.y + (at.y - vr.y) / Math.max(1, vr.height) * sr.height
                        const inside = at.x >= vr.x && at.x < vr.x + vr.width && at.y >= vr.y && at.y < vr.y + vr.height
                        if (inside) player.pickPixel(fx, fy); else player.pickPixel(-1, -1)
                    }
                    function luma(r, g, b) { return Math.round(0.2126 * r + 0.7152 * g + 0.0722 * b) }

                    // 拡大時（1 画素が 6px 以上）は読み取り中の画素を枠で囲む
                    Rectangle {
                        readonly property real pxSize: video.sourceSize.width > 0 ? eye.vr.width / (eye.sr.width * video.sourceSize.width) : 0
                        visible: eye.active && eyeHover.hovered && eye.px.x !== undefined && !player.vrOn && pxSize >= 6
                        x: eye.vr.x + ((eye.px.x ?? 0) - eye.sr.x * video.sourceSize.width)  * pxSize
                        y: eye.vr.y + ((eye.px.y ?? 0) - eye.sr.y * video.sourceSize.height) * pxSize
                        width: pxSize; height: pxSize
                        color: "transparent"
                        border.width: 2
                        border.color: Theme.accent
                    }
                    Rectangle {
                        visible: eye.active && eyeHover.hovered && eye.px.x !== undefined
                        // カーソルの右下。はみ出すときは反対側へ
                        x: (eye.at.x + 18 + width  > eye.width)  ? eye.at.x - 18 - width  : eye.at.x + 18
                        y: (eye.at.y + 18 + height > eye.height) ? eye.at.y - 18 - height : eye.at.y + 18
                        width: eyeCol.implicitWidth + 20
                        height: eyeCol.implicitHeight + 16
                        radius: 8
                        color: Theme.overlay
                        border.color: Theme.border

                        Column {
                            id: eyeCol
                            x: 10; y: 8
                            spacing: 4
                            Text {
                                text: "X " + (eye.px.x ?? 0) + "   Y " + (eye.px.y ?? 0) + "   Frame " + (eye.px.frame ?? 0)
                                      + (eye.px.bits === 10 ? "   10bit" : "")
                                color: Theme.text2; font.family: Theme.mono; font.pixelSize: 12
                            }
                            EyeRow { visible: eye.mode !== 1; label: "補正後"; maxv: eye.px.bits === 10 ? 1023 : 255; r: eye.px.r ?? 0; g: eye.px.g ?? 0; b: eye.px.b ?? 0 }
                            EyeRow { visible: eye.mode !== 0; label: "補正前"; maxv: eye.px.bits === 10 ? 1023 : 255; r: eye.px.r0 ?? 0; g: eye.px.g0 ?? 0; b: eye.px.b0 ?? 0 }
                        }
                    }
                }

                // ---- 比較表示の境目とラベル（「補正前 / 補正後」）----
                //   境目は映像上の位置なので viewRect から画面座標に変換する
                Item {
                    id: cmpLabels
                    z: 3          // 境目はドラッグ操作するのでパネルより上
                    anchors.fill: video
                    visible: player.compare && player.fileOpen && video.hasVideo && !player.encoding
                    readonly property bool horiz: (player.filterParams.compareDir ?? 0) === 0
                    readonly property real pos: (player.filterParams.comparePos ?? 500) / 1000
                    readonly property rect vr: video.videoRect
                    readonly property rect sr: video.viewRect
                    // 境目の画面上の位置（左右なら x、上下なら y）
                    readonly property real cut: horiz ? vr.x + (pos - sr.x) / Math.max(1e-6, sr.width)  * vr.width
                                                      : vr.y + (pos - sr.y) / Math.max(1e-6, sr.height) * vr.height
                    // 表示中の映像の枠（はみ出し防止）
                    readonly property real lo: horiz ? vr.x : vr.y
                    readonly property real hi: horiz ? vr.x + vr.width : vr.y + vr.height

                    // 境目をドラッグで動かす（前後 8px が掴める範囲）。
                    //   VideoItem のパン操作より手前にあるので、ここで横取りする
                    MouseArea {
                        id: cmpDrag
                        readonly property bool inView: cmpLabels.cut >= cmpLabels.lo && cmpLabels.cut <= cmpLabels.hi
                        visible: inView && player.controlsEnabled
                        x: cmpLabels.horiz ? cmpLabels.cut - 8 : cmpLabels.vr.x
                        y: cmpLabels.horiz ? cmpLabels.vr.y : cmpLabels.cut - 8
                        width:  cmpLabels.horiz ? 16 : cmpLabels.vr.width
                        height: cmpLabels.horiz ? cmpLabels.vr.height : 16
                        hoverEnabled: true
                        preventStealing: true
                        cursorShape: cmpLabels.horiz ? Qt.SplitHCursor : Qt.SplitVCursor
                        function setFrom(mx, my) {
                            const p = mapToItem(cmpLabels, mx, my)
                            const f = cmpLabels.horiz
                                ? cmpLabels.sr.x + (p.x - cmpLabels.vr.x) / Math.max(1, cmpLabels.vr.width)  * cmpLabels.sr.width
                                : cmpLabels.sr.y + (p.y - cmpLabels.vr.y) / Math.max(1, cmpLabels.vr.height) * cmpLabels.sr.height
                            player.setFilterParam("comparePos", Math.round(Math.max(0, Math.min(1, f)) * 1000))
                        }
                        onPressed: (m) => setFrom(m.x, m.y)
                        onPositionChanged: (m) => { if (pressed) setFrom(m.x, m.y) }
                        onDoubleClicked: player.setFilterParam("comparePos", 500)
                    }
                    // 掴み（境目の中央の丸）
                    Rectangle {
                        visible: cmpDrag.visible
                        width: 22; height: 22; radius: 11
                        x: cmpLabels.horiz ? cmpLabels.cut - 11 : cmpLabels.vr.x + cmpLabels.vr.width / 2 - 11
                        y: cmpLabels.horiz ? cmpLabels.vr.y + cmpLabels.vr.height / 2 - 11 : cmpLabels.cut - 11
                        color: cmpDrag.pressed ? Theme.accent : "#FFFFFF"
                        border.color: Qt.rgba(0, 0, 0, 0.35)
                        opacity: cmpDrag.containsMouse || cmpDrag.pressed ? 1.0 : 0.85
                        Icon {
                            anchors.centerIn: parent
                            size: 14
                            color: "#111316"
                            rotation: cmpLabels.horiz ? 0 : 90
                            paths: ["M9 7l-4 5 4 5", "M15 7l4 5-4 5"]
                        }
                    }

                    // 0 = 補正前（境目の手前）、1 = 補正後（境目の先）
                    Repeater {
                        model: 2
                        delegate: Rectangle {
                            required property int index
                            readonly property bool after: index === 1
                            width: chipText.implicitWidth + 16
                            height: 22
                            radius: 11
                            color: Theme.overlay
                            border.color: Theme.border
                            // 動画情報（左上）・ズーム / ヒストグラム（右側）と重ならない位置:
                            //   左右分割は下端、上下分割は横方向の中央
                            x: cmpLabels.horiz ? (after ? cmpLabels.cut + 8 : cmpLabels.cut - width - 8)
                                               : cmpLabels.vr.x + Math.min(cmpLabels.vr.width, cmpLabels.width) / 2 - width / 2
                            y: cmpLabels.horiz ? Math.min(cmpLabels.vr.y + cmpLabels.vr.height, cmpLabels.height) - height - 12
                                               : (after ? cmpLabels.cut + 8 : cmpLabels.cut - height - 8)
                            // 境目が端に寄ってラベルがはみ出すときは出さない
                            visible: after ? cmpLabels.cut + 8 + (cmpLabels.horiz ? width : height) <= cmpLabels.hi
                                           : cmpLabels.cut - 8 - (cmpLabels.horiz ? width : height) >= cmpLabels.lo
                            Text { id: chipText; anchors.centerIn: parent; text: parent.after ? "補正後" : "補正前"; color: Theme.text2; font.family: Theme.font; font.pixelSize: 11 }
                        }
                    }
                }

                // 連番として開いた知らせ（自動の判定のときだけ。数秒で消える。マウスを載せている間は消えない）
                Rectangle {
                    id: seqNotice
                    z: 5
                    property bool shown: false
                    property string message: ""
                    visible: shown && player.sequenceOpen && !player.encoding
                    anchors.top: parent.top
                    x: videoFrame.noticeX(width, 74)
                    anchors.topMargin: 16
                    width: noticeRow.implicitWidth + 28
                    height: 50
                    radius: 12
                    color: Theme.panel2
                    border.color: Theme.dashed
                    Connections {
                        target: player
                        function onSequenceNotice(name, images) {
                            seqNotice.message = "連番として開きました（" + name + "・" + images + " 枚）"
                            seqNotice.shown = true
                            noticeTimer.restart()
                        }
                        function onStateChanged() { if (!player.sequenceOpen) seqNotice.shown = false }
                    }
                    HoverHandler { id: noticeHover; onHoveredChanged: if (!hovered && seqNotice.shown) noticeTimer.restart() }
                    Timer { id: noticeTimer; interval: 6000; onTriggered: if (!noticeHover.hovered) seqNotice.shown = false }
                    Row {
                        id: noticeRow
                        anchors.centerIn: parent
                        spacing: 14
                        Text {
                            anchors.verticalCenter: parent.verticalCenter
                            text: seqNotice.message
                            color: Theme.text; font.family: Theme.font; font.pixelSize: 13
                        }
                        ChipButton {
                            anchors.verticalCenter: parent.verticalCenter
                            enabled: win.canOperate
                            text: "この 1 枚だけ開く"
                            onClicked: player.openAsStill(true)
                        }
                    }
                }

                // 正しい色で出せない Dolby Vision の知らせ（数秒で消える。モニタータブには出たまま）
                Rectangle {
                    id: dolbyNotice
                    z: 5
                    property bool shown: false
                    property int profile: 0
                    visible: shown && player.dolbyOnly > 0 && !player.encoding
                    anchors.top: parent.top
                    x: videoFrame.noticeX(width, 74)
                    anchors.topMargin: 16
                    width: dolbyText.implicitWidth + 28
                    height: 50
                    radius: 12
                    color: Theme.panel2
                    border.color: Theme.dashed
                    Connections {
                        target: player
                        function onDolbyNotice(p) { dolbyNotice.profile = p; dolbyNotice.shown = true; dolbyTimer.restart() }
                    }
                    Timer { id: dolbyTimer; interval: 8000; onTriggered: dolbyNotice.shown = false }
                    Text {
                        id: dolbyText
                        anchors.centerIn: parent
                        text: "Dolby Vision（プロファイル " + dolbyNotice.profile + "）は未対応のため、正しい色で表示できません"
                        color: Theme.warn; font.family: Theme.font; font.pixelSize: 13
                    }
                }

                // D キーで切り替えた HDR の表示モード・HDR 化（少しの間だけ）
                Rectangle {
                    id: hdrNotice
                    z: 5
                    visible: false
                    function show() { visible = true; hdrTimer.restart() }
                    anchors.bottom: parent.bottom
                    anchors.horizontalCenter: parent.horizontalCenter
                    anchors.bottomMargin: 48
                    width: hdrText.implicitWidth + 32
                    height: 36
                    radius: 18
                    color: Theme.overlay
                    border.color: Theme.border
                    Timer { id: hdrTimer; interval: 1800; onTriggered: hdrNotice.visible = false }
                    Text {
                        id: hdrText
                        anchors.centerIn: parent
                        text: !player.hdrSource ? "HDR 化: " + (player.sdrExpand ? "オン" : "オフ")
                              : "HDR: " + (player.hdrMode === 2 ? "モニターに合わせる" : player.hdrMode === 1 ? "そのまま" : "SDR で表示")
                              + (player.hdrMonitor || player.hdrMode === 0 ? "" : "（モニターの HDR がオフなので SDR で表示中）")
                        color: Theme.text; font.family: Theme.font; font.pixelSize: 13
                    }
                }

                // 品質重視のフィルタで再生が間に合っていない知らせ（勝手には切り替えない。数秒で消える）
                Rectangle {
                    id: slowNotice
                    z: 5
                    property bool shown: false
                    visible: shown && player.filterSlow && !player.encoding
                    anchors.top: parent.top
                    anchors.topMargin: seqNotice.visible || dolbyNotice.visible ? 74 : 16
                    width: slowRow.implicitWidth + 28
                    height: 50
                    x: videoFrame.noticeX(width, anchors.topMargin + height + 8)
                    radius: 12
                    color: Theme.panel2
                    border.color: Theme.dashed
                    Connections {
                        target: player
                        function onFilterSlowNotice() { slowNotice.shown = true; slowTimer.restart() }
                    }
                    HoverHandler { id: slowHover; onHoveredChanged: if (!hovered && slowNotice.shown) slowTimer.restart() }
                    Timer { id: slowTimer; interval: 8000; onTriggered: if (!slowHover.hovered) slowNotice.shown = false }
                    Row {
                        id: slowRow
                        anchors.centerIn: parent
                        spacing: 14
                        Text {
                            anchors.verticalCenter: parent.verticalCenter
                            text: "再生が間に合っていません（フィルタは全画素で処理中）"
                            color: Theme.text; font.family: Theme.font; font.pixelSize: 13
                        }
                        ChipButton {
                            anchors.verticalCenter: parent.verticalCenter
                            enabled: win.canOperate
                            text: "速さ重視にする"
                            onClicked: player.filterFast = true
                        }
                    }
                }

                // エンコード中の表示
                Rectangle {
                    visible: player.encoding
                    anchors.top: parent.top
                    anchors.horizontalCenter: parent.horizontalCenter
                    anchors.topMargin: 16
                    width: encText.implicitWidth + 28
                    height: 32
                    radius: 16
                    color: Theme.overlay
                    border.color: Theme.marker
                    Text {
                        id: encText
                        anchors.centerIn: parent
                        text: "エンコード中"
                        color: Theme.marker; font.pixelSize: 12; font.weight: Font.Medium
                    }
                }
            }

            FilterPanel {
                visible: win.panelOpen && player.fileOpen && !win.fullscreenVideo
                Layout.fillHeight: true
                Layout.preferredWidth: 300
                onCloseRequested: win.panelOpen = false
            }
        }

        // ===== 操作パネル =====
        ControlPanel {
            visible: !win.fullscreenVideo
            Layout.fillWidth: true
            Layout.margins: 12
        }
        }   // body

            // 開くたびに作り直し、その時点の画面を 1 回だけ撮って固定する
            Loader {
                anchors.fill: parent
                active: win.encodeOpen
                sourceComponent: ShaderEffectSource {
                    sourceItem: body
                    live: false          // 以後は再描画しない
                    hideSource: true     // 本体は描かない
                    smooth: true
                    // HDR で出しているときは 1.0 を超える値を持てる形式で撮る（8bit だと明るい所が UI の白で切れる）
                    format: player.hdrShown() ? ShaderEffectSource.RGBA16F : ShaderEffectSource.RGBA8
                }
            }
        }
    }

    ScreenshotPanel {
        anchors.fill: parent
        anchors.topMargin: titleBar.visible ? titleBar.height : 0
        visible: win.shotOpen
        focus: visible
    }

    DecodePanel {
        anchors.fill: parent
        anchors.topMargin: titleBar.visible ? titleBar.height : 0
        visible: win.decodeOpen
        focus: visible
    }

    PropertiesPanel {
        anchors.fill: parent
        anchors.topMargin: titleBar.visible ? titleBar.height : 0
        visible: win.propsOpen
        focus: visible
        onCloseRequested: win.propsOpen = false
    }

    EncodePanel {
        // ヘッダー（タイトルバー）は覆わない：移動・最小化・閉じるは使えるように
        anchors.fill: parent
        anchors.topMargin: titleBar.visible ? titleBar.height : 0
        visible: win.encodeOpen
        focus: visible
        onCloseRequested: encoder.close()
    }

    // 警告・エラー（ほかのダイアログより上）
    AlertDialog {
        anchors.fill: parent
        anchors.topMargin: titleBar.visible ? titleBar.height : 0
        visible: win.alertCur !== null
        focus: visible
        onVisibleChanged: if (visible) forceActiveFocus()
        level: win.alertCur ? win.alertCur.level : "warning"
        title: win.alertCur ? win.alertCur.title : ""
        text:  win.alertCur ? win.alertCur.text : ""
        onClosed: win.nextAlert()
    }

    // 書き出し中に閉じる確認（警告より上）
    AlertDialog {
        anchors.fill: parent
        anchors.topMargin: titleBar.visible ? titleBar.height : 0
        visible: win.closeConfirmOpen
        focus: visible
        onVisibleChanged: if (visible) forceActiveFocus()
        level: "warning"
        title: "書き出し中です"
        text: "書き出しを中止して閉じますか？\n途中までのファイルは保存されます。"
        okText: "はい"
        cancelText: "いいえ"
        onClosed: { win.closeConfirmOpen = false; player.cancelEncodeAndQuit() }
        onCanceled: win.closeConfirmOpen = false
    }
}
