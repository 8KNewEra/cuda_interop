import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import ".."

// 性能 HUD（映像の左下。Ctrl+Shift+P / 表示トグルの「性能」で ON/OFF）
//   1 フレームの処理を段に分けた時間（直近 0.5 秒の平均と最大）と、フレーム間隔の推移を出す
//   値は PlayerController::perf（0.5 秒ごと。中身は PerfMeter::take、perfmeter.h）
//     段: decode / convert / filter / display / hist / wave / cpu（各 {avg, max, n}。n = 0 は「—」）
//     マルチ GPU デコード: compress / transfer / expand と内訳 decodeParts / expandParts、nvdecs、frozen
//     （行の名前と意味は docs/QML_UI_CORE.md 4.4、マルチ GPU の行は DECODE_CORE.md 8.9）
//     interval（フレーム間隔の {avg, max}）、intervals（フレーム間隔の列）、budget（1 フレームの持ち時間 ms）
//   バーの長さは「持ち時間」に対する割合。持ち時間を超えると赤。使っていない段（表示ツール・ヒストグラムが OFF）は
//   「—」（行は消さない。消すと高さが変わってちらつく）。再生中以外は直前の値で止める（frozen、「paused ·」）
//   画面に収まらない高さなら縦スクロール
Rectangle {
    id: root
    property var perf: ({})
    property bool fileOpen: false
    property string fileKey: ""

    readonly property real budget: perf.budget || 0
    readonly property var  iv: perf.interval || ({})

    // 幅は文字の大きさ（環境のフォント・拡大率）に合わせて広げる。最小 320
    implicitWidth: Math.max(320, labelW + 2 * valW + 3 * 8 + 90 + 28, Math.ceil(rowW) + 28)
    // 文字の行（ラベル ＋ 値）で一番長いもの。値は桁が一番多いときの見本で測る（桁が増えても幅が変わらない）
    readonly property real rowW: Math.max(tmHead.width + tmHeadVal.width, tmRow.width + tmRowVal.width) + 16
    // 段の列幅: ラベル列と数値列（一番長い文字が収まる幅。Stage に渡す）
    readonly property real labelW: Math.max(96, Math.ceil(Math.max(tmLabel.width, tmSub.width)) + 4)
    readonly property real valW:   Math.max(44, Math.ceil(tmVal.width) + 4)
    TextMetrics { id: tmLabel; font.family: Theme.font; font.pixelSize: 12; text: "▾ Convert (YUV→RGB)" }
    TextMetrics { id: tmSub;   font.family: Theme.font; font.pixelSize: 12; text: "  └ Delta decode + write" }
    TextMetrics { id: tmVal;   font.family: Theme.mono; font.pixelSize: 12; text: "000.00" }
    TextMetrics { id: tmHead;    font.family: Theme.font; font.pixelSize: 13; font.bold: true; text: "Performance" }
    TextMetrics { id: tmHeadVal; font.family: Theme.mono; font.pixelSize: 12; text: "paused · 000.0 fps  / target 000.00" }
    TextMetrics { id: tmRow;     font.family: Theme.font; font.pixelSize: 12; text: "Decode limit (est.)" }
    TextMetrics { id: tmRowVal;  font.family: Theme.mono; font.pixelSize: 12; text: "~0000 fps (transfer-bound)" }

    // デコード（待ち）の内訳を開いているか（普段は畳む。行をクリックで開閉）
    property bool showDecodeParts: false
    readonly property bool hasDecodeParts: (perf.decodeParts || []).length > 0
    // 展開の内訳を開いているか（同じく普段は畳む）
    property bool showExpandParts: false
    readonly property bool hasExpandParts: (perf.expandParts || []).length > 0
    implicitHeight: col.implicitHeight + 24
    radius: Theme.radius
    color: Theme.overlay
    border.color: Theme.border

    // ---- フレーム間隔の推移（直近 histLen フレーム）----
    //   点は推移グラフ（SparklineItem。C++）が持ち、新しい点だけ足す（append）。最大もグラフが数える（peak）。
    //   以前は更新のたびにここで 300 点の配列を作り直して最大を数え直し、丸ごと渡していて、HUD の更新 1 回の
    //   QML の評価が 1〜7.7ms かかり、240Hz で拍が GUI スレッドに届くのを遅らせていた（2026-11-29）
    readonly property int histLen: 300
    onPerfChanged: {
        if (perf.frozen) return   // 再生していない間は直前の値のまま（推移も足さない）
        ivSpark.append(perf.intervals || [])
        addPresent()
    }
    // ---- 表示（画面に出たフレーム）の推移と累計（PerfMeter::addPresent）----
    //   present: 表示間隔 {avg, max, n, sd}、latency: upload → 表示、presentIntervals: 表示間隔の列
    //   frameSkips / srcGaps / overwritten: 区間の飛ばした枚数 / 素材に元から無い枚数 / 未表示の上書き。累計は再生している間だけ足す（ファイルごと）
    readonly property var pv: perf.present || ({})
    property int skipTotal: 0
    property int gapTotal: 0
    property int overTotal: 0
    property int shownTotal: 0
    function addPresent() {
        const add = perf.presentIntervals || []
        presentSpark.append(add)
        skipTotal  += perf.frameSkips  || 0
        gapTotal   += perf.srcGaps     || 0
        overTotal  += perf.overwritten || 0
        shownTotal += add.length
    }
    onFileKeyChanged: { ivSpark.clearValues(); presentSpark.clearValues(); skipTotal = 0; gapTotal = 0; overTotal = 0; shownTotal = 0 }

    // NVDEC 使用率（%。PlayerController::perf。player.gpus は動画情報が出ている間しか更新されないので使わない）
    //   nvdec: デコードに使っている GPU の最大（-1 = 取れない）、nvdecs: GPU ごと [{id, dec, tiles, engines}]（表示用 GPU が先頭）
    readonly property int nvdec: perf.nvdec !== undefined ? perf.nvdec : -1
    readonly property var nvdecs: perf.nvdecs || []

    function ms(v) { return (v === undefined || v === null || v < 0) ? "—" : Number(v).toFixed(v < 10 ? 2 : 1) }
    function over(v) { return root.budget > 0 && v > root.budget }
    // フレーム間隔は再生が fps に合わせて進むので、持ち時間とほぼ同じになるのが正常。
    //   わずかな揺れで色が付かないよう、5% を超えたときだけ「超えた」とみなす
    function overIv(v) { return root.budget > 0 && v > root.budget * 1.05 }

    // デコードの上限 fps の目安 = 今デコードしている fps ÷ 動いている NVDEC の使用率（GPU ごとに出して一番低いもの）
    //   NVDEC は先読みしながら並行して動くので、デコードの時間（待ち）では限界が分からない。
    //   使用率は GPU の NVDEC 全基の平均。1 本のストリーム（タイル）は 1 基しか使えないので、
    //   受け持つタイル数がエンジン数より少ない GPU は「動いている基」の使用率に直してから割る
    //   （例: 2 基の GPU で 1 タイル、使用率 50% → 動いている 1 基は 100%）。エンジン数が分からなければ 1 基とみなす
    //   使用率が低い・再生していない（間隔が取れない）ときは出さない（-1）
    readonly property real nvdecLimitFps: {
        if (!(iv.n > 0) || !(perf.fps > 0)) return -1
        let lim = -1
        for (const d of nvdecs) {
            if (!(d.dec >= 10)) continue
            const e = d.engines > 0 ? d.engines : 1
            const s = d.tiles > 0 ? d.tiles : e
            const busy = (d.dec / 100) * e / Math.min(s, e)
            const v = perf.fps / busy
            if (lim < 0 || v < lim) lim = v
        }
        if (lim < 0 && nvdec >= 10) lim = perf.fps / (nvdec / 100)
        return lim
    }
    // タイル数がエンジン数より少ない（NVDEC の一部が遊んでいる）GPU
    readonly property var idleNvdec: nvdecs.filter(d => d.engines > 1 && d.tiles > 0 && d.tiles < d.engines)
    // マルチ GPU デコードの転送の上限 = 1000 ÷ 1 フレームの転送時間（圧縮なしは、送る・受け取るの遅い方。それ以上は出ない）
    //   圧縮転送のときは、別 GPU で前のフレームを送りながら次を圧縮する（重なる）ので、
    //   圧縮・送る・展開（表示用 GPU）のうち一番遅いもので決まる
    readonly property real transferLimitFps: {
        const t = perf.transfer
        if (!(t && t.n > 0 && t.avg > 0)) return -1
        const c = perf.compress, e = perf.expand
        const slow = Math.max(t.avg, (c && c.n > 0 && c.avg > 0) ? c.avg : 0, (e && e.n > 0 && e.avg > 0) ? e.avg : 0)
        return 1000 / slow
    }
    // 上限の目安 = 小さい方。どちらで決まっているかも出す（limitBy: "NVDEC" / "transfer"）
    readonly property real decodeLimitFps: {
        const a = nvdecLimitFps, b = transferLimitFps
        if (a > 0 && b > 0) return Math.min(a, b)
        return a > 0 ? a : b
    }
    readonly property string limitBy: transferLimitFps > 0 && (nvdecLimitFps <= 0 || transferLimitFps < nvdecLimitFps) ? "transfer" : "NVDEC"

    // 段の 1 行: ラベル | バー（平均 / 持ち時間）| 平均 ms | 最大 ms
    //   inline component から外側の id（root）は参照しない（Qt 6.9 で解決できないことがある）ので、
    //   持ち時間は budget で受け取り、書式の関数も中に持つ
    component Stage: RowLayout {
        id: st
        property string label
        property var    v: ({})
        property real   budget: 0
        property real   labelWidth: 96   // 列幅（文字の大きさに合わせて HUD 側で決める）
        property real   valueWidth: 44
        readonly property real avg: (v && v.n > 0) ? v.avg : -1
        readonly property real mx:  (v && v.n > 0) ? v.max : -1
        function ms(x) { return x < 0 ? "—" : Number(x).toFixed(x < 10 ? 2 : 1) }
        function over(x) { return budget > 0 && x > budget }
        Layout.fillWidth: true
        spacing: 8
        Text { text: st.label; color: Theme.muted2; font.family: Theme.font; font.pixelSize: 12; Layout.preferredWidth: st.labelWidth; elide: Text.ElideRight }
        Rectangle {
            Layout.fillWidth: true
            Layout.preferredHeight: 6
            radius: 3
            color: Theme.border
            Rectangle {
                height: parent.height
                radius: 3
                width: st.budget > 0 && st.avg > 0 ? Math.min(1, st.avg / st.budget) * parent.width : 0
                color: st.over(st.avg) ? "#FF7A7A" : (st.avg > st.budget * 0.75 ? Theme.marker : Theme.accent)
            }
        }
        Text {
            text: st.ms(st.avg)
            color: st.over(st.avg) ? "#FF7A7A" : Theme.text2
            font.family: Theme.mono; font.pixelSize: 12
            horizontalAlignment: Text.AlignRight
            Layout.preferredWidth: st.valueWidth
        }
        Text {
            text: st.ms(st.mx)
            color: st.over(st.mx) ? "#FF7A7A" : Theme.faint
            font.family: Theme.mono; font.pixelSize: 11
            horizontalAlignment: Text.AlignRight
            Layout.preferredWidth: st.valueWidth
        }
    }

    // 収まりきらないとき（内訳を開いた・GPU が多い・小さなウィンドウ）は中をスクロールする（動画情報と同じ）
    //   高さは呼び出し側で min(implicitHeight, 表示できる高さ) にする
    Flickable {
        id: flick
        anchors.fill: parent
        anchors.topMargin: 12
        anchors.bottomMargin: 12
        clip: true
        contentWidth: width
        contentHeight: col.implicitHeight
        // 収まっているときはホイール・ドラッグを受けない（映像のズーム・パンに渡す）
        interactive: contentHeight > height + 1
        boundsBehavior: Flickable.StopAtBounds
        ScrollBar.vertical: ScrollBar { policy: flick.interactive ? ScrollBar.AlwaysOn : ScrollBar.AlwaysOff }

        ColumnLayout {
            id: col
            x: 14
            width: flick.width - 28 - (flick.interactive ? 8 : 0)   // スクロールバーと数字が重ならないように
            spacing: 6

            // 見出し: Performance / 画面に出た fps（目標）
            RowLayout {
                Layout.fillWidth: true
                Text { text: "Performance"; color: Theme.text; font.family: Theme.font; font.pixelSize: 13; font.bold: true; Layout.minimumWidth: implicitWidth }
                Text {
                    Layout.fillWidth: true; horizontalAlignment: Text.AlignRight; elide: Text.ElideRight   // 長くなってもはみ出さない
                    text: (perf.frozen ? "paused · " : "") + (perf.fps !== undefined ? Number(perf.fps).toFixed(1) : "—") + " fps"
                          + (perf.videoFps > 0 ? "  / target " + Number(perf.videoFps).toFixed(2) : "")
                    color: Theme.text2; font.family: Theme.mono; font.pixelSize: 12
                }
            }

            // 列見出し
            RowLayout {
                Layout.fillWidth: true
                spacing: 8
                Text { text: "ms / frame"; color: Theme.faint; font.family: Theme.font; font.pixelSize: 11; Layout.preferredWidth: root.labelW }
                Text {
                    Layout.fillWidth: true
                    text: root.budget > 0 ? "budget " + root.ms(root.budget) + " ms" : ""
                    color: Theme.faint; font.family: Theme.font; font.pixelSize: 11
                }
                Text { text: "avg"; color: Theme.faint; font.family: Theme.font; font.pixelSize: 11; horizontalAlignment: Text.AlignRight; Layout.preferredWidth: root.valW }
                Text { text: "max"; color: Theme.faint; font.family: Theme.font; font.pixelSize: 11; horizontalAlignment: Text.AlignRight; Layout.preferredWidth: root.valW }
            }

            // デコードはスレッドが待った時間（NVDEC の忙しさは下の使用率と上限 fps で見る）
            //   内訳があるときはクリックで開閉（▸ / ▾）
            Stage {
                label: (root.hasDecodeParts ? (root.showDecodeParts ? "▾ " : "▸ ") : "") + "Decode (wait)"
                v: root.perf.decode; budget: root.budget; labelWidth: root.labelW; valueWidth: root.valW
                TapHandler { enabled: root.hasDecodeParts; onTapped: root.showDecodeParts = !root.showDecodeParts }
                HoverHandler { enabled: root.hasDecodeParts; cursorShape: Qt.PointingHandCursor }
            }
            // その内訳（マルチタイルの GPU デコードのとき。CPU の実時間）。行の数は GPU の数で決まる
            Repeater {
                model: root.showDecodeParts ? (root.perf.decodeParts || []).length : 0
                delegate: Stage {
                    required property int index
                    readonly property var p: (root.perf.decodeParts || [])[index] || ({})
                    label: "  └ " + (p.label || "")
                    v: p
                    budget: root.budget; labelWidth: root.labelW; valueWidth: root.valW
                    opacity: 0.85
                }
            }
            Stage { label: "Convert (YUV→RGB)"; v: root.perf.convert; budget: root.budget; labelWidth: root.labelW; valueWidth: root.valW }
            Stage { label: "Filters";      v: root.perf.filter;  budget: root.budget; labelWidth: root.labelW; valueWidth: root.valW }
            Stage { label: "Display";      v: root.perf.display; budget: root.budget; labelWidth: root.labelW; valueWidth: root.valW }
            Stage { label: "Histogram";    v: root.perf.hist;    budget: root.budget; labelWidth: root.labelW; valueWidth: root.valW }
            Stage { label: "Waveform";     v: root.perf.wave;    budget: root.budget; labelWidth: root.labelW; valueWidth: root.valW; visible: player.waveVisible }
            Stage { label: "Upload (CPU)"; v: root.perf.cpu;     budget: root.budget; labelWidth: root.labelW; valueWidth: root.valW }
            // 圧縮転送（nvCOMP）のときだけ: 別 GPU での差分の前処理と圧縮
            Stage { label: "Compress"; v: root.perf.compress; budget: root.budget; labelWidth: root.labelW; valueWidth: root.valW; visible: root.nvdecs.length > 1 && (root.perf.xferRatio || -1) > 0 }
            // マルチ GPU デコードのときだけ: 別 GPU → メインメモリの転送（その GPU の時間。圧縮転送なら圧縮後のデータを送る時間）
            Stage { label: "Transfer"; v: root.perf.transfer; budget: root.budget; labelWidth: root.labelW; valueWidth: root.valW; visible: root.nvdecs.length > 1 }
            // 圧縮転送（nvCOMP）のときだけ: 表示用 GPU での取り込み・展開
            //   内訳（取り込み / nvCOMP の展開 / 差分戻し）はクリックで開閉
            Stage {
                label: (root.hasExpandParts ? (root.showExpandParts ? "▾ " : "▸ ") : "") + "Decompress"
                v: root.perf.expand; budget: root.budget; labelWidth: root.labelW; valueWidth: root.valW
                visible: root.nvdecs.length > 1 && (root.perf.xferRatio || -1) > 0
                TapHandler { enabled: root.hasExpandParts; onTapped: root.showExpandParts = !root.showExpandParts }
                HoverHandler { enabled: root.hasExpandParts; cursorShape: Qt.PointingHandCursor }
            }
            Repeater {
                model: root.showExpandParts && root.nvdecs.length > 1 ? (root.perf.expandParts || []).length : 0
                delegate: Stage {
                    required property int index
                    readonly property var p: (root.perf.expandParts || [])[index] || ({})
                    label: "  └ " + (p.label || "")
                    v: p
                    budget: root.budget; labelWidth: root.labelW; valueWidth: root.valW
                    opacity: 0.85
                }
            }
            Text {
                visible: root.nvdecs.length > 1 && (root.perf.transferGbps || -1) > 0
                Layout.fillWidth: true
                horizontalAlignment: Text.AlignRight
                wrapMode: Text.Wrap
                // 圧縮転送のときの速度は「元の大きさ ÷ 圧縮と転送の遅い方の時間」（圧縮で見かけの帯域が増えた分を含む）
                text: ((root.perf.xferRatio || -1) > 0 ? "ratio " + Number(root.perf.xferRatio).toFixed(2) + " · effective " : "throughput ")
                      + Number(root.perf.transferGbps).toFixed(2) + " GB/s"
                color: Theme.faint; font.family: Theme.mono; font.pixelSize: 11
            }

            Rectangle { Layout.fillWidth: true; Layout.topMargin: 2; height: 1; color: Theme.borderSoft }

            // 受け取り間隔（新しいフレームを upload した間隔。画面に出た間隔は下の「表示」）と推移。破線 = 持ち時間
            RowLayout {
                Layout.fillWidth: true
                Text { text: "Upload interval"; color: Theme.muted2; font.family: Theme.font; font.pixelSize: 12; Layout.minimumWidth: implicitWidth }
                Text {
                    Layout.fillWidth: true; horizontalAlignment: Text.AlignRight; elide: Text.ElideRight   // 長くなってもはみ出さない
                    text: root.ms(iv.n > 0 ? iv.avg : -1) + " ms  max " + root.ms(iv.n > 0 ? iv.max : -1)
                    // 平均が持ち時間を超えている = 目標の fps が出ていない（赤）、最大だけ超えた = 時々カクつく（橙）
                    color: root.overIv(iv.n > 0 ? iv.avg : -1) ? "#FF7A7A"
                         : root.overIv(iv.n > 0 ? iv.max : -1) ? Theme.marker : Theme.text2
                    font.family: Theme.mono; font.pixelSize: 12
                }
            }
            Sparkline {
                id: ivSpark
                Layout.fillWidth: true
                Layout.preferredHeight: 44
                capacity: root.histLen
                refValue: root.budget > 0 ? root.budget : -1
                maxValue: Math.max(root.budget * 2, peak * 1.1, 1)
                lineColor: Theme.accent
            }

            Rectangle { Layout.fillWidth: true; Layout.topMargin: 2; height: 1; color: Theme.borderSoft }

            // 画面に出たコマ（画面に入った合図の時刻）。upload しても表に入る前に上書きされると出ない
            //   表示間隔のばらつき（σ）が大きい = 間隔が一定でない（カクついて見える）
            Text { text: "Presented frames"; color: Theme.text2; font.family: Theme.font; font.pixelSize: 12; font.weight: Font.Medium }
            Stage { label: "Present interval"; v: root.pv;           budget: root.budget; labelWidth: root.labelW; valueWidth: root.valW }
            Stage { label: "Upload→present"; v: root.perf.latency; budget: root.budget; labelWidth: root.labelW; valueWidth: root.valW }
            RowLayout {
                Layout.fillWidth: true
                Text { text: "Jitter (σ)"; color: Theme.muted2; font.family: Theme.font; font.pixelSize: 12; Layout.minimumWidth: implicitWidth }
                Text {
                    Layout.fillWidth: true; horizontalAlignment: Text.AlignRight; elide: Text.ElideRight   // 長くなってもはみ出さない
                    // σ が持ち時間の 10% を超えたら橙、25% を超えたら赤
                    readonly property real sd: root.pv.sd !== undefined ? root.pv.sd : -1
                    text: root.ms(sd) + " ms"
                    color: sd < 0 || root.budget <= 0 ? Theme.text2
                         : sd > root.budget * 0.25 ? "#FF7A7A"
                         : sd > root.budget * 0.10 ? Theme.marker : Theme.text2
                    font.family: Theme.mono; font.pixelSize: 12
                }
            }
            // デコードしたのに画面に出さなかった枚数（累計。リフレッシュより速い再生でデコーダが捨てたコマも入る）/ 画面に出した枚数
            RowLayout {
                Layout.fillWidth: true
                Text { text: "Skipped / shown"; color: Theme.muted2; font.family: Theme.font; font.pixelSize: 12; Layout.minimumWidth: implicitWidth }
                Text {
                    Layout.fillWidth: true; horizontalAlignment: Text.AlignRight; elide: Text.ElideRight
                    text: root.skipTotal + " / " + root.shownTotal
                    color: root.skipTotal > 0 ? Theme.marker : Theme.text2
                    font.family: Theme.mono; font.pixelSize: 12
                }
            }
            // そのうち、処理したのに表に入る前に次のコマで上書きした枚数
            RowLayout {
                Layout.fillWidth: true
                Text { text: "  └ overwritten"; color: Theme.muted2; font.family: Theme.font; font.pixelSize: 12; Layout.minimumWidth: implicitWidth; opacity: 0.85 }
                Text {
                    Layout.fillWidth: true; horizontalAlignment: Text.AlignRight; elide: Text.ElideRight
                    text: root.overTotal
                    color: Theme.text2
                    font.family: Theme.mono; font.pixelSize: 12
                }
            }
            // 素材に元から無いコマ（時刻の抜け）。アプリが落としたものではない。あるときだけ出す
            RowLayout {
                visible: root.gapTotal > 0
                Layout.fillWidth: true
                Text { text: "Source gaps"; color: Theme.muted2; font.family: Theme.font; font.pixelSize: 12; Layout.minimumWidth: implicitWidth }
                Text {
                    Layout.fillWidth: true; horizontalAlignment: Text.AlignRight; elide: Text.ElideRight
                    text: root.gapTotal
                    color: Theme.text2
                    font.family: Theme.mono; font.pixelSize: 12
                }
            }
            Sparkline {
                id: presentSpark
                Layout.fillWidth: true
                Layout.preferredHeight: 44
                capacity: root.histLen
                refValue: root.budget > 0 ? root.budget : -1
                maxValue: Math.max(root.budget * 2, peak * 1.1, 1)
                lineColor: Theme.marker
            }

            // NVDEC の使用率と、そこから見たデコードの上限 fps（デコードが詰まっているかの目安）
            //   1 枚なら「NVDEC（表示 GPU）」、マルチ GPU デコードなら GPU ごとの値を並べる（例 GPU0 78% / GPU1 60%）
            //   上限は使用率がいちばん高い GPU で決まる。目標に近い（目標の 1.1 倍未満）ときは橙
            RowLayout {
                Layout.fillWidth: true
                visible: root.nvdec >= 0
                Text {
                    text: root.nvdecs.length > 1 ? "NVDEC" : "NVDEC (display GPU)"
                    color: Theme.muted2; font.family: Theme.font; font.pixelSize: 12
                }
                Text {
                    Layout.fillWidth: true
                    horizontalAlignment: Text.AlignRight
                    wrapMode: Text.Wrap   // GPU が多いと 1 行に収まらない
                    text: root.nvdecs.length > 1
                          ? root.nvdecs.map(d => "GPU" + d.id + "\u00a0" + d.dec + "%").join(" / ")   // GPU と値の間では折り返さない
                          : root.nvdec + " %"
                    color: Theme.text2; font.family: Theme.mono; font.pixelSize: 12
                }
            }
            // NVDEC の一部が遊んでいる GPU（1 タイル = 1 基なので、エンジン数より少ないタイルでは全基を使えない）
            Text {
                visible: root.idleNvdec.length > 0
                Layout.fillWidth: true
                wrapMode: Text.Wrap
                horizontalAlignment: Text.AlignRight
                // 例「NVDEC 1/2 engines in use: GPU3, 0, 1, 2」（使っている基 / 全基 が同じ GPU をまとめる）
                text: {
                    const g = {}
                    for (const d of root.idleNvdec) {
                        const k = d.tiles + "/" + d.engines
                        ;(g[k] = g[k] || []).push(d.id)
                    }
                    return Object.keys(g).map(k => "NVDEC " + k + " engines in use: GPU" + g[k].join(", ")).join("  ")
                }
                color: Theme.marker; font.family: Theme.font; font.pixelSize: 11
            }
            RowLayout {
                Layout.fillWidth: true
                visible: root.decodeLimitFps > 0
                Text { text: "Decode limit (est.)"; color: Theme.muted2; font.family: Theme.font; font.pixelSize: 12; Layout.minimumWidth: implicitWidth }
                Text {
                    Layout.fillWidth: true; horizontalAlignment: Text.AlignRight; elide: Text.ElideRight   // 長くなってもはみ出さない
                    text: "~" + Math.round(root.decodeLimitFps) + " fps" + (root.nvdecs.length > 1 ? " (" + root.limitBy + "-bound)" : "")
                    color: root.perf.videoFps > 0 && root.decodeLimitFps < root.perf.videoFps * 1.1 ? Theme.marker : Theme.text2
                    font.family: Theme.mono; font.pixelSize: 12
                }
            }
        }
    }
}
