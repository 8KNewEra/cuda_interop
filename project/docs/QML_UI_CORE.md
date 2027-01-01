# QML 版 UI のコア

CUDA + FFmpeg による GPU 専用の 8K / 16K タイル動画ビューア・エンコーダ（Qt 6.8 以降）の UI（Qt Quick）。
表示は D3D11（Qt Quick を D3D11 で描き、自前の DXGI スワップチェーンで出す）。GL は使わない（Widgets 版は 2026-12-10 に削除した）。
UI のクラス構成・スレッド・QML と C++ の約束ごと・画面ごとの実装・表示の 10bit・機能を足す手順・注意点をまとめる。
細部は各ファイル先頭のコメント（現状に合わせて更新済み）。

資料の一覧（`docs/`）

| 資料 | 内容 |
|---|---|
| `QML_UI_CORE.md`（これ） | UI: 構成・スレッド・QML と C++ の窓口・画面・表示の 10bit・手順・注意点 |
| `IMG_PROCESS_CORE.md` | 画像処理: VideoEngine の CUDA の資源、処理パスの計算、表示用の縮小と表示ツール、ヒストグラム、スポイト、画像保存 |
| `RENDER_CORE.md` | 描画（表示）: 表示の経路（D3D11・DXGI）、拍、表示のペース、組の輪、画面に出たコマの計測、診断 |
| `DECODE_CORE.md` | デコード: デコーダの選択、スレッドと受け渡し、AVI / CPU / NVDEC（1 タイル・マルチタイル・マルチ GPU）、YUV → RGBA。8 節がマルチ GPU デコードの詳細 |
| `ENCODE_CORE.md` | 書き出し: 出力の形、大きさとタイル分割、1 フレームの流れ、別 GPU への転送、NVENC とリング、音声 |
| `manual.html` | 利用者向けの操作マニュアル |
| `engineer_manual.html` | 開発者向けの概要（構成・データの流れ・計測の見方を 1 枚で） |

作業の約束・開発環境・今の状態と残りの作業は、`README_ALL.md`（最初に読む）。

---

## 1. 起動とビルド

- 表示は自前の DXGI スワップチェーン（`PresentHost`。`RENDER_CORE.md` 1.1）だけ。初期化に失敗したら理由をダイアログで出して終了する。
- 表示まわりの検証: `CUDA_VIEWER_LOG_FILE=<パス>`（ログをファイルへ。各行の先頭は CSV と同じ時計の ms とスレッド）と `RENDER_DEBUG=1`（描画まわりのログと CSV。中身と、動作を変える環境変数は RENDER_CORE.md の診断）。
  `CUDA_VIEWER_DECODE_CAP=0`（リフレッシュより速い再生のデコードの上限を使わない）。`CUDA_VIEWER_DECODE_SKIP=0`（表示に回らないコマも表示用 GPU へ送る。診断用）。`CUDA_VIEWER_DISPLAY_PRIO=0`（変換の CUDA ストリームを最高の優先度にしない。比較の計測用）。vsync は環境変数ではなく NVIDIA ドライバの「垂直同期」設定に従う（`RENDER_CORE.md` 2）。
  以前の Qt の窓の経路と一緒に `CUDA_VIEWER_PRESENT`・`QSG_RENDER_LOOP`・`CUDA_VIEWER_HEARTBEAT`・`CUDA_VIEWER_GL_SERIALIZE`・`CUDA_VIEWER_SWAP_FINISH`・`CUDA_VIEWER_PRESWAP_FINISH`・`CUDA_VIEWER_UPLOAD_AFTER_RENDER`・`CUDA_VIEWER_SWAP_EXCLUSIVE`・`CUDA_VIEWER_RENDER_DELAY` は削除した。
  中身は `RENDER_CORE.md` 2・8・9 章。
- ファイルを追加・削除したら **qmake を実行してから再ビルド**（`cuda_interop.pro`・`qml.qrc`・`qml/qmldir` の 3 か所に登録が要る。QML のフォルダと `import ".."` は 2.4）。
- Windows 専用のリンク: `nvml`、`pdh`（GPU の 3D / CUDA 使用率）、`dxgi` / `d3d11`（表示・表示の深さ。5 節）、`dwmapi`、`nvapi64`、`dbghelp` / `winmm`（GUI の止まりの診断）。
- CUDA カーネル（`cuda_kernels/*.cu`）は qmake の extra compiler で nvcc に通す。nvcc は同梱の
  `3rdparty/NVIDIAGPUComputingToolkit/CUDA/v13.0/bin` を優先、対象は sm_75 / 86 / 89 / 90 / 120。対象ファイルは `.pro` の `CUDA_SOURCES`。
  起動口は `src/imageprocess/cuda_imageprocess.cpp`（`cudaLaunchKernel`）。出力はビルドフォルダの `cuda_obj/debug|release/`。
- 外部ライブラリは `3rdparty/` に同梱（.pro の `THIRDPARTY_DIR`）: CUDA Toolkit（NVML の `nvml.lib` も）、`ffmpeg`、`gpuimg`、`nvapi`、`nvcomp`。
  実行時の DLL（各 bin/）は PATH か exe と同じフォルダに置く（nvCOMP の DLL はビルド後に exe の横へコピー）。
- 対象 GPU は NVIDIA のみ（CUDA 必須）。UI 上の GPU 名からは先頭の "NVIDIA " を省いている。

## 2. 全体構成

### 2.1 クラス

```mermaid
classDiagram
    direction LR
    class main_cpp["qmlapp.cpp"] {
        Qt Quick を D3D11 で（setGraphicsApi）
        context property 登録
    }
    class PlayerController {
        再生操作・範囲・ジャンプ
        画像処理の設定（filterParams）
        動画情報・GPU・性能 HUD
        デコード / fps / info スレッドの段取り
    }
    class VideoEngine {
        CUDA（GUI スレッドから積む）
        upload / renderToBack
        ヒストグラム・波形・スポイト・画像保存
    }
    class PresentHost
    class VideoItem
    class HistogramItem
    class WaveformItem
    class EncodeController
    class ScreenshotSettings
    class DecodeSettings
    class FilterKernel
    class MediaProbe
    class PerfMeter
    class WindowChrome
    class DisplayProbe
    class decode_thread
    class fps_thread
    class info_thread

    main_cpp --> PlayerController : "player"
    main_cpp --> WindowChrome : "chrome"
    PlayerController *-- VideoEngine
    PlayerController *-- EncodeController : "encoder"
    PlayerController *-- ScreenshotSettings : "shotSettings"
    PlayerController *-- DecodeSettings : "decodeSettings"
    PlayerController *-- "2" FilterKernel : gaussian / averaging
    PlayerController *-- MediaProbe : mediaInfo
    PlayerController --> decode_thread : ファイルごと
    PlayerController --> fps_thread : 再生の刻み
    PlayerController --> info_thread : GPU 使用率
    VideoEngine *-- PerfMeter
    main_cpp --> PresentHost : 表示の窓
    VideoItem ..> VideoEngine : syncFront / frontTexture
    HistogramItem ..> VideoEngine : frontHistogram
    WaveformItem ..> VideoEngine : frontWaveform
    DisplayProbe ..> PlayerController : 表示の深さ
```

- QML から見えるのは context property（3 節）と `CudaViewer 1.0` の `VideoItem` / `HistogramItem` / `WaveformItem`。
- `PlayerController` が窓口で、VideoEngine・各設定・各スレッドを持つ。

### 2.2 スレッド

```mermaid
flowchart LR
    subgraph GUI[GUI スレッド]
        QML[QML]
        PC[PlayerController]
        VE[VideoEngine<br/>CUDA を積む]
    end
    VC[VblankClock<br/>WaitForVBlank]
    VC -->|拍（onVblankTick。Queued）| VE
    VE -->|vblankDrawIssued・drawIssued・backFreed・framePresented| PC
    subgraph DT[デコードスレッド]
        D[decode_thread<br/>nvgpudecode / cpudecode]
    end
    FT[fps_thread<br/>再生の刻み]
    IT[info_thread<br/>NVML / PDH]
    AT[audio_decode<br/>再生の音声]
    ET[save_encode のワーカー<br/>タイルごと ＋ 音声]
    FT -->|fps_signal → processFrame| D
    D -->|send_decode_image（Queued）| PC
    PC -->|upload| VE
    PC -->|decode_please → receve_decode_flag| D
    IT -->|g_GPUInfo（infoTimer_ 0.5 秒で読む）| PC
    D --- AT
    VE -->|エンコード中| ET
```

- **GUI スレッド**: QML、PlayerController、VideoEngine（CUDA の変換と処理を積む）。
- **描画スレッドは無い**（`presenthost.*`）。UI と映像の描画（`QQuickRenderControl`。sync・`updatePaintNode` も）と Present も GUI スレッド。
  Qt Quick は swapchain と同じ D3D11 のデバイスで描く。engine は「裏」の組だけに書き、描画は「表」だけを読む。GPU 上の順序は
  共有フェンスで渡す（`D3D11FrameSync`。`RENDER_CORE.md` 1・6 章）。Present は待機ハンドルの合図（`QWinEventNotifier`）で次を描くので GUI スレッドは止まらない。
- **VblankClock**（`vblankclock.*`）: ウィンドウのモニターで `WaitForVBlank` を回し、vblank のたびに GUI スレッドへ拍を届ける（`RENDER_CORE.md` 2）。
- **デコードスレッド**: ファイルごとに作る（`start_decode_thread`）。受け渡しのハンドシェイクは `DECODE_CORE.md` 3.2。
- **fps_thread**: 目標 fps（素材の fps × 再生速度）で `processFrame` を叩く。エンコード中は切り離す（`set_fps_driving(false)`）。
- **info_thread**: GPU ごとの使用率（NVML ＋ PDH）を `g_GPUInfo` に書く。PlayerController が 0.5 秒ごと（`infoTimer_`）に読んで `infoChanged`。
- 性能 HUD は 0.5 秒ごと（`perfTimer_`。以前は 0.25 秒）に `PerfMeter::take` → `perfChanged`。
- 動画情報の推移グラフの記録は 1 秒ごとの `infoSampleTick`（`infoChanged` の 2 回に 1 回。以前は InfoPanel の QML の Timer）。
- 再生中（表示のペースの最中）はこの 3 つの通知（と性能 HUD の集計）を拍の描画を積んだ直後に寄せる（`VideoEngine::drawIssued`。`RENDER_CORE.md` 2）。
  映像のタイミング（拍の受け取り・描画）に UI の処理を重ねないため。

### 2.3 C++（`src/qmlui/`）

役割ごとのフォルダに分けてある（2026-12-24）。

**直下（起動など）**

| ファイル | 役割 |
|---|---|
| mediaprobe | FFmpeg でファイルの詳細情報を読む（プロパティ画面。別スレッド） |
| qmlapp | Qt Quick 版の起動（`QmlApp::prepare` / `run`）。Qt Quick の描画 API（D3D11）・vsync の方針、QML の読み込み、PresentHost の初期化（失敗したら理由を出して終了）と engine へのつなぎ（`connectEngineHooks`） |

**`player/`（QML の窓口）**

| ファイル | 役割 |
|---|---|
| playercontroller | QML の窓口（クラスは 1 つ。中身を下のファイルに分けている）。ここは構築・初期化・刻みと情報のスレッド |
| playercontroller_open | 開く・閉じる・前後の画像・連番の切り替え・レイヤー・後始末・準備 |
| playercontroller_present | コマの受け取り・表示のペース・UI の通知（`RENDER_CORE.md`） |
| playercontroller_playback | 再生操作・シーク・範囲・ジャンプ・速度・音量 |
| playercontroller_info | 動画情報・性能 HUD・GPU の使用率 |
| playercontroller_settings | 表示の切り替え・画像処理の設定・スクリーンショット・デコード設定 |
| playercontroller_encode | 書き出しの段取り |
| playercontroller_vram | VRAM 不足の扱い（`DECODE_CORE.md` 3.8） |
| vrsource | VR・立体の形式を決める（ファイルの記載・名前・縦横比・手で選んだもの）、「その他」の選択肢（`IMG_PROCESS_CORE.md` 8.2） |

**`engine/`（変換と処理）**

| ファイル | 役割 |
|---|---|
| videoengine | 1 フレームの処理（`IMG_PROCESS_CORE.md`）。変換（`DECODE_CORE.md` 5 節）、エンコードへの受け渡し |
| videoengine_present | 拍と描画の順番・画面に出たコマの計測（`RENDER_CORE.md` 1・8） |
| videoitem | `VideoItem`（映像表示・ズーム / パン）、`HistogramItem` |
| waveformitem | `WaveformItem`（波形モニターの線の画像を貼る） |
| displaytexture | 組のテクスチャ（D3D11 の RGBA16F を CUDA に取り込み、surface で書く） |
| videoengine_display | 映す範囲・表示用の縮小と表示ツール・描き直し（`IMG_PROCESS_CORE.md` 8） |
| videoengine_scope | ヒストグラムと波形モニター（`IMG_PROCESS_CORE.md` 9） |
| videoengine_ring | VideoEngine の組の輪（表・処理済み・裏・空き）。どの組に書くか、どのコマを表に入れるか、組の数（表示用 GPU の空きメモリで 2〜4）（`RENDER_CORE.md` 6） |
| videoengine_screenshot | 画像の保存（`IMG_PROCESS_CORE.md`） |

**`present/`（画面に出す）**

| ファイル | 役割 |
|---|---|
| windowchrome | フレームレスでもスナップ・影・角丸を残すための WM_NCCALCSIZE / WM_NCHITTEST 処理（Windows） |
| presenthost | 表示の窓。いつ 1 枚描いて出すか（待機ハンドルの合図・UI の変更・engine の拍）。`QQuickRenderControl` で見えない `QQuickWindow` を描く（`RENDER_CORE.md` 1） |
| vblankclock | ウィンドウのモニターの vblank の時刻と周期（`WaitForVBlank` の専用スレッド）。vblank ごとに GUI スレッドへ拍を届ける（`setTick`） |
| dxgiswapchain | 自前の DXGI フリップ型スワップチェーン（D3D11 デバイス・待ち行列 1 枚・待機ハンドル・描く先の canvas・Present・表示の統計） |
| d3d11framesync | 描画（D3D11）と engine の CUDA の順番（共有フェンス 2 本: wrote / drawn）と描画の GPU の時間（`RENDER_CORE.md` 1.4） |
| presenttimeline | 表示の実績（どの present がどの vblank に出たか）。映像のコマが予定の vblank に出たかを、前のコマとの vblank の差と予定の sync の差で判定する（`RENDER_CORE.md` 1） |
| quickinputforwarder | 見える窓の入力（マウス・ホイール・キー・フォーカス）を見えない `QQuickWindow` へ渡す |
| vblankmeasure | vblank の周期と VRR（可変リフレッシュ）の測り方（`RENDER_CORE.md` 2.1） |

**`settings/`（設定と書き出しの窓口）**

| ファイル | 役割 |
|---|---|
| encodecontroller | エンコード設定の値・制約・GPU 割り当て。`normalize()` で制約の連鎖を一括解決（`ENCODE_CORE.md`） |
| decodesettings | デコード設定（GPU ごとの重み・転送の圧縮。`DECODE_CORE.md` 8.1） |
| screenshotsettings | 画像保存設定（PNG / TIFF / JPEG / BMP、圧縮・品質・深さ・ディザ、VR の保存範囲） |
| filterkernel | 畳み込み係数（サイズ 3/5/7/9、σ、正規化、直接編集） |
| tonecurve | トーンカーブの点 ⇔ 文字列 ⇔ 256 段の表（単調 3 次補間、Fritsch–Carlson） |

**`diag/`（計測と診断）**

| ファイル | 役割 |
|---|---|
| perfmeter | 性能 HUD の計測（段ごとの GPU / CPU 時間） |
| sparklineitem | 推移グラフ `SparklineItem`（シーングラフの三角形で描く。`qml/controls/Sparkline.qml` の中身） |
| displayprobe | 画面に出るまでの深さ（モニター出力・画面合成・独立フリップ・NVIDIA Deep color。5 節） |
| guiactivity / guistallwatch | 診断: GUI スレッドの主な処理の印 / GUI スレッドが止まったときの呼び出し履歴（`RENDER_CORE.md` 9） |
| recentsamples | 直近 N 個の測り値の百分位（表示の計測） |
| presenttrace | 診断（`RENDER_DEBUG=1` で `render_present.csv`）。Present ごとに、締め切りの vblank に出たか・遅れたならどの段で越えたか（描き始め / GPU の描画 / 画面に入るまで）を実測で分ける |
| gpumemlog | 全 GPU のメモリの使用量と空きを調べる（NVML。ログと、始める前の見積もりとの比べ） |
| gpufault | GPU の処理が止まった・失敗したのを見つける（`DECODE_CORE.md` 3.5） |

ほかに `src/main/main.cpp`（起動。ログのファイル出力、ドライバの設定の確認）、`src/main/fps_thread.*`、`src/info/info_thread.*`、
`src/info/logfile_control.*`（ini の読み書き）、`src/main/__global__.h`（`g_AppSettings` などの共有設定）。

### 2.4 QML（`qml/`）

役割ごとのフォルダに分けてある（2026-12-24）。フォルダの中のファイルは `import ".."` を書く。親の `qmldir` に全部の部品の名前と置き場があるので、
どのフォルダの部品も名前だけで使える（`Icon { }`・`Theme.text`）。書き忘れても**ビルドは通り**、起動時に「… is not a type」「Theme is not defined」になる。

**直下**

| ファイル | 役割 |
|---|---|
| MainView.qml | 画面の中身（ルートは `Page`）。タイトルバー（メニュー・表示トグル・ウィンドウボタン）/ 映像と重ね表示 / 操作パネル、ダイアログ、ショートカット。最小化・最大化・全画面・閉じるは `hostWindow`（見える窓）へ頼む |
| Theme | 色・フォント定数（シングルトン）。`seamColors` は C++ の `kSeamColors` と同じ順 |
| qmldir | 部品の名前と置き場の一覧 |

**`panels/`（画面の各パネル・ダイアログ）**

| ファイル | 役割 |
|---|---|
| ControlPanel / RangeBar | 下部の操作パネル（再生・ジャンプ・速度・音量・範囲）、再生位置＋範囲スライダー（載せている間・ドラッグ中は指している位置の時刻とコマ番号を吹き出しで出す。下の時刻は今出ている絵の時刻） |
| InfoPanel | 動画情報（左上）。基本情報 → 描画 fps → GPU ごとの使用率の推移 |
| PerfHud | 性能 HUD（左下） |
| HistogramPanel / WaveformPanel / ZoomNavigator | ヒストグラム、波形モニター（ヒストグラムの上。縦に入らなければ左）、ズーム位置 |
| MainView の `styleToolTip` | ツールチップの見た目と位置（項目のすぐ上。ヘッダーのように上に入らない項目だけ下に出し、`chrome.cursorHeight()` = Windows のポインターの大きさの分だけ空ける）。アプリ中の `ToolTip` は 1 つの部品の使い回しなので、ここだけで全部に効く |
| FilterPanel | 右ドロワー（ヘッダーの「映像設定」）。説明はツールチップだけに出す。タブ「画像処理」「表示ツール」「モニター」。各 *Params.qml を並べる |
| EncodePanel / DecodePanel / ScreenshotPanel / PropertiesPanel | 画面全体に重ねるダイアログ |
| AlphaChip | 透明な画像の背景の選択（市松・黒・白・無視） |
| LayerChip | EXR のレイヤーの選択（2 つ以上あるときだけ） |
| TurnChip | 回転・反転（`player.turnView`。`IMG_PROCESS_CORE.md` 8.1） |

**`params/`（画像処理・表示ツールの項目。FilterPanel に並ぶ）**

| ファイル | 役割 |
|---|---|
| ImageAdjustParams / ColorParams / ToneCurveParams | 画像補正 / 色補正 / トーンカーブ |
| KernelParams / KernelEditor | ガウシアン・平均化の設定と係数の表示・直接編集 |
| PeakingParams | ソーベル（エッジのみ / ピーキング） |
| CompareParams / ChannelParams / TileSeamParams / EyedropperParams / ZebraParams | 表示ツール |
| MonitorParams | 「モニター」タブの中身（素材の種類・Log と LUT・VR と立体・HDR 素材の表示モード・明るさの基準。`RENDER_CORE.md` 1.5・1.6、`PLAN_HDR.md` 8） |

**`controls/`（汎用の部品）**

| ファイル | 役割 |
|---|---|
| AlertDialog | 警告・エラーの知らせ（`player.alertRequested`。4.9） |
| Sparkline | 推移グラフ（動画情報・性能 HUD・エンコード設定で共用）。中身は C++ の `SparklineItem`（`CudaViewer`）。Canvas は使わない（8 節）。点は `values` に丸ごと渡すか、`append` で新しい点だけ足す（性能 HUD。最大は `peak`） |
| MiniSlider / NumberSpin / ValueRow / Segmented / Select / ColorSwatches / ToggleSwitch / Icon / IconButton / ChipButton / AppMenu / AppMenuSeparator | 共通部品 |

## 3. QML と C++ の約束ごと

### 3.1 context property

| 名前 | 実体 | 主な中身 |
|---|---|---|
| `player` | PlayerController | 状態（`fileOpen` / `playing` / `controlsEnabled` …）、位置と範囲、表示トグル、画像処理、情報、操作の `Q_INVOKABLE` |
| `encoder` | EncodeController | エンコード設定の値・選択肢・GPU 表・進捗、`setValue(key, v)` / `start()` / `cancel()` |
| `hmd` | HmdOutput | HMD への表示の `on`（次の起動でも覚える）・`busy`（終わりの途中）・`status`・`rayDown`（レーザーの角度）（`RENDER_CORE.md` 10） |
| `audioRoute` | AudioRoute | HMD に映している間の音の出力先 `hmdOutput` と、その候補 `options`（`RENDER_CORE.md` 10.1） |
| `hmdLibrary` | HmdLibrary | HMD のファイル一覧。登録フォルダ `folders`・`addFolder()`・`removeFolder(i)`（`RENDER_CORE.md` 10.2） |
| `decodeSettings` | DecodeSettings | GPU ごとの重み、転送の圧縮、`apply(reopen)` / `cancel()` |
| `shotSettings` | ScreenshotSettings | 画像保存の形式・圧縮・品質・深さ・ディザ |
| `chrome` | WindowChrome | タイトルバーのドラッグ・最大化など、マウスポインターの高さ（Windows） |

`player.gaussianKernel` / `player.averagingKernel`（FilterKernel）、`player.mediaInfo`（MediaProbe）は子オブジェクトとして渡す。

### 3.2 通知の分け方（PlayerController）

| シグナル | 対象 |
|---|---|
| `stateChanged` | ファイル・再生状態・操作可否・エンコード中など |
| `frameChanged` | 再生位置（エンコード中は出さない。毎フレームの描き直しで NVENC と GPU を取り合うため） |
| `rangeChanged` / `jumpChanged` / `speedChanged` / `volumeChanged` | 範囲 / ジャンプ量 / 再生速度 / 音量 |
| `displayChanged` | 表示トグル（情報・ヒストグラム・波形・性能 HUD）、波形の種類 |
| `filterChanged` | 画像処理・表示ツールの ON/OFF と値（`filterParams`、`curves`） |
| `infoChanged` / `histogramChanged` / `perfChanged` / `pickChanged` | 動画情報と GPU / ヒストグラム / 性能 HUD / スポイト |

- 細かい値は個別のプロパティにせず `QVariantMap`（`filterParams` / `videoInfo` / `perf` / `pick`）でまとめて渡し、書き込みは
  `setFilterParam(key, v)`（エンコード設定は `encoder.setValue(key, v)`）。キーを足すときは読み（`filterParams`）と書き（`setFilterParam`）をそろえる。
- 設定の本体は `g_AppSettings` / `EncodeSettings` / `g_GPUInfo`（`__global__.h`）。QML 側は値を持たない（表示用の一時状態だけ）。
  画像処理の値を変えたら `engine_->filter_change_flag = true`（次の描画で処理パスの値を作り直す）。
- ini（`setting.ini`）は起動時に読み、終了時に `logfile_control` のデストラクタがまとめて保存する（画像処理は `[Filter]`、
  エンコードは `[Encodesetting]`、画像保存は `[Screenshot]`、デコードは `[Decode]`、GPU ごとの重みは GPU のグループ）。

### 3.3 ダイアログの開閉

- 開く: QML が `player.openEncodeSettings()` など → C++ が準備して `opened` / `encodeSettingsOpened` → `MainView.qml` の `Connections` が
  `win.xxxOpen = true`。閉じる: 設定オブジェクトの `closed` で false。
- `win.modalOpen`（エンコード設定・画像保存設定・プロパティ・デコード設定のどれか）の間は、ヘッダーとショートカットを止める。
- エンコード設定を開いている間は、後ろの画面を 1 枚のテクスチャに焼いて固定（`ShaderEffectSource live:false, hideSource`）。

## 4. 画面

### 4.1 メイン画面（MainView.qml）

```
タイトルバー  … ファイルメニュー（開く・保存〈書き出し〉・閉じる・プロパティ・デコード設定・全画面）、表示トグル（情報・ヒストグラム・波形・性能）、ウィンドウボタン
映像（VideoItem）
  ├ 重ね表示: 動画情報（左上）、ヒストグラムと波形（右下）、性能 HUD（左下）、ズーム位置
  │    縦に両方入らなければ性能 HUD を動画情報の右に並べ、横にも入らなければ縦に分け合う（MainView の `panelsBeside`・`panelsShare`）
  │    上の中央の知らせは、左右のパネルを避けて置く（`noticeX`）
  ├ タイル境界の線と番号（tileGrid）、拡大時の画素グリッド（pixGrid）
  ├ スポイトの枠と値（eye）、比較表示のラベルと境目のドラッグ（cmpLabels）
  └ エンコード中の表示（encText）
操作パネル（ControlPanel）… 再生 / 逆再生 / 停止、ジャンプ（秒 / コマ / 番号）、範囲（[ ]）、速度、音量、画像保存、位置＋範囲スライダー（RangeBar）
右ドロワー（FilterPanel）… 画像処理 / 表示ツール / モニター
ダイアログ … EncodePanel / ScreenshotPanel / DecodePanel / PropertiesPanel / AlertDialog（一番上）
```

- 映像（VideoItem）: engine の表の組（`frontTexture()`。D3D11 の RGBA16F。sync の最初に `syncFront` で出してよいコマを表へ入れる）を
  QRhiTexture（`createFrom`）で包むだけ（コピーなし。実体は engine が持つ。テクスチャが変わったときだけ包み直す: `DisplayTexture::id`）。
  組のテクスチャは表示の大きさで、映す範囲だけが入っている（`setView` で engine に頼む。`IMG_PROCESS_CORE.md` 8）。新しい範囲のコマが来るまでは
  表のコマの範囲から読み替えて貼る。左 / 中ドラッグ = 移動、ホイール = 拡大縮小（カーソル位置固定）、ダブルクリック = 等倍、最大 1 画素 = 32px。
  VR の見回す形式では、枠いっぱいに映し、ドラッグ = 見る向き、ホイール = 画角、ダブルクリック = 正面（`IMG_PROCESS_CORE.md` 8.2）。回転・反転、タイルの線、画素グリッドは出さない。
  貼る前に表のコマを engine が書き終えるのを GPU で待つ（`waitFrontWritten`。`RENDER_CORE.md` 1.4）。
  - **表示枠は画面の物理画素の格子に合わせる**（`videoRect` → `snapToPixels`）。アスペクト比を保って中央寄せした枠の左上と大きさを、
    item の画面上の位置も含めて物理画素の整数に丸める（アスペクト比の誤差は 0.5px 以内）。engine に頼む大きさ（`pushView`）・貼る範囲
    （`updatePaintNode`）・QML の重ね物（`videoRect` プロパティ）は同じ枠から作る。止まっているときは整数の位置・同じ大きさで Nearest で貼る
    （画面の画素の中心がテクスチャの画素の中心に重なる）。ズーム・パンの直後の読み替え中だけ Linear。
    窓の倍率・画面上の位置が変わったとき（`itemChange`）も枠が変わるので `viewChanged` を出す。
  - 経緯（2026-12）: 枠を丸めていなかったころ、画像処理のパネルを開くと映像に細い縦線がチラついた（タイル境界ではない所。ウィンドウ
    サイズで長さが変わり、ズーム・一時停止で見えなくなる）。item が論理 (13, 61) × 1.5 = 物理 (19.5, 91.5) にあり、中央寄せの小数も
    足されて、枠の左端がちょうど 0.5px の位置、大きさは 1:1（差 0.5px 未満）で Nearest だった。画面の画素の中心がテクスチャの画素の
    境目にかかり、GPU の座標の誤差で同じ列を 2 回拾う所が 45px ごとの縦線の切れ端になっていた（スクショで隣と同じ色の列を数えて確認）。
    パネルを閉じると高さが 0.5px ずれて Linear になり、全体が半画素ぼけていた。貼る範囲とテクスチャ側の範囲を一時的にログに出して確かめ、
    丸めた後は両方とも消えた。
    表示用の縮小の読みの数（`IMG_PROCESS_CORE.md` 8）を疑って増やす・縮小版を変換で一緒に作る試作もしたが、この縦線とは関係なかった。
    なお、縮小の読みが 1 回だと 2〜4 倍の縮小で細かい模様がチラつく別の問題があり、こちらは読みの数の既定を上げて直した（同 8 節）。
- ファイルのドロップで開ける（`isSupportedFile` で判定）。見える窓に来たドロップは QuickInputForwarder が見えない QQuickWindow へ渡し、
  いつも「コピー」と答える（「移動」と答えると、渡した側が元のファイルを消すことがある）。
- 起動時に渡されたファイル（エクスプローラーの「プログラムから開く」・exe へのドロップ・コマンドライン）は、窓が出てから `openFile` で開く
  （`main.cpp` の `takeStartupArgs` → `QmlApp::run`）。このとき（と `--hmd` のとき。`RENDER_CORE.md` 10.6）だけ作業フォルダを exe のフォルダへ移す: `setting.ini` とログは作業フォルダに置くので、
  そのままだと開いたファイルのフォルダに作られる。
  - **動いている窓があればそこで開く**（`src/main/openrequest.h`。2026-12-23）: 窓ごとに VRAM を数 GB 使うので、開くたびに窓を増やさない。
    起動した直後（ログ・GPU の準備より前）に、印の付いた窓を手前から順に探して WM_COPYDATA でパスを渡し、受けた窓があればそのまま終わる。
    書き出し中（設定を開いている間も）・GPU のエラーの後の窓は断るので（`requestOpen`）、次の窓か新しい窓で開く。
    いくつも選んで開くと同時に起動するので、最初のプロセスの窓ができるまでほかは mutex で待つ（最後に渡されたものが残る）。
    ファイルなしで起動したときは、いつも新しい窓。
- 透明度のある画像では操作パネルに「背景」（`AlphaChip.qml`。`player.hasAlpha` / `alphaBackground`）を出す。計算は `DECODE_CORE.md` 4.1。
- HDR 素材の表示モードはここには出さない（タイムラインをすっきりさせるため。右ドロワーの「モニター」タブと D キー: 4.2）。
- **1 枚の画像**（`player.stillImage`。2026-12-23）: 操作パネルは時間・スライダー・ジャンプ・再生ボタン・速度・音量を隠し、名前と大きさ・前後の画像への
  移動（`openNeighbor`。← →）・「連番 / この 1 枚」（`canSwitchSequence` のときだけ）・画像保存を出す。動画情報は再生に関する行を隠す。書き出しは使えない。
  開いている途中（`player.opening`）も同じ見た目のままにして、移動のたびに切り替わらないようにする。
- 自動で連番になったときの知らせ（`seqNotice`。6 秒。マウスを載せている間は消えない）。境目の決め方は `DECODE_CORE.md` 4.6。

### 4.2 画像処理パネル（FilterPanel）

- **画像処理タブ**（映像そのものを変える。ヒストグラム・画像保存・エンコードに入る）: 画像補正、色補正、トーンカーブ、ガウシアン、ソーベル、平均化。
- **表示ツールタブ**（画面表示だけ。ヒストグラム・画像保存・エンコードには入らない）: 比較表示、チャンネル表示、タイル境界チェック、スポイト、ゼブラ。
- **モニタータブ**（`MonitorParams.qml`）: 開いている素材を画面にどう出すか。動かすとすぐ映像に効く。関係のある項目だけを出す。
  説明は常には出さず、マウスを載せたときのツールチップにする（`Segmented` の `options[].tip` と、項目名の `tip`）。項目名の右に今の値を出し、手で変えていれば警告色。
  常に出す注意は、Dolby Vision とモニターの HDR がオフのときだけ。並びは表の順（素材の種類は、選ぶと下の項目が入れ替わるので、ボタンが動かないよう一番上）。
  | 項目 | 出すとき | 効く所 |
  |---|---|---|
  | 素材の種類（自動・SDR・PQ・HLG） | いつも（浮動小数・透明度つきの画像では押せない） | 全部。今のファイルだけ |
  | 色域（自動・BT.709・P3・BT.2020） | いつも | 画面、HDR 素材の保存・書き出し、SDR のエンコードの印。今のファイルだけ |
  | 表示（モニターに合わせる・そのまま・SDR で表示） | HDR 素材 | 画面 |
  | モニターの最大輝度（自動・手動） | HDR で出していて「モニターに合わせる」 | 画面 |
  | ピーク輝度（シーンごと・動画全体）と、追従時間 | HDR 素材 | 画面、SDR での保存・書き出し |
  | トーンマッピング（BT.2390・Spline） | HDR 素材 | 画面、SDR での保存・書き出し |
  | 色域外の色（色相を維持・クリップ） | HDR 素材、HDR がオフのモニターで広い SDR | SDR で出す画面、HDR 素材の SDR での保存・書き出し |
  | HDR 化（オフ・オン。D キー）と強さ | SDR 素材のとき。モニターの HDR がオフなら選べない（理由を右に出す） | 画面（`RENDER_CORE.md` 1.10） |
  | 画面のガンマ（そのまま・2.2・2.4） | SDR で出しているとき | 画面 |

  SDR 素材の原色が P3・BT.2020 のとき、どう出しているかは動画情報の Color の行に出る。正しく出せない Dolby Vision も、ここと画面の上の知らせ（`dolbyNotice`）で伝える。式は `RENDER_CORE.md` 1.5〜1.9、素材の種類と色の範囲は `PLAN_HDR.md` 2。
- 画像処理タブの上に「再生中のフィルタ」（品質重視 / 速さ重視。`player.filterFast`）。品質重視で再生が間に合わないと、欄の下に注意が出て（`filterSlow`）、
  映像の上に「速さ重視にする」ボタン付きの知らせが出る（`filterSlowNotice`）。中身は `IMG_PROCESS_CORE.md` 5.7。
- 処理の中身・設定値とカーネルの値の対応は `IMG_PROCESS_CORE.md` の 5〜10 節。
- 共通仕様: 大項目が OFF の間は小項目を触れない。スライダーのダブルクリックで既定値。係数の直接編集は保存しない（サイズ・σ・正規化だけ ini に残る）。
- トーンカーブの編集画面は C++ の表（`player.curveLut(ch)`）をそのまま描く。点は `setCurvePoints(ch, [{x,y},...])`。
- 比較表示の境目は画面上でドラッグ（0.1% 単位）。タイル境界の線と番号は QML が描く（段差の強調と、VR・立体の線は表示用の縮小のカーネル）。

### 4.3 動画情報（InfoPanel）

- 基本情報: ファイル名・デコーダ・デコード方式（マルチ GPU なら Decode GPU の行）・解像度・**Bit Depth**（例 `10bit 4:2:0 · PQ`）・
  **Color**（色をどう読んで、どう出しているか。例 `HLG 1000 nit → HDR 603 nit`、`P3 (manual) → BT.709`。`PlayerController::colorText`。普通の SDR では出さない）・
  **Process/Render Depth**（例 `16bit / 10bit`、`16bit / 10bit → 8bit`。5 節）・fps・総フレーム・現在フレーム・**Audio**（例 `AAC LC · 48 kHz · 6ch → 2ch`）・**Vsync**（`On` / `On (adaptive)` / `Off` / `Fast Sync` ＋ ` · G-SYNC`。`RENDER_CORE.md` 2.5）。
  Bit Depth / Audio はファイルを開くとき `canUseGpuDecode` の中で一緒に読む（`srcPixel_` / `srcAudio_`）。
- 描画フレームレート: 実測 / 目標と直近 60 秒の推移（破線 = 目標、一時停止中は線が途切れる）。このアプリはコマを落とさず遅れるだけなので、取りこぼし数は出していない。
- GPU（表示用が先頭）: GPU 全体 / 3D / CUDA / NVDEC / MEM の推移（直近 60 秒）。
  - 3D・CUDA は Windows の PDH（タスクマネージャーと同じ値）。取れない環境は隠す。HAGS 有効時は CUDA の負荷が 3D に入るので、
    CUDA のエンジンが無ければラベルを「3D+CUDA」にする。GPU 全体 = 各エンジンの最大。
  - NVDEC / NVENC は NVML と PDH の大きい方（RTX 2070 で NVML が低く出たため）。
- 推移の記録は QML 側だけで持つ。ファイルを閉じた・別ファイルを開いたらクリア。入りきらないときは中をスクロール
  （収まっているときはホイールを映像のズームに渡す）。

### 4.4 性能 HUD（PerfHud.qml / PerfMeter。Ctrl+Shift+P・表示トグル「性能」）

- 映像の左下。表示は英語の用語（下の表）。段ごとの時間（直近 0.5 秒の avg・max ms）と Upload interval の推移（直近 300 フレーム、破線 = budget）、NVDEC 使用率。
- Presented frames: Present interval（画面に入った合図の間隔）・Upload→present・Jitter (σ)（budget の 10% 超で橙、25% 超で赤）・
  Skipped / shown（デコードしたのに画面に出さなかった枚数の累計 / 画面に出した枚数。ファイルごと）・└ overwritten（そのうち表に入る前に上書きした枚数）と Present interval の推移。
  リフレッシュより速い再生では、デコーダが送らずに捨てたコマも Skipped に入る（意図どおりの間引き）。
  Source gaps（あるときだけ出る）= コマの番号は飛んでいるが、デコーダからも出てこなかった枚数。番号は pts から作るので、素材の時刻に抜けがあると増える。
  アプリが落としたものではない。`VideoFrame::decode_seq`（デコードした順の通し番号）の差と番号の差を比べて分ける（`VideoEngine::onFrameShown`）。
  範囲の終わりから始めへ戻る（ループ）ときは、終わりまでと始めからの分だけを数える（`VideoEngine::frameStepSince`。以前は番号の差を
  そのまま使い、一周するたびに範囲の長さぶん増えていた）。
  数えるのは、前に出たコマと同じ安定した再生（`steadySession_`。順方向の再生が始まるたびに変わる）の中で描いたコマどうしだけ。
  逆再生から戻った直後に、逆再生中に描いたコマが画面に出ると、その番号の差を飛ばしとして数えていた。
  受け取り間隔が一定でも表示間隔がばらつけばカクついて見える。測り方は `RENDER_CORE.md` 8・9（CSV ログもそこ）。
- 段と測り方は `IMG_PROCESS_CORE.md` 13 節。デコード = `decode_thread::decode_time_ms`（`get_decode_image` の実時間）。
  GPU の結果は 4 フレームのリングで待たずに回収。
- `PlayerController::perf` は 0.5 秒ごと。持ち時間 = 1000 / (fps × 再生速度)。ON/OFF は ini `Info/perf_hud`。
  更新は安定して順方向に再生している間（`render_active_` かつ逆再生でない）だけ。シーク・コマ送り・一時停止・逆再生の間は直前の値のまま
  （`frozen`、見出しに「paused ·」）。ファイルを閉じたら消す。
- デコードの時間は「待ち」（NVDEC は先読みで並行）なので限界は分からない。NVDEC の使用率と基数から上限 fps の目安を出す。
  マルチ GPU デコードの行（圧縮 / 転送 / 展開、デコード待ちの内訳、上限の計算）は `DECODE_CORE.md` の 8.9。内訳は普段は畳む（行クリックで ▸ / ▾）。
- 行の名前（用語）:

  | 行 | 中身 |
  |---|---|
  | Decode (wait) | デコードスレッドが `get_decode_image` で待った時間（NVDEC は先読みで並行するので限界ではない）。内訳: Read / GPUn send・recv / Issue copies / Other |
  | Convert (YUV→RGB) | NV12 / P010 / YUV → RGBA の CUDA カーネル（`interop_stream` の CUDA イベント） |
  | Filters | 処理パス（全パス。CUDA イベント）。変換と一緒にかけた補正は Convert、速さ重視のフィルタは Display に入る |
  | Display | 表示用の縮小と表示ツール（比較・チャンネル・ゼブラ・タイル境界。CUDA イベント） |
  | Histogram | ヒストグラムの集計（CUDA イベント） |
  | Waveform | 波形モニターの集計（CUDA イベント。表示しているときだけ行を出す） |
  | Upload (CPU) | `VideoEngine::upload` 全体の CPU 時間（GUI スレッド。GPU 待ちを含む） |
  | Compress / Transfer / Decompress | マルチ GPU デコードの圧縮・転送・展開（内訳: Fetch / nvCOMP decompress / Delta decode + write） |
  | Upload interval | 新しいコマを upload した間隔（画面に出た間隔ではない） |
  | Present interval / Upload→present / Jitter (σ) | 画面に出たコマの間隔・upload から画面に入るまで・間隔の標準偏差 |
  | Skipped / shown・└ overwritten | デコードしたのに画面に出さなかった枚数の累計 / 画面に出した枚数。overwritten = 処理したのに出ずに上書きした枚数 |
  | Source gaps | 素材に元から無いコマの累計（あるときだけ） |
  | NVDEC / Decode limit (est.) | NVDEC の使用率と、そこから見たデコードの上限 fps（NVDEC-bound / transfer-bound） |

- 列幅は TextMetrics でその環境の文字幅から決める（最小 320）。文字の行の値は桁が一番多いときの見本で幅を決め、それでも足りなければ省略（…）する（桁が増えてもはみ出さない）。画面に収まらないときは縦スクロール。
- フレーム間隔の色は持ち時間の 5% 超えから（再生は fps に合わせて進むので、間隔 ≒ 持ち時間が正常）。
- inline component（Stage）は外側の id を参照しないよう、持ち時間を `budget` で渡している。

### 4.5 プロパティ（ファイル → プロパティ…、Ctrl+I）

- MediaProbe が別スレッドで FFmpeg から読み、MediaInfo 風のセクション（全般 / 映像 #n / 音声 #n / 字幕・その他）で表示。値は選択してコピー可。
- 「クリップボードにコピー」「名前を付けて保存…」（`<元の名前>_info.txt`）。

### 4.6 デコード設定（DecodePanel / DecodeSettings。ファイル → デコード設定…）

- GPU ごとの重み（0〜10）と転送の圧縮、連番画像のフレームレート（`seqFps`。`DECODE_CORE.md` 4.6）、
  連番の作業スレッド（`seqThreadsManual`。自動（`seqThreadsAuto` 本）か指定。指定のときは P コア・E コアの本数を NumberSpin で
  （`seqThreadsP`・`seqThreadsE`。0〜その種類のコアのスレッド数 `seqThreadsMaxP`・`seqThreadsMaxE`）。P / E に分かれていない CPU（`cpuHybrid` = false）は「コア」の 1 つだけで、
  E コアの欄は灰色で触れない。下に CPU の P / E のスレッド数（`cpuPCount`・`cpuECount`）を出す）。
  反映は次に開いたとき（「OK して開き直す」で今の位置から開き直す。タイル分割の動画か連番を開いているときに出る）。
  連番のフレームレートは、普通の動画を開いているときは選べない（`seqFpsEnabled`）。
- スライダーの吹き出し（`RangeBar` の `imageLabel`）: 連番のときは画像の番号も出す（`player.frameImageLabel`）。
- GPU が 1 基なら重みを変えられない（`weightsNote`）。表示用 GPU の重みは 1 以上（必ず 1 タイル以上を受け持つ）。
  今のファイルがタイル分割されていなくても変えられる（そのファイルは表示用 GPU だけでデコードし、重みは次に開くタイル分割の動画から使う）。
  使う GPU が 1 枚なら圧縮は「なし」表示。
- 中身は `DECODE_CORE.md` の 8 節。

### 4.7 エンコード設定（EncodePanel / EncodeController）

- 録画フォーマット → コーデックの順（コンテナで選べるコーデックが変わる）。制約（コーデック × タイル × B フレーム × 深さ）は `normalize()` が一括で解く。
- HDR 素材のときだけ「色」（元の動画に合わせる / SDR にする）を出す（`showColorMode`）。HDR のままなら H.264 は選べず、プロファイルは 10bit だけ（`ENCODE_CORE.md` 4.1.1）。
- トーンカーブの欄（`ToneCurveParams`）は、HDR 素材を開いている間は HDR 用のカーブ（別に保存）と nit の格子になる（`IMG_PROCESS_CORE.md` 5.5）。
- タイル分割は 1 タイルの幅・高さが偶数になるものだけ（`tileAllowed`）。奇数サイズの素材は情報欄に「○×○ で書き出します」（`sizeNote`）。
- マルチ GPU 表: 重み・タイル数と GPU ごとの使用率の推移（2×2: GPU 全体 | NVENC / 3D+CUDA | VRAM、直近 60 秒、開くたびにクリア）。
  表の下に転送の圧縮・差分（`xferUsed` が偽なら触れない）。
- エンコード中は進捗と速度（fps）を表示。閉じると、設定を開いた時点のフレームと再生状態へ戻る。
- 中身は `ENCODE_CORE.md`。

### 4.8 画像保存（ScreenshotPanel / ScreenshotSettings）

- 形式（PNG / TIFF / JPEG / BMP）、圧縮の強さ、TIFF の圧縮、JPEG の品質・色差、PNG / TIFF の深さ（10bit 動画のとき 16bit / 8bit）、ディザ。
- 保存は操作パネルのボタン（`player.screenshot()`）。中身は `IMG_PROCESS_CORE.md` 11 節。保存が終わるまで `controlsEnabled` を false にする（`win.busy`）。

### 4.9 警告・エラー（AlertDialog）

- `PlayerController::alertRequested(level, title, text)` を出すと、MainView が AlertDialog を出す（level は `warning` = 橙・`error` = 赤）。
  出している間に来たものは順番待ちにして、OK（Enter / Esc）で次を出す。出している間は `modalOpen`（ショートカットは止まる）。
  HMD に映しているときは、同じものを HMD の中にも出す（`RENDER_CORE.md` 10 の「知らせ」）。
- 書き出しを始められない理由は、AlertDialog ではなくエンコード設定の状態欄に出す（`ENCODE_CORE.md` 3。設定を変えたら消える）。
- 以前は QMessageBox（Windows 標準の白いダイアログ）で、アプリの配色と合っていなかった（2026-12-12）。
  画像保存の失敗（`VideoEngine::screenshotFailed`）もここに出す。
  QML が無い起動時のエラー（`qmlapp.cpp` の初期化失敗・`driverprofile.cpp` のドライバ設定の確認）は QMessageBox のまま。

## 5. 表示の 10bit（Process/Render Depth）

### 5.1 仕組み

- 表示の深さはスワップチェーンと canvas の形式（R10G10B10A2 / `CUDA_VIEWER_DISPLAY_BITS=8` なら R8G8B8A8）で決まる
  （`PresentHost::displayBits` → `PlayerController::setDisplayBits`）。組のテクスチャは RGBA16F（半精度）なので、10bit 経路の値は
  そのまま canvas まで届く。ウィンドウ表示でも SDR 10bit のまま出る（`tools/dxgi10_test` で確認）。
- 画面に出るまでの深さは `displayprobe.*` が読む:
  - モニター出力 = `IDXGIOutput6::GetDesc1().BitsPerColor`（`setOutputBits`）
  - 画面合成 = `DuplicateOutput1` の形式（SDR デスクトップは 8bit、HDR / 自動カラー管理なら FP16。`setCompositionBits`）
  - 全画面で合成を通るか = 描き直しても Desktop Duplication に新しいフレームが来なければ直接出している（独立フリップ。`setComposed`）
  - NVIDIA の「Deep color for 3D applications」（`OGL_DEEP_COLOR_SCANOUT`、既定で有効）: 有効なら OpenGL の 10bit ウィンドウは
    ドライバが合成の外で 10bit のまま出す（OpenGL 向けの名前だが、D3D11 の表示（自前の DXGI スワップチェーン）でも効く: 2026-12、ウィンドウ表示・SDR・画面合成 8bit で `ramp10_narrow.avi` の上半分が滑らかに見えることを確認。下の 5.2 の表は GL の表示の頃の結果）。公開 API で取れないので NVAPI の DRS でアプリのプロファイル → ベースプロファイルの順に読む
    （`nvDeepColorScanout`、`setDeepColorScanout`）。
  - 起動時・`screenChanged`・`visibilityChanged`・アクティブになったときに読み直す。
- 表示: Process/Render Depth = 処理（`engine_->highBitDepth()` で 16 / 8）/ 表示（min(色バッファ, 素材 10 / 8)）。
  `→ 8bit` は画面に出るまでの一番浅い段（合成を通るときの画面合成、モニター出力）が表示より浅いときだけ付ける。

### 5.2 実機の結果（RTX 5000 Ada、2026-11。表示が GL だった頃）

テスト動画（RGB 10bit、FFV1 / gbrp10le の AVI。CPU デコードの RGB の経路で値がそのまま入る）:
- `ramp10.avi`: 4096×4096、上半分 0..1023 の 1024 段（4px 幅）、下半分 256 段（16px 幅）。検証コマンドの段数を数える用
  `ffmpeg -f lavfi -i "nullsrc=s=4096x4096:d=1:r=30,format=gbrp10le,geq=r='if(lt(Y,H/2),floor(X/4),floor(X/16)*4)':g='(同)':b='(同)'" -c:v ffv1 -level 3 ramp10.avi`
- `ramp10_narrow.avi`: 4096×2160、256..358 の範囲で上半分 103 段（40px 幅）、下半分 26 段（160px 幅）。目で見比べる用
  （式を `256+floor(X/40)` / `256+floor(X/160)*4` に）

| 条件 | ② 色バッファ | ③ 画面合成 | 見た目（narrow） | Process/Render Depth |
|---|---|---|---|---|
| 8bit 起動（`CUDA_VIEWER_DISPLAY_BITS=8`） | 256 段・8bit 外 0% | 256 | 上下同じ縞 | `16bit / 8bit` |
| 10bit・全画面 | 1024 段・8bit 外 42%（3840px に縮小表示） | 読めない（直接出力でフレームが来ない） | 上が滑らか | `16bit / 10bit` |
| 10bit・ウィンドウ・SDR・出力 10bpc | 10bit | 256（8bit 形式） | 上が滑らか（Deep color） | `16bit / 10bit` |
| 10bit・ウィンドウ・自動カラー管理 or HDR | 980 段 | 980 段（FP16） | 上が滑らか | `16bit / 10bit` |
| 出力 8bpc（Deep color 有効） | （色バッファ 8bit になる） | — | 上下同じ縞 | `16bit / 8bit` |

- SDR のデスクトップ合成は 8bit。ウィンドウ表示で 10bit が出るのは NVIDIA の Deep color か、自動カラー管理 / HDR（合成が FP16）のとき。全画面は合成を通らない。
- 出力 8bpc にすると、ドライバは 10bit の色バッファを渡さない。
- スポイトの値は RGB（リミテッドレンジの YUV を 0..1023 に広げた値）なので、YUV の 1 段が RGB では約 1.17 段になり、6〜7 段に 1 回値が飛ぶ（正常）。
- Deep color をオフにした場合（NVIDIA Profile Inspector で `0x2097C2F6` を Disabled）は未確認。

## 6. 操作・状態

- 全画面（F11）でも、重ね表示（動画情報・ヒストグラム・波形・性能 HUD）は表示トグルの状態どおりに出す（タイトルバーと操作パネルは隠す）。
- ショートカット: Space（再生 / 一時停止）、← →（1 枚の画像: 前後の画像）、PageUp / PageDown（同じフォルダの前後の動画・画像）、R / Shift+R（右 / 左へ 90° 回転）、H / V（左右 / 上下反転）、D（HDR 素材の表示の切り替え。選んだものを少しの間だけ映像の下に出す）、F11（映像だけ全画面）、Esc（全画面解除）、Ctrl+O（開く）、Ctrl+I（プロパティ）、Ctrl+Shift+P（性能 HUD）。
  context は既定の `Qt.WindowShortcut` にする（`Qt.ApplicationShortcut` は使わない）。QML の窓は見えない QQuickWindow（`QQuickRenderControl` で
  PresentHost に描く）で、Qt Quick Controls の判定は ApplicationShortcut を「その item の窓が見えているか」で決め、見える窓（`renderWindow`）に
  置き換えないので一度も効かない。WindowShortcut は見える窓に置き換えて、その窓がアクティブかで決める（2026-11-29）。
- `win.busy` = ファイルを開いていて `controlsEnabled` が false（高精度シーク・画像保存などの重い処理中。デコードの `heavy_process_signal`）。
  busy 中に使えるのは「ファイルを閉じる」とウィンドウ操作だけ。復帰しない場合も「ファイルを閉じる」で抜けられる。
- `win.modalOpen` 中はヘッダーとショートカットを止める（3.3）。
- 再生中の判定（`renderActive`）は「pause でないフレームが数枚続いたら」。コマ送りでも 1 枚だけ pause でないフレームが来るため。
- 高精度シーク中は目標のコマが来るまで表示の番号を保持（`seek_hold_`、最長 10 秒）。

## 7. 機能を足す手順

### 7.1 画像処理・表示ツールを 1 つ足す

`IMG_PROCESS_CORE.md` の 14 節（設定 → 処理パス / 表示ツールのカーネル → PlayerController → *Params.qml → 登録 → 確認）。

### 7.2 ダイアログを 1 つ足す

1. C++: 設定オブジェクト（`QObject`。値は `Q_PROPERTY`、`opened` / `closed` シグナル、`apply` / `cancel`）を作り、PlayerController が持つ。
   `qmlapp.cpp` で context property に登録する。
2. QML: `XxxPanel.qml`（画面全体に重ねる。既存の ScreenshotPanel が小さい見本）。`MainView.qml` に置き、`Connections` で `win.xxxOpen` を開閉し、
   `modalOpen` の条件に足す。メニュー（`fileMenu`）に入口を足す。
3. 登録: `qml/panels/` に置いて `import ".."` を書き、`qml.qrc`、`qml/qmldir`（`XxxPanel 1.0 panels/XxxPanel.qml`）、`.pro`（C++ のファイル）に足して qmake。
4. 値を残すなら `logfile_control.cpp` に ini の読み書きを足す。

### 7.3 表示の値を 1 つ足す（動画情報・HUD）

- 動画情報は `PlayerController::videoInfo`（`QVariantMap`）にキーを足し、`InfoPanel.qml` で表示。更新は `infoChanged`（0.5 秒ごと）。
- 性能 HUD は `PerfMeter` に計測を足し（OFF の間は即 return すること）、`take()` の結果と `PlayerController::perf` のマップに足して `PerfHud.qml` に行を足す。

## 8. 実装上の注意（ハマりどころ）

- **inline component はファイル直下に置き、外側の id を参照しない**（Qt 6.9 で解決できないことがある）。外側を参照したい部品は Repeater か別ファイルにする。
- **Repeater に毎回新しくなる配列を直接渡さない**。`player.gpus` / `encoder.gpus` は更新のたびに新しい配列なので、model は台数（`length`）にして
  中身は `list[index]` から読む（行が作り直されてグラフがちらつくのを防ぐ）。
- 推移グラフは配列を作り直して代入する（中身を書き換えても変更通知が出ない）。
- **映像の上に重ねる部品で Canvas を使わない**。Canvas（Image ＋ Immediate）の JS とソフトウェア描画は GUI スレッドで動き、
  映像の受け取りと upload に割り込む（以前の Qt の窓で描画が GUI スレッドの basic だった頃は性能 HUD の 250ms 周期で表示がガタついていた。`RENDER_CORE.md` 8・9）。
  線や塗りはシーングラフのノード（`SparklineItem` が見本）で描く。
- `Item.scale` など既存プロパティ名と衝突する名前を付けない（NumberSpin は `factor`）。
- StyledText は空白が縮むので桁そろえは `&nbsp;`。
- 色は文字列＋opacity で扱い、`Qt.color()` は使っていない。
- エンコード中は `frameChanged` などを出さない（後ろの画面の描き直しが NVENC と GPU を取り合う）。終わったらまとめて 1 回通知する。
- `windows.h` を読む場所では `NOMINMAX`、`std::max` は `(std::max)` で書く（info_thread.cpp など）。
- ファイルは CRLF。
- 動作確認の代わりに手元で QML をモック（PySide6）で描画して確認してきた。新しめの Qt で入ったプロパティ
  （Icon.qml の `preferredRendererType` など）は古い Qt では読めないので注意。

## 9. 今後の候補（未着手）

- トーンカーブの背景にヒストグラム、カーソル位置の値表示
- スポイトのピン留め・記録
- ズーム表示を「1 画素 = ○px」に
- ベンチマークモード（性能 HUD は実装済み。一定区間の平均・最悪値・パーセンタイルを CSV に記録する機能は未）
- マルチ GPU デコードの続き（`DECODE_CORE.md` の 8.13）
- ディザ付きの画面表示（8bit の色バッファしか取れない環境向け。保存・書き出しのディザは対応済み）
- 2 ファイル比較
