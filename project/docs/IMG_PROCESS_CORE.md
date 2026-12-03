# 画像処理のコア（VideoEngine）

デコード結果が入力テクスチャに書かれてから、画像処理・表示ツール・ヒストグラム・スポイト・画像保存・エンコードへの受け渡しまで。
QML 版（`--qml`）の `VideoEngine` を中心に書く（Widgets 版 `GLWidget` は 15 節）。
入力テクスチャに書くまで（デコードと YUV → RGBA）は `DECODE_CORE.md`、エンコードは `ENCODE_CORE.md`、
画面（パネル・操作・設定の UI）は `QML_UI_CORE.md`。

## 1. 全体像

```mermaid
flowchart LR
    IN[入力テクスチャ<br/>RGBA8 / RGBA16<br/>CUDA が書く・上下逆]
    subgraph P[処理パス（ON のものだけ。fbo / tempfbo を交互に）]
        CC[colorcorrect<br/>画像補正・色補正・トーンカーブ] --> GA[gaussian<br/>ぼかし / シャープ化] --> SO[sobel<br/>エッジ / ピーキング] --> AV[averaging<br/>平均化]
    end
    FBO[fbo = 処理結果]
    D[表示専用パス zebra.frag<br/>比較 → チャンネル → ゼブラ → タイル境界]
    TMP[tempfbo]
    VI[VideoItem（画面）]
    IN --> CC
    AV --> FBO
    FBO --> D --> TMP --> VI
    FBO -->|表示ツールが無いとき| VI
    FBO --> H[ヒストグラム（GL のコンピュートシェーダ）]
    FBO --> S[画像保存（CUDA → gpuimg）]
    FBO --> E[エンコード（save_encode）]
    FBO --> K[スポイト 補正後]
    IN --> K2[スポイト 補正前 / 比較表示の補正前]
```

- **処理パス**（画像処理タブ）は映像そのものを変える。結果の `fbo` をヒストグラム・画像保存・エンコードが読む。
- **表示専用パス**（表示ツールタブ）は `fbo` を読んで `tempfbo` に描くだけ。`fbo` は変えないので、ヒストグラム・画像保存・エンコードには入らない。
- 表示は「表」の組の表示テクスチャ（`VideoEngine::frontTexture()`。表示ツールがあれば `tempTexture`、なければ `fbo`）を
  `VideoItem` がそのまま載せる（コピーしない）。組は 2 つあり、engine が書くのは「裏」（3.3）。

## 2. ファイル

| ファイル | 役割 |
|---|---|
| `src/qmlui/videoengine.*` | GL コンテキスト・テクスチャ・FBO、`upload`、`FBO_Rendering`、uniform の設定、ヒストグラム、スポイト、画像保存、エンコードへの受け渡し |
| `shaders/colorcorrect.frag` | 画像補正・色補正・トーンカーブ（1 パス） |
| `shaders/gaussian.frag` / `sobel.frag` / `averaging.frag`（＋ `*.vert`） | 畳み込み系の処理パス |
| `shaders/zebra.frag` | 表示専用パス（比較・チャンネル・ゼブラ・タイル境界）。名前に反してこの 4 つ全部 |

- シェーダは**実行時にファイルから読む**（`VideoEngine::initialize`。作業フォルダからの相対パス `../project/shaders/*`）。
  `.frag` を書き換えたらビルドは要らず、起動し直せば反映される。逆に、作業フォルダが変わると読めずに初期化が失敗する。
  colorcorrect / zebra は頂点シェーダに `averaging.vert` を使う。リンクは `Sobel_program` などの `QOpenGLShaderProgram`、
  描画で使う id と uniform の場所は `shader` 構造体（`Sobel_shader` …）と `cl_` / `xl_` に取ってある。
| `src/qmlui/filterkernel.*` | ガウシアン / 平均化の係数（サイズ・σ・正規化・直接編集） |
| `src/qmlui/tonecurve.*` | トーンカーブの点 ⇔ 文字列 ⇔ 256 段の表（単調 3 次補間） |
| `src/qmlui/playercontroller.*` | QML からの設定変更（`setFilterParam` ほか）→ `g_AppSettings` → `filter_change_flag` |
| `src/qmlui/videoitem.*` | `VideoItem` / `HistogramItem`（テクスチャをシーングラフへ） |
| `src/qmlui/perfmeter.*` | 段ごとの時間（性能 HUD） |
| `src/imageprocess/cuda_imageprocess.*` | CUDA カーネルの起動口（ヒストグラム・画像保存の変換など） |
| `cuda_kernels/histogram_8bit.cu` / `histogram_10bit.cu` | ヒストグラムの集計・統計・正規化（CUDA 版。QML 版は GL のコンピュートシェーダで集計し、これは使わない） |
| `cuda_kernels/encode_10bit.cu` | `rgba16_to_rgba8_tex`（10bit 経路の画像保存を 8bit にする） |
| `src/main/__global__.h` | `AppSettings`（画像処理・表示ツールの設定はすべてここ。ini の `[Filter]`） |
| `src/info/logfile_control.cpp` | ini の読み書き |

## 3. GL / CUDA の資源

### 3.1 コンテキストとスレッド

- `VideoEngine` は自前の `QOpenGLContext` ＋ `QOffscreenSurface` を GUI スレッドで持つ。Qt Quick とは `AA_ShareOpenGLContexts` で共有し、
  ここで描いたテクスチャを `VideoItem` / `HistogramItem` が `QSGOpenGLTexture::fromNative` で包んで表示する。
- **表示の経路: 自前の DXGI スワップチェーン**。部品は `presenthost.*`（いつ描いて出すか）、`dxgiswapchain.*`
  （スワップチェーン）、`gldxinterop.*`（GL ⇔ D3D11）、`quickinputforwarder.*`（入力）、起動とつなぎは `qmlapp.cpp`。見える窓は素の HWND で、自前のフリップ型
  スワップチェーン（R10G10B10A2、待ち行列 1 枚、待機ハンドル付き）で出す。Qt Quick は `QQuickRenderControl` で見えない
  `QQuickWindow` を **GUI スレッド**で描き、描く先は D3D11 のテクスチャ（`WGL_NV_DX_interop2` で GL のテクスチャとして登録）。
  描き終えたらバックバッファへコピーして Present。描画スレッドは無く、engine の GL の仕事と UI の描画は同じスレッドで順に積む。
  - なぜ: NVIDIA の OpenGL のウィンドウ表示は、ドライバ内部の DXGI の待ち行列（3〜4 枚。アプリから制御できず、どの vblank に出たかも
    分からない）を通っていた（PresentMon: PresentRuntime = DXGI、表示まで 56〜64ms）。重い処理（ガウシアン 9x9 ＋ 平均化）で表示の
    間隔が乱れ、UI の上に映像が出るちらつきもあった。全画面（独立フリップ）では起きない。自前のスワップチェーンなら待ち行列は 1 枚で、
    `GetFrameStatistics` で実際に出た vblank が取れる（`tools/dxgi10_test` で 10bit・待ち行列 1 枚・GL の受け渡し 1ms 未満を確認）。
  - 1 枚の流れ: 待機ハンドルの合図（前の絵が画面に入った）→ `polishItems` → `beginFrame` → `sync` → `render` → `endFrame`
    → unlock → `CopyResource` → `Present`。待機ハンドルは `QWinEventNotifier` で受けるので GUI スレッドは待たない。
  - engine への知らせ: `beforeRendering` / `afterRendering` → `noteBeforeRendering` / `noteAfterRendering`（`displayDoneFence`）、
    待機ハンドルの合図 → `onPresentShown`（前の絵が画面に入った。表示の計測と表示の統計）、Present の直後 → `notePresentIssued`
    （3.3 の「次のコマの upload」）。拍（`kickPresent`）の UpdateRequest は見えない `QQuickWindow` が受けて、描けるならその場で 1 枚描く
    （描けなければ次の合図で）。描画も engine の GL も GUI スレッドなので、CPU 側の排他は要らない（以前の swap の排他・GL の交互は削除した）。
  - 入力（マウス・ホイール・キー・フォーカス）は見える窓から見えない `QQuickWindow` へそのまま渡す。`QQuickRenderControl::renderWindow`
    で見える窓を返すので、Shortcut・カーソル・DPI・メニューの位置は見える窓に従う。
  - **電源管理モード（NVIDIA ドライバ）**: 既定の「最適電力」では、画面に出す処理（ここでは D3D11 のコピーだけ）が軽いと
    ドライバが表示用 GPU を「暇」と判断してクロックを下げる（2730 → 800 MHz 台、ビデオのクロック 2130 → 1185 MHz。
    NVML の理由 0x1）。CUDA・デコーダの仕事はこの判断に入らない。表示用 GPU のデコードが倍遅くなり、4 倍速が
    240 → 175 コマ/秒に落ちた。クロック固定・「パフォーマンス最大化を優先」で 240 に戻ることを確認（2026-11-26）。
    起動時に `DriverProfile::offerOptimization`（src/main/driverprofile.*）がこのアプリのプロファイルの値を確かめ、
    違えばダイアログで最適化を勧める（「はい」でプロファイルに書いて終了。反映は次の起動から。保存に管理者の権限が要るときは UAC の確認を出し、
    管理者の権限で自分自身を `--apply-driver-profile` で起動して書かせる。インストーラーからも同じ引数で呼ぶ）。ログ: `[driver]`・`[display] 電源管理モード`、
    10 秒ごとの `[pacing] … 表示用 GPU …: クロック`
  - 初期化に失敗したら（GL と D3D11 の GPU が違う、`WGL_NV_DX_interop2` が無い等）理由をダイアログで出して終了する（`qmlapp.cpp`）。
    対象は NVIDIA の GPU の Windows だけなので、以前あった Qt の窓の経路（`CUDA_VIEWER_PRESENT=qt`。`threaded` の描画スレッドで
    シーングラフを描いて swap。`Main.qml`）は 2026-11-27 に削除した。それに付いていた swap の排他（`CUDA_VIEWER_SWAP_EXCLUSIVE`）・
    GL の交互（`CUDA_VIEWER_GL_SERIALIZE`）・描画の前の upload の待ち・表示の検証（`display_verify`）も削除した。
- GPU 側の順序はフェンスで渡す（engine が書くのは裏の組だけ、描画が読むのは表の組だけ。3.3）。
  - engine → 描画: コマを描き終えたら、そのコマのフェンス（`makeFrameFence`。処理済みのコマが持つ）。表に入れたら `frameFence_` になり、
    sync で `glWaitSync`（`waitFrameFence`）。
  - 描画 → engine: 描くたびに `displayDoneFence`（`afterRendering` = Present の前。`noteAfterRendering`）。
    Qt 6 の OpenGL（RHI）は描画をためて endFrame でまとめて GL に出すので、`beginExternalCommands` でこのフレームの描画を先に GL へ
    出させてから置く（囲まずに置くとフェンスがフレームの描画より前に入ってすぐ通り、engine が描画の読んでいる組へ次のコマを書いて、
    ウィンドウの一部が抜けたり前のコマが出たりしていた）。表から外した組の空きのフェンス（`SpareSlot::freeFence`）になり、
    engine はその組を裏にして書く前に待つ（`backFreeFence_` → `waitBackFree`。GPU 側で待つので CPU は止まらない）。
    画面に入った後に張ると、フェンスが画面の切り替え（次の vblank）まで終わらない。engine の GL の処理がそれを待ち、次の upload の
    CUDA の map（GL の完了を待つ）で GUI スレッドが vblank まで止まって、コマの受け取りが 2 vblank 遅れデコードの刻みを取りこぼしていた
    （以前の Qt の窓で、60fps の素材が 55fps）。
- CUDA は `interop_stream`（変換・画像保存のコピー）。ヒストグラムは CUDA を使わない（GL のコンピュートシェーダ。9 章）。
  `interop_stream` は最高の優先度で作る（`displayStreamPriority`。`CUDA_VIEWER_DISPLAY_PRIO=0` で既定）。
  `interop_stream` は、デコーダが「読み終えた」印（`VideoFrame::consumed`）を付けたコマでは non-blocking、付いていなければ blocking
  （`setInteropNonBlocking`。理由と枠の使い回しは `DECODE_CORE.md` 5.3）。変換の後に `consumed` を記録する。

### 3.2 テクスチャと登録

| 資源 | 形式 | CUDA の登録 | 用途 |
|---|---|---|---|
| `inputTextureID` | RGBA8 / RGBA16 | `cudaResource1`（SurfaceLoadStore） | 変換カーネルが surface で書く。比較表示・スポイトの「補正前」 |
| `fbo` / `fboTextureID` | 同じ | `cudaResource2`（ReadOnly）、`cudaResource_screenshot`（ReadOnly） | 処理結果。ヒストグラム・画像保存・エンコード・スポイト「補正後」（2 組。3.3） |
| `tempfbo` / `tempTextureID` | 同じ | — | 処理パスのピンポン、表示専用パスの出力（2 組。3.3） |
| `curveTexID` | 1D、RGB32F × 256 | — | トーンカーブの表（ユニット 2） |
| `vbo_hist` | 頂点バッファ | — | ヒストグラムの線（コンピュートシェーダが SSBO として書く） |
| `histFbo` | RGBA8 | — | ヒストグラムのプロット（`HistogramItem` が表示。2 組。3.3） |
| `d_cudaScreenshot` | `cudaMallocPitch`、4 / 8 バイト/画素 | — | 画像保存のコピー先 |

- 形式は経路で決まる（8bit 経路 RGBA8、10bit 経路 RGBA16。4.1）。大きさか経路が変わると `upload` が作り直す
  （`initCudaTexture` / `initTextureCuda`（裏の組だけ）/ `initCudaScreenshot` / `setShaderUniform` / `initCudaHist`）。
- CUDA のテクスチャ / surface オブジェクトは、使い終わる前に消さないよう「退役リング」（`inputSurfRetire` / `fboTexRetire` / `histTexRetire`）で
  ストリームの完了を待ってから破棄する。
- GPU 上で同時に処理中のフレームは 2 まで（`kMaxFramesInFlight`。`frameDone` イベント）。

### 3.3 表示の組（2〜4 組の輪。表・処理済み・裏・空き）

- 表示に使う組（`Slot`）= `fbo` / `fboTextureID` / `tempfbo` / `tempTextureID` / `cudaResource2` / `cudaResource_screenshot` /
  `histFbo` / `histTextureID` / `histSize_`。**メンバ変数が指すのが「裏」**（engine が今書いている組）、`front_` が「表」（描画が貼る組）、
  `ready_` が「処理済み」（書き終えて表を待つコマ。出す順）、`spare_` が「空き」（`videoengine_ring.cpp`）。
  - **組の数**: ファイルを開いて最初のコマ（デコーダの枠などを確保した後）で、表示用 GPU の空きメモリ（`cudaMemGetInfo`。GL のテクスチャも
    数える。`retireGl` でまだ消していない分は足す）から決める（`rebuildRing` / `decideRingSize`）。全体の 1 割は残し（ドライバ・画面合成と、
    後から確保するエンコード・画像保存などの分）、2〜4 組。足りない分はその場で作る（再生の途中で 1GB 単位の確保をしない）。
    ログ: `[VideoEngine] 処理済みのコマの組: N 組（…）`。1 組 = fbo ＋ tempfbo（16K の RGBA8 で約 0.5GB、RGBA16 で約 1.1GB）。
  - **なぜ 3 組以上か**: 組が表と裏の 2 つだけだと、次のコマは「前のコマが表に入る sync」を待ってから処理を始めるので、
    「裏が空く → GUI が upload → 変換 → 処理」の順番待ちが全部 1 周期に入っていないと毎 vblank 出せない。16K の 240Hz（1 周期 4.17ms）では
    GPU の仕事は 1 コマ約 2.7ms（変換＋処理＋描画）なのに順番待ちを含めると約 5ms（GUI の待ち 1.1・upload 0.3・GPU の順番待ち 1.8・処理 0.7）で、
    2 vblank ごと（120fps）だった（vsync オフなら 240fps）。3 組以上なら前のコマが表に入る前に次のコマを処理しておける。
    4 組なら 3 周期分の順番待ちを吸える（360Hz でも 8.3ms）。
  - **組を作るのは別のスレッド**（`SlotMaker`。engine と共有する自前の GL の文脈）: テクスチャ（fboTex / tempTex）を作って CUDA に登録し、
    できたら `onSlotMade` が受け取って、テクスチャを作り終えるのを GPU 側で待ち（`glWaitSync`）、この文脈の FBO を作って裏か空きに入れる
    （FBO は文脈ごとのもので共有されない）。頼んで届いていない数は `slotsPending_`（`backFree` も数える）。届くまで書く組が無いコマは
    処理しない（届いたら `backFreed` で呼び直される）。頼んだ後に大きさ・形式が変わった組は捨てて頼み直す。以前は GUI スレッドで作っていて、
    ファイルを開いた最初のコマの upload が 1 組 260〜510 ms × 組の数止まり、8bit → 10bit のファイルを開いたとき GUI と表示が 1.6 秒
    止まっていた（2026-11-30）。共有の文脈を作れない環境は GUI スレッドで作る（`createSlot`）。
  - **書く組**（`acquireBack`。`FBO_Rendering` の始め）: 裏 → 空き（描画が読み終えるのを GPU 側で待つ）→ 組の数に足りなければ頼む（上）→
    どれも無ければ処理済みのうち一番古いコマを出さずに上書きする（CSV の `overwritten`）。書き終えたら処理済みへ（`commitBack`。そのコマのフェンス、
    出してよい sync の回数・時刻を付ける）。表示のペースは `backFree()`（書く組がある）を見る。
  - 処理パス・表示専用パス・ヒストグラムのプロットは裏に描く。ヒストグラムの集計・画像保存・エンコード・スポイトも、書いた直後に裏を読む
    （今までと同じ順序。メンバ変数の名前もそのまま）。一時停止中の画像保存は `rerender` で裏に描き直したものを読む。
  - 表へ入れるのは描画の sync（`VideoItem` / `HistogramItem::updatePaintNode` の最初に `syncFront`。PresentHost が GUI スレッドで呼ぶ）。engine の処理とは重ならないので、
    `front_` / `ready_` / `spare_` をそのまま動かしてよい。`front_` を書くのは sync だけ（`reset` は `frontReset_` を立てて次の sync に任せる）。
    処理済みのうち、出してよい（sync の回数・時刻が来た）もので GPU の処理が終わった一番新しいコマを表に入れる。それより古い出してよいコマは
    出さずに空きへ（出す時刻を過ぎた）。古い表は空きへ（最後の描画のフェンス付き）。
  - vsync オンでは、コマの GPU の処理（そのコマのフェンス）が終わっていなければ表に入れない（`glClientWaitSync` を待たずに調べる。
    終わっていなければ今の表をもう一度出し、次の拍で見直す。拍がないときは 1ms 後に描き直しを頼む）。終わっていないコマを入れると、
    描画が GPU 上でそれを待って狙った vblank に遅れ、10bit のウィンドウ（NVIDIA の Deep color の経路）で 8bit と 10bit の絵が
    ずれて前後のフレームが場所ごとに混ざって見えた（UI が変わった所がちらつく。転送の圧縮なしで表示用 GPU が混むと 3 割のフレームが遅れていた。
    vsync オフ・全画面・8bit のウィンドウでは出ない）。CSV の `not_ready` が見送った回数。
    ただしこれで防げるのは「描画がエンジンの処理を待って遅れる」ことだけで、表示用 GPU そのものが埋まると（16K にガウシアン 9x9 など）
    描画が GPU の順番待ちで遅れ、同じ症状が出る。
  - **vblank の拍**（`VideoEngine::onVblankTick`）: sync の回数を vblank の回数で数える。`VblankClock` のスレッドが
    vblank のたびに GUI スレッドへ拍を届け（`setTick` → `onVblankTick`。取りこぼした vblank も数に入れる）、出してよいコマがある（`frameDue`）
    vblank だけ描く（`kickPresent`）。同じ絵の毎 vblank の描き直しはしない。以前は Present の合図を拍にしていたので
    拍を続けるために毎 vblank 描き直しており、その描き直しが GPU の処理の後ろに並んで vblank に遅れると次のコマを 1 vblank 押し出していた
    （240Hz・2 vblank ごとで 12〜13% のコマが 3 vblank ごと、102〜112fps）。
  - **UI だけの更新はまとめる**: 表示のペースの最中に UI（HUD・コマ番号・時刻の表示など）だけが変わったら、その描画は止めておき
    （Qt Quick の `renderRequested` / `sceneChanged` → `PresentHost::requestFrame` → `VideoEngine::holdUiRender` が `deferredUpdate_` に印を付け、
    PresentHost は待機ハンドルの合図でも自分では描かない。`wantsRender`）、前の描画から表示の間隔（`setPlannedPresentInterval` = N）分の
    vblank が過ぎたときか、次のコマを出すときに一緒に描く。
    以前は UI の更新のたびに次の vblank で描いて、240Hz・N = 2 で Present が 220 回/秒（映像のコマは 120。CSV の `swaps` がほぼ 2）になり、
    表示用 GPU の描画がコマの処理と取り合っていた（最初は見えない窓の UpdateRequest だけを止めていたが、`QQuickRenderControl` の
    Qt Quick は UpdateRequest を使わないので効いていなかった。2026-11-27）。
  - **次のコマの upload はこの vblank の描画が GPU で終わってから**（`vblankDrawIssued`）: 拍で描いた vblank は Present の後
    （`notePresentIssued`）、描画の終わりのフェンス（`displayDoneFence_`）が通ったら（`pollDrawDone` が 1ms ごとに見る。次の拍が来たら
    そこで）、描かない vblank は拍を処理し終えたときに `vblankDrawIssued` を出し、表示のペースが待っていたコマ（`plannedGen_`）を upload する
    （`PlayerController::tryPresent`）。描画（PresentHost の GL）と次のコマの変換（CUDA）・処理（engine の GL）は別の文脈で、GPU は
    積んだ順に動かすとは限らない。Present の直後に積んでいた頃は、遅れたコマの描画の前に、後から積んだ次のコマの変換 約 2.0ms・
    処理 約 0.7ms が GPU で先に走っていた（間に合ったコマでは 0.0ms。2026-11-29 の Present ごとの記録）。
    以前は保険のタイマーと swap の戻りで upload しており、描画の前に処理が積まれると描画が vblank に遅れた。
    `vblankDrawIssued` 以外の知らせ（裏が空いた `backFreed`・データが揃った見直し）で `tryPresent` に来たときも、描画を待つあいだ
    （`VideoEngine::drawPending` = この拍の描画がまだ GPU で終わっていない、または拍の最中に処理済みでまだ描いていないコマがある）は
    upload しない。描画を待つようにした後も、描画の GPU が遅れたコマ（B）の 99% は、それらの知らせで次のコマの upload を描画の前に
    始めていた。その多くは拍が GUI スレッドに届く前（vblank の 0〜0.5ms 後）で、描画をまだ頼んでいないので前者だけでは止まらなかった
    （2026-11-29）。
    描画の終わりは待つ専用のスレッド（`DrawDoneWaiter`。engine と共有する自前のコンテキストで `glClientWaitSync`）が見て、通ったらすぐ
    知らせる（`onDrawDone`）。GUI スレッドのタイマーで 1ms ごとに見ていた頃は知らせが最大 1ms 遅れ、その分 upload が出す sync に
    間に合わず、遅れとして数えられないまま 3 vblank かかったコマが増えて表示が 119 → 116fps に落ちた（3 vblank 以上 238 → 402 / 約 5400）。
    待つスレッドに渡すフェンスは `noteAfterRendering` が描画の終わりに別に張る（`displayDoneFence_` は次の描画で消すので渡せない）。
  - **描画と次のコマの処理の順番は GPU で決める**（`DrawOrderFence`。上の CPU で待つやり方は、これが使えないときの代わり）:
    PresentHost が描画を積んだ直後に、同じ GL の文脈で D3D12 の共有フェンスの値を進める合図（`glSignalSemaphoreEXT`。
    GL_EXT_semaphore_win32）を積み、`VideoEngine::upload` は次のコマの CUDA の仕事（解凍・変換。engine の GL の処理はその後に続く）の
    前に、最後に積んだ合図の値を `cudaWaitExternalSemaphoresAsync` で GPU に待たせる。CPU は描画を積んだら（`notePresentIssued`）
    すぐ次のコマを積んでよい。CPU で待つやり方は、順番を守るには描画の終わりまで待つしかなく、その待ちと知らせの遅れが upload を
    遅らせた（240Hz・2 vblank ごとで、拍から描画の終わりまで約 2.3ms ＋ 処理に要る時間 約 4.3ms が 1 コマごとに直列になる）。
    処理済みでまだ描いていないコマがある間は今までどおり upload しない（合図の値がそのコマを描く描画より前になるため）。
    使えない環境（拡張が無い・CUDA に読み込めない）はログに理由を出して CPU で待つ。検証用: `CUDA_VIEWER_DRAW_ORDER=cpu` で CPU で待つ。
    データが揃った時刻（GPU の仕事の記録の decompress の始め）は描画を待った後なので、描画の終わりより前に始まっていなければ順番が守れている。
  - **入れる sync**（`PlayerController::tryPresent` → `setNextReleaseGen`）: 時計は vblank の拍に揃える。
    コマごとに「何回目の sync で表に入れるか」（G。`VideoEngine::syncGen` で数える）を決め、`syncFront` はそれより前の sync では
    入れ替えない。最後の sync（回数・時刻 = `lastSyncNs`）から先の sync は 1 周期ごとに来るとして数える（周期は vblank の時計の測り値。
    長さだけ使い、位置は使わない）。リフレッシュより速い再生は前の G の N 回後（間に合わなければ今から間に合う一番早い sync）、
    通常のペースは理想の時刻に一番近い時刻に出る sync（前の G の N 回後以降）。
    以前は出してよい時刻を vblank の時計（VblankClock）の位置から決めていて（V の 1 つ前の vblank − 0.5ms）、拍の sync とその時計が
    ずれると入る sync が前後し、3 vblank ごとに出すはずが再生を続けると 2 と 4 の交互になって映像ががくがくした（録画では正常。
    絵は正しく、出る vblank だけずれた）。時刻（sync G の半周期前）は CSV（`sync_late_ms` など）と保険のタイマー（sync G の 1/4 周期後）
    にだけ使う。デコーダの「送らずに捨てる」の見込み（`g_vblank_anchor_ns`）はまだ vblank の時計（見込みだけで、外れても表示は崩れない）。
  - **表示の間隔**（何 vblank ごとに出すか。`PlayerController::presentEveryVblanks`）: 1 コマに要る時間（`VideoEngine::frameCycleMs`）が
    N 周期に収まる一番小さい N → N = ⌈1 コマに要る時間 ÷ 周期⌉。決め打ちの余裕は足さない。
    1 コマに要る時間 = 拍の vblank から次のコマを積んでよくなるまで（その拍の描画を積む。`releaseAfterDraw`。GPU で順番を決められないときは
    描画が GPU で終わるまで）＋ そのコマの処理に要る時間（upload の始めから GPU の処理の終わり。描画を GPU で待つ分を含む）。
    次のコマは前のコマの描画の後でないと処理しない（`DrawOrderFence`）ので、これより短い間隔では表に入れない。
    1 コマに要る時間の起点は描画を頼んだ時刻（拍が GUI スレッドに届くまでの遅れは、GUI スレッドが塞がった一時の遅れなので入れない）。
    上げるのは 9 割の値（ほかの測り値と同じ）が N 周期に収まらないとき（すぐ）。一時の遅れ（拍が遅れて届く・描画の CPU が一度だけ長い。
    約 1% のコマで 4〜6ms）は上げる理由にしない（広げても一時の遅れはなくならない）。99 パーセンタイルで上げていた頃は、それだけで
    2 → 3 に上がっては戻るのを繰り返し、表示が 80〜110fps に落ちた（2026-11-29）。下げるのは直近 16 枚の最大（`frameCycleRecentMaxMs`）が 1 つ下に収まる状態が下げるまで待つ長さ
    （初め 0。下げてすぐ上げたら 1 秒 → 倍、最大 16 秒）続いたとき。上げる・下げるで見る値が違うので境目で行き来しない。
    待つ長さは境目で行き来した分だけ延ばす。以前は初めから 1 秒待ち、最大は直近 64 枚で見ていて、ファイルを開いた直後の重いコマ
    （デコーダが枠を埋めて転送が混む間。60Hz・16K 10bit で 1 コマ約 20ms、落ち着くと約 10ms）で 2 vblank ごとに上げた後、
    1 vblank ごとに戻るまで約 3 秒かかった（2026-11-29）。
    処理が予定の sync に間に合わなかったコマがあれば、それでもすぐ 1 つ上げる（`notePresentMiss`）。
    1 コマに要る時間はその間隔で測った値だけを使う（間隔を変えたら測り直す。`restartFrameCycle`。変える前に upload したコマも数えない）。
    足りない間隔で測ると順番待ちが積み重なって長く出るので、上げる先は 1 つ上か、1 コマの GPU の仕事 ＋ 描画（順番待ちを含まない下限）の
    うち大きい方にし、上げた先で測り直してまだ足りなければもう 1 つ上げる。以前は測った値でそのまま上げていて、240Hz・16K の 4 倍速で
    1 vblank ごとの間に 12.7ms と出て 1 → 4 に上げ、2 に戻るまで約 2 秒 30fps だった（2 で測ると 6〜7ms。2026-11-29）。
    測れるまで（ファイルを開いた直後・間隔を変えた直後の 16 枚）は下限より小さければ上げるだけで、下げない。下限は 1 コマの GPU の仕事の
    中央値で決める（`gpuWorkMedianMs`。ファイルを開いた直後の 1 枚目は処理済みのコマの組を作るぶん重く、9 割の値だと 1 枚で上げていた）。
    1 コマの仕事が変わったら（画像処理の ON / OFF・カーネルの大きさ・ヒストグラムの表示。`noteWorkChanged`）、1 コマの GPU の仕事・
    処理に要る時間・1 コマに要る時間をすべて測り直し（`restartWorkMeasure`。変える前に upload したコマは数えない）、測れたら待たずに
    その値で決める（下げるまで待つ長さは境目の揺れを避けるためで、仕事の変化には要らない）。以前は前の仕事で測った値（直近 64 枚）が
    抜けるまで待ってから 1 秒待っていて、重い画像処理を外しても 9 vblank ごと（約 27fps）から 2 vblank ごとに戻るまで 1.6〜3.5 秒かかり、
    9 → 6 → 5 → 2 と段を踏んでいた（2026-11-29）。
    10 秒ごとのログに 1 コマに要る時間と最大を出す。
    N に上限は置かない。以前は 6 で止めていて、240Hz で 1 コマ約 35ms の処理（要るのは 9）が 6 vblank ごとの予定のまま処理が前のコマの
    後ろに重なり、表示が 9〜16 vblank ごとにばらついた（24fps。2026-11-27）。
    以前は 1 コマの GPU の仕事 ＋ 描画で決めていて、描画の後に処理する（直列）分が入っておらず、240Hz・16K の 4 倍速で 3.5ms（1 周期 4.17ms
    に収まる）から N = 1 を選んだが、実際は拍から描画を積むまで約 2.1ms ＋ 処理に要る時間 約 4.2ms で収まらず、1・2・3 vblank の間隔が
    混ざって 127〜135fps・再生は約 3.5 倍だった。下げすぎは表示用 GPU の 3D 使用率（PDH）で止めていたが、ドライバ・GPU で意味の違う値で、
    始めの使用率しだいで N = 1 に落ちたまま戻らなかった（2026-11-29。今は使わない）。
    展開（圧縮転送のタイルを表示用 GPU で戻す。デコーダが測る `expandMs_`）はログにだけ出す（別 GPU の圧縮の終わりを待つ時間を含む経過時間）。
    出せる速さ（リフレッシュ ÷ N）より速い再生では、出ないコマはデコーダが送らずに捨てる（`DECODE_CORE.md` 3.6）。表示用 GPU に流れ込む
    コマ（転送・展開・変換の取り合い）が減るのが、展開の負荷への対処。
  - **処理を始める時刻**（`tryPresent`）: 出す sync の、処理に要る時間（`VideoEngine::readySpanMs`。upload の始めから GPU の処理の終わりまで。
    順番待ちを含む。画面に出たコマの直近 64 枚の 99 パーセンタイル）前。それより前なら待つ（`uploadAtTimer_`）。今すぐ処理すると処理済みのコマを
    組の数だけ先に抱え、画面に出るまで（と UI のコマ番号との差）が遅れる。リフレッシュより速い再生では、待つ間に届いたもっと新しいコマを出せる。
    今から間に合う一番早い sync（gMin）もこの時間で決める。待っていた出す sync（`plannedGen_`）は、その sync がまだ来ていなければそのまま使う
    （タイマーは ms 単位で最大 1ms ほど遅れて鳴り、gMin が 1 つ先へ進んで 1 vblank 遅れていた。240Hz・2 vblank ごとで 13% のコマが 3 vblank ごと）。
    取りこぼし（予定の vblank に出なかったコマ）は原因で分ける（`VideoEngine::classifyMiss`）:
    **処理**（GPU の処理が予定の sync に間に合わず入れ替えを見送り、表に入るのが遅れた。sync の回数で直接分かる）なら
    すぐ 1 つ上げる（`notePresentMiss`。上げる前に予定を決めて処理してあった組の数だけのコマの遅れでは重ねて上げない）。
    **表示側**（表に入った後に vblank を取りこぼした = その vblank に Present が間に合わない・描かなかった。自前の表示では
    **表示の実績** `PresentTimeline` が DXGI の表示の統計で、前のコマとの「実際の vblank の差」と「表に入った sync の差」を比べて分かる）と
    GUI の止まりは、間隔を広げても直らないので上げない（上げていた試作では、240Hz で 2 → 3 → 4 → 5 と上げても遅れが止まらず
    fps が乱高下した）。下げるのは測り値が収まる状態が待つ長さ（初め 1 秒）続いてから。下げた後その長さより早く上げることになったら
    （測り値でも遅れでも。境目にいる）、次に下げるまでの間を倍にする（最大 16 秒。`noteIntervalRaise`）。下げた後その長さだけ上げずに済めば
    初めの 1 秒に戻す。遅れて上げた分は 1 つずつ戻す。測り値が 2 つ以上下がった（画像処理を外した等）ときは 1 秒で測り値まで下げる。
    経緯: 「間に合えば出す」だけでは、16K のガウシアン 9x9 ＋ 平均化 9x9（約 34ms）で 2 周期に収まる回と収まらない回が混ざり、
    2 vblank と 3 vblank が不規則に入れ替わって映像ががくがくした（固定すると 3 vblank ごと = 20fps で揃う）。その次の
    「GPU の仕事（`gpuWorkMs`）＋ 1ms が N 周期の 9 割」は、決め打ちの余裕のせいで 240Hz（1 周期 4.17ms）では GPU の仕事 2.3〜2.9ms が
    1 と 2 の境目になり、間隔が 1 と 2 を行き来して 122fps だった（vsync オフなら 240fps）。「裏が空いてから処理が終わるまで（順番待ちを含む）」は
    組が 2 つの作りでは正しかったが、順番待ちで約 5ms かかり 120fps だった（組の輪にした理由）。
  - upload から GPU の処理が終わるまでの時間の最大（直近 32 枚 = `readyLatencyMs`、CSV の `ready_lat_ms`）は計測だけ。
    以前、組が 2 つの作りでこれで「今描いて間に合う一番早い vblank」を決める案は戻した（16K のガウシアン 9x9 で約 33ms と 2 周期ちょうどの
    境目にあり、余裕を足すと 3 周期ごと = 20fps に落ちた）。今は間隔を GPU の仕事で決め、この時間は処理を始める時刻にだけ使う（上の 2 項目）。
  - 映像とヒストグラムの item は 1 回の描画（PresentHost の `renderFrame`）で両方描くので、どの sync で入れ替えてもよい。
    以前の Qt の窓では片方の item だけが描き直される sync があり、もう片方のノードが裏に回った組を貼ったまま描かれて
    前のコマや書きかけのコマが一瞬出ていた（そのための `armSwap` は経路と一緒に削除した）。
  - 表示のペースは `backFree()`（書く組がある）を見て、無ければ次のコマを描かない（`backFreed` = 表に入れて組が空いたで再開）。
    すぐ出す経路（一時停止・シーク・vsync オフ）は上書きしてよい（処理済みの一番古いコマ。最新のコマが出る。CSV の `overwritten`）。
  - 出してよい時刻（`setNextRelease`）付きのコマは、その時刻より前の sync では入れ替えない（`DECODE_CORE.md` 3.6）。
- 大きさ・形式が変わったら表以外の組を作り直す（`rebuildRing`）。表は表示中なので触らず、空きに戻って裏にしたときに
  `acquireBack` が作り直す（作ったときの大きさ・形式 `backW_` / `backH_` / `backRgba16_` が今と違えば）。
  ヒストグラムのプロット先も同じ（`drawHistogram` が `histFbo` の無い組・大きさの違う組を作り直す）。
- 描画が貼っているかもしれないテクスチャは、すぐ消さずに `retiredGl_` に置き、表から外れて画面に入った描画を 2 回過ぎてから消す
  （すぐ消すと名前が使い回され、item が別のテクスチャを貼ることがある）。FBO はコンテキスト間で共有されないのですぐ消す。
- VRAM は fbo・tempfbo が組の数だけ要る（16K の RGBA16 で 1 組約 1.1GB。組の数は空きメモリで決める）。

## 4. 1 フレームの流れ

```mermaid
sequenceDiagram
    participant PC as PlayerController
    participant VE as VideoEngine
    participant CU as CUDA（interop_stream）
    participant GL as GL（engine のコンテキスト）
    participant SG as シーングラフ（VideoItem。PresentHost が描く）
    PC->>VE: upload(Frame)
    VE->>VE: 大きさ・経路が変わったら作り直す
    VE->>CU: decode_ready を待つ → 変換（YUV → RGBA）→ 入力テクスチャ
    VE->>GL: FBO_Rendering
    GL->>GL: 裏の組の backFreeFence_ を待つ（前に表だったとき描画が読み終えた）
    GL->>GL: 処理パス → fbo（裏）
    opt 画像保存の要求
        GL->>CU: fbo をコピー → 別スレッドで圧縮・保存
    end
    alt エンコード中
        GL->>CU: fbo を save_encode へ（表示はしない）
    else 通常
        GL->>GL: ヒストグラム（ON のとき。コンピュートシェーダ）
        GL->>GL: 表示専用パス → tempfbo（ツールが ON のとき）
        GL->>CU: スポイトのコピーを積む（ON のとき。待たない）
        GL->>SG: frameFence → frameReady（pending_。出してよい時刻付き）
    end
    SG->>SG: sync: syncFront（時刻を過ぎていれば裏と表を入れ替え → backFreed）→ frameFence を待つ
    SG->>SG: 描く（PresentHost。GUI スレッド）→ displayDoneFence → Present → vblankDrawIssued → 次のコマの upload
```

- 一時停止中に設定を変えたときは `rerender`（入力テクスチャはそのままで `FBO_Rendering` だけ）。
- 設定の反映: QML → `PlayerController::setFilterParam` などが `g_AppSettings` を書き換え、`engine_->filter_change_flag = true`。
  次の `FBO_Rendering` の先頭で `setShaderUniformEnable()` が全 uniform を送り直す。係数は `kernel_change_flag` → `uploadKernels()`。

### 4.1 8bit / 10bit の経路

| | 8bit 経路 | 10bit 経路 |
|---|---|---|
| 選ばれる素材 | 8bit 素材（Widgets 版は常に） | 9bit 以上（NVDEC の P010、CPU デコードの 10bit プレーン。`wantsRgba16`） |
| テクスチャ・FBO | RGBA8 | RGBA16 |
| シェーダ | 共通（float で読み書き。0..1） | 同じ |
| ヒストグラム | 256 段（`histogram_8bit.cu`） | 1024 段（`histogram_10bit.cu`、`HistData10`） |
| スポイト | 0..255 | 0..1023（RGBA16 を四捨五入） |
| 画像保存 | 8bit | PNG / TIFF は設定で 16bit（10bit の値を 16bit に広げる）か 8bit。JPEG / BMP は 8bit |
| エンコード | NV12 | NV12（ディザ）/ P010（`ENCODE_CORE.md` 4.1） |

- 経路は素材ごとに自動で切り替わる（`VideoEngine::rgba16_`）。処理の深さは動画情報の Process/Render Depth の前側（16bit / 8bit）。
- 10bit → 8bit に落とす所（画像保存の 8bit、エンコードの NV12）は、座標とチャンネルのハッシュで ±0.5 段階のディザを足せる
  （フレーム間で同じノイズ。設定 `screenshot_dither` / `EncodeSettings::dither`、既定あり）。

## 5. 処理パス（FBO_Rendering）

- 順番は固定: `colorcorrect` → `gaussian` → `sobel` → `averaging`（ON のものだけ）。全部 OFF なら `averaging` を `u_filterEnabled = 0` で 1 回（素通し）。
  色の補正を先にするのは、補正後の画でエッジ・ぼかしを見るため。
- `fbo` と `tempfbo` を交互に使い、**最後のパスが必ず `fbo` に着地する**よう、パス数の偶奇で開始側を決める。
- **上下反転は 1 パス目だけ**（`vao`。CUDA が書いた入力は上下逆）。2 パス目以降は `vaoNoFlip` で、`texelSize.y` の符号を反転して
  「カーネルの上の行」が常に画像の上を指すようにする。全パスで反転するとパス数が偶数のとき逆さまになる。
- 値は 0..1 の float。各パスの最後で 0..1 に収める。

### 5.1 colorcorrect.frag（画像補正・色補正・トーンカーブ）

| 段 | 計算（c は RGB、y は Rec.709 の輝度） | 有効条件 |
|---|---|---|
| 明るさ | c + brightness（±0.5） | 画像補正（`colorEnabled`） |
| コントラスト | (c − 0.5) × contrast + 0.5（0..2 倍） | 同 |
| シャドウ / ハイライト | c + (shadows × ws + highlights × wh) × 0.35。ws = 1 − smoothstep(0, 0.5, y)、wh = smoothstep(0.5, 1, y) | 同 |
| ガンマ | c^(1 / gamma) | 同 |
| 色温度・ティント・ゲイン・オフセット | c × wb × gain + offset。wb は色温度・ティントから作った R/G/B の倍率を輝度で割ったもの（明るさを保つ） | 色補正（`rgbEnabled`） |
| R/G/B ガンマ | c^(1 / rgbGamma) | 同 |
| 彩度 | mix(y, c, saturation)（0 = 白黒、2 = 2 倍） | 同 |
| トーンカーブ | 1D テクスチャ（256 段、線形補間）をチャンネルごとに引く。テクセル中心 (c × 255 + 0.5) / 256 で読む | `curveEnabled` |

- トーンカーブの表は `setShaderUniformEnable` が作る: RGB 全体のカーブ（master）を先に引き、その値で各チャンネルのカーブを線形補間して引いた
  合成済みの 256 × RGB（`GL_RGB32F`）。

### 5.2 gaussian.frag（ぼかし / シャープ化）

- 係数 `u_kernel[81]`（行優先 (2r+1)²、正規化済み）と半径 `u_radius`。QML 版は常に係数を渡す（`u_radius = 0` は Widgets 版の固定 7×7）。
- `u_mode = 1`（シャープ化）: アンシャープマスク `orig + amount × (orig − blur)`（amount = `sharpen_amount` / 100、0..5）。

### 5.3 sobel.frag（エッジ / ピーキング）

- 3×3 の Sobel。明るさは `dot(rgb, (0.299, 0.587, 0.114))`（`u_mode = 0` の Widgets 互換は R）。強さ = √(gx² + gy²)。
- `u_mode`: 1 = エッジのみ（白黒）、2 = ピーキング（元の画素に、しきい値を超えた輪郭だけ色を重ねる。
  濃さ t = clamp((強さ − しきい値) × 4 + 0.35, 0, 1)）。QML の `sobel_mode`（0 / 1）を 1 / 2 にして渡す。

### 5.4 averaging.frag（平均化）

- gaussian と同じ係数の仕組み（`FilterKernel` の Box）。全部 OFF のときの素通しもこのシェーダ。

## 6. 設定と uniform の対応

QML の書き込み口は 3 種類: ON/OFF は `player.<名前>`（`gaussian` / `sobel` …）、値は `player.setFilterParam(key, v)`、
トーンカーブは `player.setCurvePoints(ch, pts)`、係数は `player.gaussianKernel` / `averagingKernel`（`FilterKernel`）。

| 機能 | ON/OFF（`g_AppSettings`） | 値（setFilterParam のキー → `g_AppSettings`） | シェーダの uniform（変換） |
|---|---|---|---|
| 画像補正 | `colorEnabled` | brightness / contrast / shadows / highlights（-100..100）、gamma100（10..300） | `u_brightness` = /200、`u_contrast` = 1 + /100、`u_shadows` / `u_highlights` = /100、`u_gamma` = /100 |
| 色補正 | `rgbEnabled` | temperature / tint（-100..100）、saturation（0..200）、gainR/G/B（0..200）、offsetR/G/B（-100..100）、gammaR/G/B（10..300） | `u_wb`（色温度 t・ティント m から (1+0.25t, 1−0.25m, 1−0.25t) を輝度で割る）、`u_gain` = /100、`u_offset` = /200、`u_rgbGamma` = /100、`u_saturation` = /100 |
| トーンカーブ | `curveEnabled` | `curve_pts[0..3]`（"入力:出力,..."。0 = RGB、1..3 = R/G/B） | `u_curve`（1D テクスチャ、ユニット 2） |
| ガウシアン | `gaussianfilterEnabled` | gaussianMode（0 / 1）、sharpenAmount（0..500）。係数は `FilterKernel` | `u_mode`、`u_amount` = /100、`u_radius` / `u_kernel` |
| ソーベル | `sobelfilterEnabled` | sobelMode（0 / 1）、peakingThreshold（0..100）、peakingColor（0..4） | `u_mode` = 1 / 2、`u_threshold` = /100、`u_peakColor`（赤・緑・青・黄・白） |
| 平均化 | `averagingfilterEnabled` | 係数は `FilterKernel` | `u_radius` / `u_kernel` |
| 比較表示 | `compareEnabled` | compareDir（0 左右 / 1 上下）、comparePos（0..1000） | `u_compareOn` / `u_compareDir` / `u_comparePos` = /1000 |
| チャンネル | `channelEnabled` | channelMode（0 R / 1 G / 2 B / 3 輝度） | `u_channel`（OFF は -1） |
| ゼブラ | `zebraEnabled` | zebraHighOn / zebraHighLevel、zebraLowOn / zebraLowLevel（輝度 %） | `u_highOn` / `u_high` = /100、`u_lowOn` / `u_low` = /100 |
| タイル境界 | `seamEnabled` | seamGrid、seamHighlight、seamThreshold（1..64、8bit 階調）、seamGridColor、seamHighlightColor | `u_seamOn`、`u_seamThr` = /255、`u_seamColor`（線は QML 側） |
| スポイト | `eyedropperEnabled` | eyedropperMode（0 補正後 / 1 補正前 / 2 両方） | —（10 節） |

- ini は `[Filter]` セクション（`logfile_control.cpp`。キーは `g_AppSettings` の名前とほぼ同じ。R/G/B は `rgb_gain_0..2` など、
  トーンカーブは `curve_master` / `curve_r` / `curve_g` / `curve_b`）。終了時に保存。係数の直接編集だけは保存しない（サイズ・σ・正規化は残る）。
- 画面サイズに比例させる値（ゼブラの縞の幅、比較の線の太さ、タイル境界の帯の幅）は `FBO_Rendering` で毎フレーム渡す。

## 7. 係数とトーンカーブ

### 7.1 FilterKernel（`filterkernel.*`）

- ガウシアン（`Kind::Gaussian`）と平均化（`Kind::Box`）で 1 つずつ（`player.gaussianKernel` / `averagingKernel`）。
- サイズ 3 / 5 / 7 / 9 と σ（ガウシアンのみ）から係数を作る。セルを直接書き換えると `custom = true`（ini には保存しない）。
  正規化 ON ならシェーダには合計で割った値を渡す。サイズ・σ の変更とリセットで作り直す。
- `changed()` → `PlayerController` が `VideoEngine::setFilterKernel` → `kernel_change_flag` → 次の描画で `uploadKernels()`。

### 7.2 ToneCurve（`tonecurve.*`）

- 点は 0..255 の整数（x = 入力、y = 出力）、両端を必ず持つ、最大 16 点。点の間は単調 3 次補間（Fritsch–Carlson）で波打たない。
- 文字列 "0:0,64:52,255:255" ⇔ 点（壊れていれば直線、範囲外は収め、x で並べ替え、同じ x はまとめる）⇔ 256 段の表。
- UI の描画（`curveLut`）とシェーダの表（5.1）で同じ関数を使う。

## 8. 表示専用パス（zebra.frag）

`fbo` を読んで `tempfbo` に描く 1 パス。適用順は次のとおりで、どれか 1 つでも ON なら通る。

1. **比較表示**: 境目の片側に補正前（入力テクスチャ、ユニット 1。上下逆なので v を反転して読む）を出し、境目に白線。
   境目の位置は画面上のドラッグで変える（QML 側。0.1% 単位）。
2. **チャンネル表示**: R / G / B / 輝度のどれかを白黒で。
3. **ゼブラ**: 輝度（Rec.709、チャンネル表示の前の色）が上限以上 → 黒の斜め縞、下限以下 → 青の斜め縞。縞の幅は映像の高さに比例（8K で約 40px）。
4. **タイル境界の段差**: 境界をまたぐ差が、両側の内側の差より不自然に大きい所を色で強調（補正前で判定するのでフィルタの影響を受けない。
   境界に沿って前後 2 画素の平均でノイズを抑える）。タイル分割の動画（`width_scale × height_scale > 1`）で、大きさがタイル数で割り切れるときだけ。

- **画面上の重ね表示（QML。映像には描かない）**: タイルの境界線とタイル番号（`MainView.qml` の `tileGrid`）、拡大時の画素グリッド（`pixGrid`）、
  スポイトの枠と値（`eye`）、比較の「補正前 / 補正後」のラベルとドラッグ（`cmpLabels`）。

## 9. ヒストグラム

- `histgram_flag` が ON のとき、表示モードの毎フレーム（エンコード中は動かない）。
- 集計は GL のコンピュートシェーダ（`histgram_Analysys`。シェーダのソースは videoengine.cpp の `kHistCountSrc` / `kHistFinishSrc`）。
  フレームの GL の処理（`fbo` への描画）と同じ GL の待ち行列に積み、CUDA との受け渡し（map / unmap）を挟まない。CPU も待たない。
  - 集計（`histCount8_` 256 段 / `histCount10_` 1024 段）: `fbo` を `texelFetch` で読む。ワークグループ 32×8・grid-stride（x は幅を覆い、
    グループ数は全体で約 1024 まで）。グループ内は shared に数え、最後に SSBO（`histSsbo_`）へ 1 回だけ足す。値 → 段は CUDA 版と同じ式。
  - 仕上げ（`histFinish_`）: 3 色の度数の最大（縦軸）を求め、線の頂点を `vbo_hist` へ（SSBO として書く）。
  - 統計: SSBO を読み出し用のバッファ（3 個）へコピーしてフェンス。次のコマ以降に終わったものを読み、CPU でヒストグラムから
    最小・最大・平均・縦軸の最大を求める（`collectHistStats`。CUDA 版の `histogram_status*` と同じ定義）。目盛りの数字・統計は 1 コマ遅れ、線の形は今のコマ。
- 以前は CUDA で集計していた（`fbo` を map → 集計 → unmap → GL で線を描く）。表示用 GPU ではデコーダの CUDA の作業が常に積まれていて、
  GL → CUDA → GL の受け渡しがフレームの途中に入り、map の GL 待ちが中央値 19.6ms（集計そのものは 1.3ms）。16K 10bit の vsync オンで
  表示が 60 → 37fps に落ちてガクついていた。CUDA のカーネル（`histogram_8bit.cu` / `histogram_10bit.cu`）は QML 版では使わない。
- 描画: `drawHistogram` が `histFbo` にグリッドと RGB の線を描く（透明背景・premultiplied）。背景・目盛りの数字は QML（`HistogramPanel`）。
  大きさは表示側に合わせる（`setHistViewport`、上限 4096）。
- 値は `player.histogram`（`histStats()`。統計は 8bit 経路 0..255 / 10bit 経路 0..1023、`bins` = 256 / 1024）。
- 性能 HUD の「ヒストグラム」は CPU で積む時間（GPU の完了は待たない）。

## 10. スポイト

- `eyedropperEnabled` のとき、QML がマウス位置を `player.pickPixel(nx, ny)`（映像に対する 0..1）で渡す → `setPickRequest`。
- 描画したフレームごとに、その位置の 1 画素を **補正後**（`fbo`。GL の向きなので下から数える）と **補正前**（入力テクスチャ。上から数える）から
  ピン留めしたホストメモリへ `cudaMemcpy2DFromArrayAsync` で積み、イベントで完了を確かめる（`pickIssue` / `pickCollect`。CPU は待たない）。
- 結果には「どのフレームの値か」を付けて `pickUpdated` → `player.pick`。10bit 経路は RGBA16 を 0..1023 に四捨五入して返す（`bits: 10`）。

## 11. 画像保存

- `player.screenshot()` → `screenshot_flag` → 次の `FBO_Rendering` の処理パスの後で `doScreenshot`（表示ツールは入らない）。
- `fbo` を `d_cudaScreenshot` へコピー（`interop_stream`）→ スレッドプールで `gpuimg::Encoder::save`（GPU で圧縮。上下反転して保存）。
  保存中に次の要求が来たら見送る（`screenshotSaving`）。終わったら `screenshot_finished`。
- 形式: PNG / TIFF / JPEG / BMP（`ScreenshotSettings`、ini `[Screenshot]`）。
  - 10bit 経路の PNG / TIFF は `screenshot_depth = "16"` なら RGBA16 のまま 16bit で保存（`gpuimg::Image::rgba16`）。
  - それ以外（JPEG / BMP、8bit を選んだ PNG / TIFF）は `rgba16_to_rgba8_tex` で 8bit に四捨五入（`screenshot_dither` でディザ）。
- 保存先は `saveScreenshot_folder`（無ければホーム）。

## 12. エンコードへの受け渡し

- エンコード中は `FBO_Rendering` が処理パスの後で `downloadToGLTexture_and_Encode` を呼んで戻る（ヒストグラム・表示専用パス・スポイトは動かない）。
- `fbo` を `cudaResource2` で CUDA に見せ、GL の完了イベントと一緒に `save_encode::encode` へ。変換完了のイベントを `interop_stream` に
  待たせてから unmap する。続きは `ENCODE_CORE.md`。

## 13. 性能計測のフック（PerfMeter）

| 段 | 測る場所 | 方法 |
|---|---|---|
| 変換 | `upload` の変換カーネルの前後 | `interop_stream` の CUDA イベント |
| 画像処理 | 処理パスの前後（`FilterBegin` / `FilterEnd`） | GL のタイムスタンプ（`glQueryCounter`） |
| 表示ツール | 表示専用パスの前後（`DisplayBegin` / `DisplayEnd`） | 同上 |
| ヒストグラム | 集計 ＋ 描画 | CPU の実時間 |
| upload | `upload` 全体 | CPU の実時間 |
| 受け取り間隔 | `upload` の先頭どうし（`PerfMeter::frameBegin`） | CPU の実時間 |
| 表示間隔・upload→表示・出なかったコマ | 画面に出たフレーム（下記） | CPU の実時間（画面に入った合図の時刻） |

HUD が OFF の間は各フックが即 return する（クエリもイベントも出さない）。値の意味は `QML_UI_CORE.md` の 4.4。

### 13.1 表示の計測（画面に出たフレーム）

- upload したフレームが画面に出るとは限らない。裏に描いたコマが表に入る前に次の `upload` が来ると、前のコマは出ないまま上書きされる
  （すぐ出す経路。表示のペースは裏が空くまで待つ）。受け取り間隔だけ見ても分からないので、画面に出た側で測る。
- 流れ: `FBO_Rendering` の最後で描いたフレームを `rendered_` に控える（通し番号・FrameNo・upload の時刻・出してよい時刻）
  → sync の `syncFront` が表に入れるとき `front_.shown` に写す（sync の時刻も）→ PresentHost が描いて Present → 待機ハンドルの合図（前の絵が画面に入った）
  → `onPresentShown` → `recordShownFrame`（時刻と `front_.shown` を控える）→ `onFrameShown`（Queued）。
  表のコマが前に出たものと違えば「出た」として、表示間隔・upload→表示・番号の差・その間の上書き枚数を `PerfMeter::addPresent` へ。
  同じフレームの描き直し（UI だけの更新・ズーム・出す時刻待ちの描き直し）は数えない。
- 上書きは `FBO_Rendering` で数える（`pending_` のまま次を描いた）。
- 数えるのは安定して順方向に再生している間だけ（`setSteadyPlayback`。PlayerController の `render_active_ && !reverse_flag`）。
  それ以外の間は起点を捨てるので、一時停止・シークの明けの長い間隔は入らない（受け取り間隔も同じく `resetTiming`）。
- 時刻は待機ハンドルの合図の時刻（≒ 画面に入った時刻）。実際に出た vblank は表示の統計（`PresentTimeline`。DXGI の `GetFrameStatistics`）で確かめる。
- Present ごとの CSV: `RENDER_DEBUG=1` で `render_present.csv`（`PresentTrace`。RENDER_CORE.md の診断）。表示側の取りこぼしを、どの段で vblank を越えたかで分ける。
  時刻は「その描画を起こした vblank」（拍の vblank。実際の時刻は DXGI の表示の統計の SyncQPCTime から取る）を 0 とした ms。
  締め切り = 次の vblank（`period_ms`）。列: `present_id, t_ms, new_frame`（1 = 新しい映像のコマを運んだ）、`waited_slot`（1 = 拍のときに
  前の Present がまだ画面に入っておらず、空くまで待ってから描いた）、`period_ms`（実際の周期。統計の番号と時刻から）、
  `tick_wake_ms`（VblankClock が WaitForVBlank から戻った時刻）、`tick_recv_ms`（GUI スレッドがその拍を受けた時刻）、`draw_begin_ms`
  （描き始め）、`draw_submit_ms`（描画のコマンドを GL に出し終えた）、`present_ret_ms`（Present が返った）、`gpu_start_ms` / `gpu_end_ms`
  （描画が GPU で始まった・終わった。GL タイムスタンプ）、`shown_ms`（画面に出た vblank）、`late_vb`（締め切りの何 vblank 後に画面に出たか）、`base_vb`（遅れの基準 = 直近 256 枚の映像のコマの
  `late_vb` の最頻値。ウィンドウ表示では画面合成を通るので 1）、`cause`（0 基準どおり / 1 A 描き始めが遅い = Present が返ったのが締め切りの後 /
  2 B GPU の描画が遅い = Present は間に合ったが GPU で終わったのが締め切りの後 / 3 C 描画は締め切り前に終わったのに基準より遅れた /
  -1 比べられない）。決め打ちの余裕は置かず、締め切りより前か後かだけで分ける。拍が頼んだ描画（表示のペースの最中）だけを比べる。
  拍が GUI スレッドに届くまでの遅れの手がかり: `tick_post_ms`（VblankClock が拍を GUI スレッドへ送った時刻）、`gui_busy` / `gui_busy_ms`
  （送ってから受けるまでの間に GUI スレッドで一番長く走っていた処理と、その重なった時間。`GuiActivity` の印: `upload`・`tryPresent`・
  `decode_view`・`frameShown`・`framePresented`・`render`・`presentSlot`・`uiFlush`（描画の直後の UI の定期更新）・`perfCollect`（性能 HUD の集計）・
  `infoTimer`・`releaseTimer`。`-` = なし）、
  `gui_child` / `gui_child_ms`（その中で一番長かった 1 つ下の印。`tryPresent` の中の `upload` など）、`gui_other_ms`（印のない処理 =
  Qt の内部・QML のタイマー・入力などで塞がっていた時間）、`draw_sync_ms`（Qt Quick の sync = QML の変更をシーングラフへ写し終えた時刻。
  描く CPU の時間のうち sync と描画のどちらが長いかを分ける）、`ui_flushed`（この描画が写した UI の定期更新: 1 = 性能 HUD /
  2 = 動画情報 / 4 = 推移の記録の和。0 = なし）。5 秒ごとの `[present] GUI スレッド:` の行に、印ごとの回数・平均・最大を出す
  （`emitPerf` / `emitInfo` / `emitSample` = その通知の QML の評価、`perfTake` = 性能 HUD の集計のうち PerfMeter::take）。
  5 秒ごとの `[present]` の行に映像のコマの内訳を出す。
- GPU の仕事の CSV（同じ環境変数で、`<パス>` の拡張子の前に `_gpu` を付けたファイル。`GpuWorkLog`）: 表示用 GPU の重い仕事が走った時間を
  1 回 1 行。`kind`（`fetch` = デコーダが別 GPU のタイルを表示用 GPU へ取り込む（詰めたまま渡すとき）/ `expand` = デコーダが取り込みと解凍まで行う
  （それ以外）/ `decompress` = engine が upload で詰めたタイルを解凍（`DECODE_CORE.md` 8.5.3）/ `convert` = 変換 / `process` = GL の処理）、`id`、`start_ms` / `end_ms`
  （mono_now_ns の時計の ms。絶対値。Present ごとの CSV の時刻は t0（ログに出る）＋ `t_ms` ＋ 各列）、`dur_ms`。expand・convert は
  ストリームがその位置に来たときの CPU のコールバックの時刻、process は GL のタイムスタンプ。遅れたコマの描画と画面合成の時間帯に
  どの仕事が重なっていたかを見る。
  - 最初の計測（2026-11-29。240Hz・2 vblank ごと・16K 4 倍速、約 50 秒）: 映像のコマは画面合成の分で締め切りの 1 vblank 後に出るのが基準。
    基準より遅れが始まったコマ 282（約 5%）のうち、A 109（うち 79 が前の Present の空き待ち。その 72 は、前の vblank に出した表の変わらない
    Present = 保険のタイマーが出してよい sync の前に kickPresent したもの。→ `frameDue` で表に入るコマがあるときだけ描くよう直した）、
    B 114（描画が GPU で始まるまで約 2ms 待った。ほかの GPU の仕事の後ろに並んだ）、C 59（描画の終わりが締め切りの 0.6ms ほど前より後。
    基準どおりに出たコマの描画の終わりは最大 3.9ms・99% 3.5ms（周期 4.17ms）なので、画面合成が拾うのは締め切りより少し前まで）。
- CSV: `RENDER_DEBUG=1` で `render_frames.csv` に 1 表示 1 行（HUD の ON/OFF と無関係。`steady` 列で再生中か分かる）。
  列は `t_ms, frame_no, step, present_interval_ms, upload_interval_ms, upload_to_present_ms, overwritten, steady,
  tick_interval_ms, tick_to_begin_ms, decode_ms, emit_to_recv_ms, recv_to_upload_ms, vblank_idx, vblank_step, swap_phase, refresh_ms, paced`。
  `paced` = 表示のペース（`DECODE_CORE.md` 3.6）を通ったコマ。待ち行列で待った時間は `recv_to_upload_ms` に入る。
  続けて `swaps, swap_ms, swap_max_ms, sync_late_ms, pend_waits`:
  `swaps` = 前のコマが出てからこのコマが出るまでの描画（Present）の回数（1 が理想。2 以上は UI の更新などで同じ内容を描き直している）、
  `swap_ms` = このコマの描画の終わりから画面に入った合図まで（`afterRendering` → 待機ハンドルの合図）、
  `swap_max_ms` = その間の描画で一番長かったもの、
  `sync_late_ms` = 出してよい時刻から、表に入れた sync までの時間（表示のペース。拍の sync は vblank の直後なので 0.5〜数 ms に
  揃うのが狙い。周期ぶん（16.7ms など）足されていれば 1 vblank 遅れて出ている）、
  `pend_waits` = 1 なら裏が空かないまま 100ms 待って上書きしたコマ、`dropped` = このコマを出す前に同じ vblank に重なって upload せず捨てたコマの数
  （リフレッシュより速い再生。`step` = 前に出たコマとの番号の差と合わせて見る）、`vb_src` = vblank の出どころ
  （1 = ウィンドウがあるモニターを測った値（`VblankClock`）、0 = DWM（画面全体）、-1 = なし）。`swap_phase` / `vblank_step` / `refresh_ms` もこの値で計算する。
  最後に GUI スレッドが止まった所の切り分け用: `up_wait_ms`（upload の先頭で 2 つ前のコマの GPU 処理を待った時間）、
  `up_map_ms`（入力テクスチャの CUDA の map。GL の完了を待つ）、`up_fbo_ms`（`FBO_Rendering`。ヒストグラムを積む時間を含む）、
  `up_total_ms`（upload 全体）、`kick_max_ms` / `kick_sum_ms`（前のコマが出てからの拍の sync で GUI スレッドが止まった時間の最大・合計）、
  `swap_to_gui_max_ms`（画面に入った合図が GUI スレッドで処理され始めるまでの最大。GUI の混み具合）。
  続けて `miss`（取りこぼしの原因。下の `miss` の説明）、`target_fps`（選んだ再生速度の fps）、`cap_fps`（デコードの上限。0 = なし）、
  `over`（1 = リフレッシュより速い再生 = 一番新しいコマを出す、0 = 通常のペース）。
  最後に GPU の時刻（GL のタイムスタンプ。GPU の時計は 1 秒ごとに mono_now_ns に合わせる。読めなければ -9999）:
  `proc_q_ms`（このコマの engine の GL の処理を CPU が出してから GPU で始まるまで = GPU の待ち行列）、`proc_gpu_ms`（GPU で始まってから
  終わるまで。ほかの処理に割り込まれた時間も入る）、`proc_end_to_sync_ms`（処理が GPU で終わってから表に入れた sync まで。負なら sync の
  時点で処理が終わっておらず、描画が GPU で待った）、`proc_end_to_v_ms`（処理の終わりから狙った vblank V まで = 余裕。V は表示のペースの
  コマだけ = 出してよい時刻 ＋ 1 周期 ＋ 0.5ms）、`rnd_q_ms`（描画を CPU が始めてから GPU で始まるまで）、`rnd_gpu_ms`
  （描画が GPU で始まってから終わるまで。engine の処理を待った時間も入る）、`rnd_end_to_v_ms`（描画が GPU で終わってから V まで。
  負なら V に間に合っていない）。
  続けて変換のストリームの CPU コールバックの時刻（upload したコマだけ）: `data_ready_ms`（デコーダがコマを送ってから、変換のストリームが
  そのコマの `decode_ready` を待ち終えるまで = タイルのデータが表示用 GPU に揃うまで。別 GPU からの転送の遅れが入る）、`conv_done_ms`
  （揃ってから変換が終わるまで）、`ready_to_v_ms`（揃ってから狙った vblank V まで。負なら V の時点でデータが揃っていない）、
  `interop_nb`（1 = 変換のストリームが non-blocking）、
  `hist_gpu_ms`（ヒストグラムのコンピュートシェーダの GPU の時間。GL タイムスタンプ。ON のときだけ）、
  `disp_prio`（変換の CUDA ストリームの優先度。最高は負の値、0 = 既定）、
  `not_ready`（前の行からこの行までに、裏のコマの GPU の処理が終わっておらず入れ替えを見送った sync の数。vsync オン）、
  `ready_lat_ms`（upload を始めてから、そのコマの GPU の処理が終わるまでの直近 32 枚の最大。`VideoEngine::readyLatencyMs`。計測だけ）、
  `gpu_work_ms`（1 コマの GPU の仕事 = 変換＋GL の処理。待ち時間を含まない。直近 32 枚の 9 割の値。`VideoEngine::gpuWorkMs`。計測だけ）、
  `ready_span_ms`（1 コマに要る時間。直近 64 枚の 99 パーセンタイル。`VideoEngine::readySpanMs`。表示の間隔を決める）、
  `feedback`（1 = 表示側の取りこぼしを表示の実績 = DXGI の表示の統計で判定している。0 = 画面に入った間隔から推測）。
  `miss` は 0 なし / 1 表示側 / 2 GUI / 3 処理。`[present]` の 5 秒ごとの行に、表示側の遅れの手がかり（合図から Present までの最大と
  1 周期を超えた回数、2 vblank 以上画面に残った present の数）を出す。
  - 受け渡しの内訳: 刻み（`fps_thread` が `g_last_tick_ns` に記録）→ デコード開始（`processFrame`）→ 送出（`stamp_frame_times`）
    → GUI の受け取り（`decode_view` の先頭）→ upload の先頭。時刻は `VideoFrame::t_*`（`mono_now_ns`。QPC の ns でスレッドをまたいで比べられる）。
    `tick_interval_ms` は前に出たフレームの刻みとの差。受け取り待ち（`drop_flag`）で遅れたデコードは `tick_to_begin_ms` に出る。
  - 実際の vblank: `DwmGetCompositionTimingInfo`（`qpcVBlank`・`qpcRefreshPeriod`・`cRefresh`）から、画面に入った後の最初の vblank の番号
    （`vblank_idx`。時刻の差から数える。DWM の `cRefresh` は `qpcVBlank` と食い違うことがあったので使わない）、
    前のフレームとの差（`vblank_step`。29.97fps を 120Hz で出すなら 4 が正常で、約 10 秒に 1 回 5）、合図がリフレッシュ周期のどこで
    来たか（`swap_phase` 0..1。1 に近いほど vblank の直前でぎりぎり）。以前の Qt の窓の経路では swap が vblank を待たずに戻り、
    swap の時刻だけでは実際に出た vblank が分からなかったための値（DWM の遅れが一定という前提）。今は表示の統計（`feedback`）が確か。
  `upload_interval_ms`（そのフレームの upload の間隔）と `present_interval_ms` を並べると、ばらつきがデコード・受け取り側か表示側かを切り分けられる。
- 実測（2026-11、4K 29.97fps・59.94Hz、HUD と動画情報を表示）: Canvas 版の推移グラフでは表示間隔が vblank 2 回以外になったのが 9.1%
  （σ 4.5ms）、乱れは性能 HUD の更新（250ms）の周期にそろっていた（upload→表示が 6ms → 15〜20ms に伸びて次の vblank へ押し出される）。
  推移グラフを C++ の `SparklineItem` に置き換えた。
- 実測（同じ素材、120Hz のモニター。上の 59.94Hz は誤りで、実際の vblank で数え直した）: 推移グラフを置き換えた後も、4 vblank 以外が約 10%。
  `swap_phase` が 0〜1 に一様（刻みと vblank がずれていく）で、境目を通る 1〜2 秒のあいだ 5・3 が交互に出ていた。
  さらに 29 コマごと（キーフレーム）に `decode_ms` が 3.4〜5.3ms。表示を vblank に合わせる（`DECODE_CORE.md` 3.6）ようにした。

## 14. 画像処理を 1 つ足す手順

1. **設定**: `AppSettings`（`__global__.h`）に ON/OFF と値を足す。`logfile_control.cpp` の `[Filter]` に読み書きを足す。
2. **シェーダ**: 処理パスなら `shaders/` に `.frag` を足し、`VideoEngine::initialize` で読み込んで `shader` を作る（パスは 2 節の注意どおり）。
   `FBO_Rendering` のパスの並びに足す（`passes[]` の大きさも）。表示専用なら `zebra.frag` に足す（`fbo` を変えないこと）。
   uniform の場所は初期化で取り、`setShaderUniformEnable` で値を送る（画面サイズに比例する値は `FBO_Rendering` で）。
3. **QML との窓口**: `PlayerController` に ON/OFF の `Q_PROPERTY`（`filterChanged`）を足し、値は `setFilterParam` / `filterParams` のキーに足す。
   変更したら `engine_->filter_change_flag = true`。`allFiltersOff` にも足す。
4. **UI**: `qml/` に `XxxParams.qml` を作り `FilterPanel` のタブに置く。`qml.qrc` と `qml/qmldir` に登録して qmake（`QML_UI_CORE.md` の 1 節）。
5. **確認**: 8bit / 10bit の両方の素材、パス数の偶奇（上下が逆にならないか）、ヒストグラム・画像保存・エンコードに入るか（表示専用なら入らないか）。
6. **資料**: この資料の 5 / 6 / 8 節と `manual.html` の「画像処理」。

## 15. Widgets 版（GLWidget）との違い

- 常に 8bit 経路。処理パスは ガウシアン / ソーベル / 平均化 の 3 つ（固定 7×7 のカーネル、`u_radius = 0`、ソーベルは `u_mode = 0`）。
  画像補正・色補正・トーンカーブ・表示ツールは無い。
- 上下反転を 1 パス目だけにする修正は同じ。
