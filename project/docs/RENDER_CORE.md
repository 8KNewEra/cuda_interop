# 描画（表示）のコア

デコーダから届いたコマを処理して画面に出すまでのうち、「いつ・どのコマを・どう出すか」の詳細。
コードのコメントは短くし、理由・経緯・実測はここに書く。
デコードの側は `DECODE_CORE.md`、画像処理（処理パス・表示ツール・ヒストグラムなど）は `IMG_PROCESS_CORE.md`、UI は `QML_UI_CORE.md`。

> **移行中（D3D11 化の第 2 段階 2-1。2-3 でこの文書を書き直す）**: 組（`Slot`）は表示の大きさのテクスチャ（RGBA16。
> 大きさは画面の大きさの最大 `displayCap_`）＋ そのコマのヒストグラムの受け皿になり、全解像度の画像は組に持たない
> （`FrameStore`。最後に処理したコマだけ。置き場は D3D11 のテクスチャ（RENDER_TARGET 付き）を CUDA に取り込んだもの。
> cudaMallocArray より変換が速い）。組は軽いので `SlotMaker`（別スレッドで作る）は無くした。
> 映す範囲（ズーム／パン）は VideoItem が `setView` で engine に渡し、次に描くコマから使う。新しいコマが来ない
> （一時停止など）ときは今のコマを描き直す（`redisplay`。同じコマなので表示の計測には数えない）。それまでの間は、
> 表のコマが映している範囲から読み替えて貼る。処理の GPU の時刻（CSV の proc_*、gpuWorkMs）は GL のタイムスタンプではなく、
> 変換の終わりの CPU コールバックの時刻に、そこから処理・ヒストグラム・表示の終わりまでの CUDA のイベントの間隔を足したもの
> （処理の終わりにコールバックを置くとストリームが止まるため）。
>
> **2-2（表示の D3D11 化）**: 画面の描画は GL をやめ、Qt Quick を D3D11 で描く（`QQuickGraphicsDevice::fromDeviceAndContext` で
> swapchain のデバイスと immediate context を渡し、canvas を `QQuickRenderTarget::fromD3D11Texture` で描く先にする。
> GL ⇔ D3D11 の受け渡し `GlDxInterop` は無くした）。
> - 組のテクスチャは swapchain と同じ D3D11 のデバイスの R16G16B16A16_FLOAT（RENDER_TARGET 付き）を CUDA に取り込んだもの
>   （`DisplayTexture`。surface は作ったまま持つ。表示の縮小 `display_view.cu` は半精度で書く）。VideoItem は QRhiTexture で包んで貼る
>   （`QSGD3D11Texture::fromNative` は RGBA8 としてしか包めない）。表を入れ替えるのは VideoItem だけ（HistogramItem は入れ替えない）。
> - 順番は `D3D11FrameSync` の共有フェンス 2 本（`ID3D11Device5::CreateFence` を CUDA に取り込む。GPU の上で待つ。CPU は完了値を読むだけ）:
>   wrote（engine が組を書き終えたら CUDA が進める。描画は表のコマの値を `ID3D11DeviceContext4::Wait` で待ってから貼る。
>   vsync オンで処理が終わったかの判定もこの完了値）、drawn（描画のたびに進める。engine の CUDA は次のコマの仕事の前と、
>   表から外した組に書く前にその値を待つ）。以前の `DrawOrderFence`（D3D12 のフェンス）・`DrawDoneWaiter`・GLsync・
>   GL の名前の遅延削除（retireGl）と、CPU が描画の終わりを待つ経路（CUDA_VIEWER_DRAW_ORDER=cpu）は無くした。
> - 描画の GPU の時間（renderGpuMs・CSV の rnd_*）は D3D11 の timestamp クエリの間隔と、drawn の完了を待つ専用のスレッドが
>   記録した終わりの時刻から出す（始まり = 終わり − 間隔）。
> - 表示用の GPU は、メインのモニターをつないでいる DXGI のアダプタと同じ LUID の CUDA のデバイス（GL の文脈から探すのをやめた）。
>   swapchain もそのアダプタに作る。engine の GL の文脈は、GL 版の処理パスと比べるとき・CUDA_VIEWER_FRAMES=gl のときだけ作る。

## 0. 全体の流れとファイル

```
デコーダ → PlayerController::decode_view → presentQueue_ → tryPresent（出す sync G を決める）
  → VideoEngine::upload（変換）→ FBO_Rendering（処理。裏の組へ）→ commitBack（処理済みへ）
  → vblank の拍 onVblankTick → kickPresent → PresentHost::renderFrame（sync: syncFront で表へ → 描画 → Present）
  → 待機ハンドルの合図 → onPresentShown → onFrameShown（計測・UI の通知）
```

| ファイル | 役割 |
|---|---|
| `src/qmlui/presenthost.*` | 見える窓、いつ描いて Present するか（1 章） |
| `src/qmlui/dxgiswapchain.*` / `d3d11framesync.*` / `displaytexture.*` / `quickinputforwarder.*` | スワップチェーン・描画と CUDA の順番（共有フェンス）・組のテクスチャ・入力の受け渡し |
| `src/qmlui/vblankclock.*` | ウィンドウのモニターの vblank の時刻と周期、拍 |
| `src/qmlui/draworderfence.*` / `drawdonewaiter.*` | 描画と次のコマの処理の順番（GPU で / CPU で） |
| `src/qmlui/videoengine.cpp` | upload・処理・拍・描画の前後・画面に出たコマの計測 |
| `src/qmlui/videoengine_ring.cpp` / `slotmaker.*` | 組の輪（6 章）と、組を作る・消すスレッド |
| `src/qmlui/playercontroller.cpp` | 表示のペース・表示の間隔・デコードの上限・UI の通知（2〜5 章） |
| `src/qmlui/presenttimeline.*` / `presenttrace.*` / `perfmeter.*` | 表示の統計・Present ごとの記録・性能 HUD の集計 |
| `src/qmlui/guiactivity.*` / `src/main/gpuworklog.*` / `src/main/renderdebug.*` | 診断（9 章） |

## 1. 表示の窓と拍

### 1.1 PresentHost（自前の DXGI スワップチェーン）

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
    （1.3 の「次のコマの upload」）。拍（`kickPresent`）の UpdateRequest は見えない `QQuickWindow` が受けて、描けるならその場で 1 枚描く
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

### 1.2 拍（描くのは要る vblank だけ）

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
- 次の描画で表に入るコマが無ければ描かない（`frameDue`）。表の変わらない Present は待ち行列（1 枚）をふさぎ、それが画面に入るまで
  （画面合成を通るので 2 vblank 後）次の描画ができない。240Hz・2 vblank ごとで遅れたコマの約 4 割がこれだった（保険のタイマーが
  出してよい sync の前に kickPresent していた）。
- 保険のタイマー（`releaseTimer_`）: 拍が来ないとき（時計が止まった）のために、出す vblank の 1 つ前の vblank の 1/4 周期後にも拾う。
  出してよい時刻は 2 つ前と 1 つ前の vblank の間なので、それより前に拾うと 1 vblank 早く出てしまう。
- 描かない vblank は拍を処理し終えたときに `vblankDrawIssued` を出す。1 コマに要る時間には最後に描いた拍の値を使う
  （描かない拍から測ると描画を積むまでの分が入らず、1 つ下の間隔で収まると誤る）。

### 1.3 描画と次のコマの処理の順番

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

### 1.4 GPU 上の受け渡し（フェンス）

- GPU 側の順序はフェンスで渡す（engine が書くのは裏の組だけ、描画が読むのは表の組だけ。6 章）。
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

## 2. 表示のペース（vblank に合わせて出す。PlayerController）

### 2.1 基本

- 以前は届いたコマをすぐ `upload` していたので、画面に出る時刻 = 刻み（`fps_thread`。steady_clock）＋ デコード時間 ＋ GUI の待ち。
  刻みと画面の vblank は別の時計なのでゆっくりずれ、境目を通るあいだ swap の約 1ms の揺れで 5・3・5・3 vblank と行ったり来たりした
  （120Hz で 29.97fps の素材、10〜17 秒ごとに 1〜2 秒。キーフレームのデコード約 4ms も境目で効いた。実測は 9.2）。
- **描画は PresentHost（GUI スレッド）**（1.1）。自前のフリップ型スワップチェーン（待ち行列 1 枚）の待機ハンドルを
  `QWinEventNotifier` で受けるので、GUI スレッド（コマの受け取り・upload・デコードへの返事・UI）は Present で止まらない。
  以前は Qt の窓で、GUI スレッドで描くと（basic）vsync オンの swap が前のコマが画面に出るまで止まり、リフレッシュ以上の再生が
  54〜56fps / 110〜116fps に張り付いた。描画スレッド（threaded）に分けても、swap の排他・拍の空回り止め・描画の開始の遅らせ等の
  対処が環境ごとに崩れたので、表示の経路ごと作り直し、Qt の窓の経路は削除した（2026-11-27）。
- engine は表示の組（fbo・tempfbo・ヒストグラムのプロット先・その CUDA の登録）を **2〜4 組の輪**で持つ（表示用 GPU の空きメモリで決める。
  6 章）。engine は「裏」にだけ書き、書き終えたコマは「処理済み」に並べ、描画は「表」だけを貼る。
  表へ入れるのは sync（`VideoItem::updatePaintNode` → `VideoEngine::syncFront`）。
- 安定した順方向の通常再生（`render_active_`・一時停止でない・逆再生でない・エンコードしていない・シークの保持中でない）だけ、
  `decode_view` は届いたコマを待ち行列 `presentQueue_` に置く。**書く組があり**（`VideoEngine::backFree`。無ければ `backFreed` = sync で表に入れた直後に再開）、
  **処理を始める時刻**（出す sync の、処理に要る時間 `readySpanMs` 前）になったら `tryPresent` が次に出すコマを選んで処理しておき（`showFrame` → `upload` → 返事）、そのコマを出す vblank V と
  **出してよい時刻**（V の 1 つ前の vblank − 0.5ms。`VideoEngine::setNextRelease`）を付ける。
  - `syncFront` は出してよい sync（`releaseGen`）より前の sync では入れ替えない。GPU の処理が終わっていないコマも入れない（6 章）。
  - **拍**（`VideoEngine::setHeartbeat`。表示のペースの最中だけ）: 描くのを vblank ごとに多くても 1 回へまとめる。
    `VblankClock` のスレッドが vblank のたびに GUI スレッドへ拍を届け（`onVblankTick`。取りこぼした vblank も数える。これが sync の回数
    `syncGen`）、描くのは出してよいコマがある vblank（`frameDue`）と、止めていた UI の更新が表示の間隔ぶん溜まった vblank だけ（`kickPresent`）。
    ウィンドウに来る UpdateRequest（UI の更新の requestUpdate）は止めて印だけ付け（`eventFilter`）、次に描くときに一緒に描く。
    拍をやめるとき（一時停止・シークなど）止めていた更新を描く。
  - **次のコマはこの vblank の描画の後に積む**: 描いた vblank は Present の直後（`notePresentIssued`）、描かない vblank は拍を処理し終えたとき
    `vblankDrawIssued` を出し、`PlayerController` が待っていたコマ（`plannedGen_`）を `tryPresent` で処理する。描画が次のコマの
    変換・処理の後ろに並んで vblank に遅れることがない。
    拍が来ないとき（時計が止まっていた）の保険に、出してよい時刻の 1/4 周期後にもタイマー（`releaseTimer_`）で拾わせる。
  - 以前（Qt の窓）は swap の戻りを拍にしていた。その経緯（拍なしの sync では 40fps、周期の真ん中のタイマーでは 30〜46fps で乱高下、
    すぐ戻る swap の空回り、拍の通知の 1 つずれで 55fps、10bit のウィンドウのちらつきへの描画の遅らせ `CUDA_VIEWER_RENDER_DELAY`）は
    経路と一緒に削除した。ちらつきの本当の原因は GPU の処理が終わっていないコマを出していたことで、`syncFront` で対処している。
  - upload はその vblank より前に済ませておくので、upload の時間や GUI の混み具合で出る vblank がずれない（以前の「upload を始める時刻」の
    見込みは要らなくなった）。
  - 理想の表示時刻 = 起点 ＋ k × 1 コマ（fps × 再生速度から）。計算で決まるので測った時刻の揺れが入らない。
    起点 = 最初のコマが届いた時刻 ＋ max(1 コマ, 25ms か 2 コマの短い方)（待ち行列にほぼ 1 コマ溜まり、キーフレームの遅れを吸収する）。
    V = 理想の時刻に一番近い実際の vblank（`VideoEngine::vblankGrid`）。前のコマの vblank より後（同じ vblank に 2 枚出さない）、
    今から間に合う一番早い vblank（upload の CPU 時間の移動平均の後の最初の vblank の次）以降。
  - vblank の時刻と周期は、ウィンドウがあるモニターで測る（`VblankClock`、`src/qmlui/vblankclock.*`。専用スレッドが
    そのモニターの DXGI 出力で `WaitForVBlank` を回して時刻を記録し、周期は間隔の移動平均。ウィンドウを別のモニターへ移したら取り直す）。
    測れないときだけ DWM（`DwmGetCompositionTimingInfo`）に戻る。DWM は Windows 8.1 以降 hwnd を指定できず画面全体（メインのモニター）の
    値しか返さない（メイン 120Hz・ウィンドウ 60Hz のとき 120Hz の格子で出していた）。
  - ずれが溜まって選ぶ vblank が 1 つ動くのは 1 回だけ（120Hz で 29.97fps なら約 10 秒に 1 回、5 vblank のコマが 1 枚）。
  - 表示が追いつかないときは起点を取り直さず、理想の時刻を過ぎたコマを upload せずに捨てて追いつく（再生の速さを保つ）。
    取り直すのは 0.25 秒（または 4 コマ）以上遅れたときだけ（2 コマ遅れで取り直していた頃は、4 倍速が画面 60fps のとき
    再生そのものが 60fps = 実質 2 倍速に落ちていた）。
  - 裏が空かないまま 100ms 経ったら（最小化などで描画が止まっている）、まだ出ていないコマを上書きして進める（`presentTimer_`）。
- 使わない条件: 一時停止・シーク・コマ送り・逆再生・エンコード、vsync オフ、DWM の時刻が取れない、`CUDA_VIEWER_PACING=0`。
- 音声は従来どおりデコード側の映像位置（`play_pos_us_`）に合わせるので、待ち行列と裏のぶん（1〜2 コマ）音が先に出る。
- Widgets 版（MainWindow）は従来どおり（すぐ出す）。

#### 何回目の sync で入れるか（G）

- **入れる sync**（`PlayerController::tryPresent` → `setNextReleaseGen`）: 時計は vblank の拍に揃える。
  コマごとに「何回目の sync で表に入れるか」（G。`VideoEngine::syncGen` で数える）を決め、`syncFront` はそれより前の sync では
  入れ替えない。最後の sync（回数・時刻 = `lastSyncNs`）から先の sync は 1 周期ごとに来るとして数える（周期は vblank の時計の測り値。
  長さだけ使い、位置は使わない）。リフレッシュより速い再生は前の G の N 回後（間に合わなければ今から間に合う一番早い sync）、
  通常のペースは理想の時刻に一番近い時刻に出る sync（前の G の N 回後以降）。
  以前は出してよい時刻を vblank の時計（VblankClock）の位置から決めていて（V の 1 つ前の vblank − 0.5ms）、拍の sync とその時計が
  ずれると入る sync が前後し、3 vblank ごとに出すはずが再生を続けると 2 と 4 の交互になって映像ががくがくした（録画では正常。
  絵は正しく、出る vblank だけずれた）。時刻（sync G の半周期前）は CSV（`sync_late_ms` など）と保険のタイマー（sync G の 1/4 周期後）
  にだけ使う。デコーダの「送らずに捨てる」の見込み（`g_vblank_anchor_ns`）はまだ vblank の時計（見込みだけで、外れても表示は崩れない）。

### 2.2 処理を始める時刻

- **処理を始める時刻**（`tryPresent`）: 出す sync の、処理に要る時間（`VideoEngine::readySpanMs`。upload の始めから GPU の処理の終わりまで。
  順番待ちを含む。画面に出たコマの直近 64 枚の 99 パーセンタイル）前。それより前なら待つ（この vblank の描画を積むまで。`vblankDrawIssued` で戻る。2.2）。今すぐ処理すると処理済みのコマを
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
- G が今から間に合う一番早い sync より後なら、この vblank の描画を積むまで待つ（`vblankDrawIssued` で `tryPresent` に戻る）。
  G == gMin なら今すぐ（時刻で比べると必ず待つことになり、ずっと先送りして映像が止まった）。
- 描画を待つあいだ（`drawPending`）は G == gMin でも待つ。`tryPresent` へは裏が空いた・データが揃ったの知らせでも来るため（1.3）。

### 2.3 リフレッシュより速い再生

- **リフレッシュより速い再生**（正確には「出せる速さより速い再生」: 1 コマが、vblank × 表示の間隔 `presentEveryN_` の 0.95 倍より短い。
表示の間隔が 2 以上なら、リフレッシュより遅い再生でもここに入る。例: 240Hz で表示用 GPU が 2 vblank ごとにしか出せないとき、
60fps の 4 倍速 = 240fps。以前はリフレッシュとだけ比べていたので、出せないコマ（16K の 4 倍速で約 84 コマ/秒）もデコード・転送・
展開してから表示の前で捨て、表示用 GPU の 1 割強が無駄だった。表示の間隔が変わったら決め直す: `setPresentInterval` → `updatePacing`）は理想の時刻を使わない。**デコードは再生速度の刻み**（`fps_thread`）に
任せ、デコーダが追いつかなければその上限の速さで回る（vsync オフと同じ進み方）。表示は vblank ごとに、そのとき**データが揃った**
一番新しいコマを 1 枚出す。
- **データが揃ったコマだけを出す**: 待ち行列は「揃った一番新しいコマ」とそれより新しい未着のコマ（最大 3 枚 = 先行の上限）。
  揃ったかは `decode_ready` を待たずに調べる（`PlayerController::frameDataReady` = `cudaEventQuery`）。それより古いコマは upload せずに
  捨てて返事をする（`pruneOverRefreshQueue`。返事は次のデコードを促さない = 刻みに任せる。促すと再生速度より速くデコードしてしまう）。
  裏が空いても揃ったコマが無ければ 1ms おきに見直す（`readyPollTimer_`）。CSV の `dropped` は、このコマの前に捨てた数（デコーダが送らずに
  捨てた数を含む）。
  - 通常のペース（理想の時刻）も同じく、揃っていないコマは裏に描かずに待つ。起点（理想の時刻の始まり）は揃うのを待った後の今より前にしない。
    遅れを取り戻すために捨てるのは、次のコマも揃っているときだけ。捨てた・あふれたコマの返事は次のデコードを促さない。
    以前は通常のペースに漏れていて、16K 10bit・4 GPU・圧縮なしの 4 倍速でヒストグラムを開くと上限 61.2fps が掛かって通常のペースに移り、
    届いたコマをすぐ描いて 30fps・ちらつき、捨てるたびにデコードを促して届く数（71）が表示を上回り続け「待ち行列があふれた」が続いた。
  - 以前は一番新しいコマを揃ったかどうかによらずすぐ裏に描いていた。16K 10bit・4 GPU・圧縮なしではデータが揃うのが送ってから約 19ms
    （多いと 29ms）後で、表示の GPU の処理がデータを待って vblank に遅れ（表示側の揃うまで待つ仕組み（IMG_PROCESS_CORE）が同じ絵を続けて出す）、
    それを見たデコードの上限が等倍まで下げていた。遅れを待ち行列の 3 枚で吸収し、揃ったものから出す。
- **表示しないコマを送らない**: 一番新しいコマを出す方式で、どのみち次のコマに置き換えられて出ないコマは、デコーダが別 GPU からの転送
  （圧縮を含む）・表示用 GPU での組み立て・GUI への受け渡しをせずに捨て、番号と再生位置だけ進める（`nvgpudecode::publish_decode_frame` /
  `can_skip_for_display`。デコード自体は続ける。HEVC は前のコマを参照するため）。
  - 捨てたコマはリング（`ringNo`）を回さない。次のデコードは同じ枠へ入る。以前は回していたので、GUI が出す vblank を待って持っている
    コマの枠まで一周して上書きしていた（60Hz・全部の画像処理で 1 コマ約 33ms・3 vblank ごと、捨てる約 190 コマ/秒のとき、表示用 GPU で
    デコードしたタイル（画面の 1/4）だけが新しいコマになって絵が割れた。2026-11-27）。枠を使うのは GUI に渡したコマだけなので、
    未受け取り（`max_decode_ahead`）と GPU の読み終わり（`wait_slot_consumed`）の勘定で守られる。
  - 判断: このコマのデータが揃う見込みの時刻（今 ＋ データの遅れ）の次にコマを選ぶ時刻に、次のコマのデータが揃う見込み（今 ＋ 次のコマが出てくる間隔 ＋
    データの遅れ ＋ その 2 つのばらつき（平均からの差の絶対値の指数移動平均）の 2 倍）が間に合うなら、このコマは次のコマに置き換えられて
    出ないので送らない。間に合わないかもしれなければ送る。以前の余裕は決め打ちの「×1.25 ＋ 1.5ms」（16K の 4 倍速で約 3.9ms）で、
    コマを選ぶ間隔 8.3ms（240Hz・2 vblank ごと）のうち捨てられるのが 3% だけになり、届いた 216 コマ/秒のうち出たのは 112 だった。
    データの遅れは送ってから `decode_ready` までの時間（`record_decode_ready` が `cudaLaunchHostFunc` で揃った時刻を書き、`harvestDataLatency`
    が指数移動平均にする）。次のコマが出てくる間隔は、刻みの間隔（`g_tick_period_ns`。fps_thread が再生速度・デコードの上限を
    掛けた値を置く）と 1 コマのデコードにかかる時間（刻みを受けてから送るか決めるまで。指数移動平均）の長い方。以前は前に送るか
    決めた時刻からの間隔を測っていて、GUI の受け取りを待った時間が入るので、捨てない → 受け取り待ちで間隔が延びる → 延びた間隔では
    間に合わないと見て捨てない、から抜けられなかった（240Hz・重い画像処理で捨てる 0・デコーダ 30%・進み 60 コマ/秒。60Hz の同じ処理は
    捨てる約 210・進み 230。2026-11-27）。
    表示の裏が空いている（`g_display_back_busy` が偽。届けばすぐ描かれて必ず出る）ときも送る。組の輪（3 組以上）では書く組はたいてい
    空いていて、届いたコマもすぐには描かれず次にコマを選ぶ時刻（出す間隔ごと。`tryPresent`）に選ばれるので、出せる速さより速い再生の
    最中は常に真にする（以前の「待ち行列にコマがある・裏が埋まっている」では捨てる判断に入らず、16K の 4 倍速で届いた 200 コマ/秒・
    出た 65 と、出ないコマも転送・展開していた）。「次の vblank」は、コマを選ぶ時刻の格子（最後に選んだ時刻 `pickAnchorNs_` から
    出す間隔ごと）で数える。
  - GUI が書く値（`PlayerController::syncDecodeSkip`。待ち行列・裏の状態が変わるたび）: `g_decode_skip_active`（vsync オンの
    リフレッシュより速い再生の最中）、`g_display_back_busy`、`g_vblank_anchor_ns / g_vblank_period_ns`（コマを選ぶ時刻の格子。起点は最後に選んだ時刻、まだなら vblank。周期は vblank × 表示の間隔 = 出す間隔）。
  - 捨てた数は次に送るコマの `VideoFrame::decode_skipped` に載せ、デコードの速さ（上限の判断）と `dropped` に足す。
  - 以前は表示の直前で捨てていたので、捨てるコマも表示用 GPU へ流れ込み続け（16K 10bit・4 GPU・圧縮なしで約 26GB/s）、表示の GPU の処理が
    vblank に間に合わずデコードの上限が 60 に下がっていた（進み 71.5 → 60 コマ/秒）。
  - 最初に入れた条件（待ち行列にコマがあれば送らない）は、待っていたコマが裏に回った直後に次に出すコマが無く（新しくデコード・転送するので
    間に合わない）表示が 50fps に落ち、それを見たデコードの上限が等倍まで下げていた。
  判断はデコードのスレッドが 1 コマに 1 回だけ行うので、タイルごとに割れない。シーク直後・コマ送り / 戻し・逆再生・エンコード中・一時停止・
  vsync オフは必ず送る。`CUDA_VIEWER_DECODE_SKIP=0` で使わない（診断用）。
- 再生の速さ = min(選んだ再生速度, デコーダの上限)。表示はリフレッシュの速さ（60Hz なら 60fps）。1 vblank に進むコマ数は
  揃わない（8K 120fps の 2 倍速でデコード約 150fps なら 2 と 3 が混ざる）。動きの速さが揃うことより、選んだ再生速度
  （届かなければデコーダの上限）で回ることを優先する。
- 以前は 1 vblank に進むコマ数を揃えていた（`stepK_`。デコードが追いつかなければ数を下げ、表示を一定にする）。8K の 2 倍速で
  デコーダの上限 150fps より遅い 120 コマ/秒に落ち、数を上げて試すたびに約 1 秒カクついたのでやめた。さらに前は待ち行列（2 コマ）から
  捨てるコマを選んでいて、1 vblank に 2 コマまで = 60Hz で 120 コマ/秒が上限だった。

### 2.4 デコードへの返事

- **返事のたびに次のデコードを促す**: 待ち行列から出した（捨てた）コマの返事のあとに `processFrame` も呼ぶ（`replyDecode(kick)`）。
  刻み（`fps_thread`）だけに任せると、返事が遅れて刻みが 2 回来たときに `drop_flag` が 1 回分しか覚えられず刻みが消え、再生が遅れる
  （性能 HUD の更新 250ms ごとに 1 回消えて、60fps の素材が 55.8fps になっていた）。消費は表示のペースが理想の時刻で決めるので、
  デコードは空きがあれば進めてよい。先行の上限（`inflight_frames < 2`）は変わらない。待ち行列を空けて刻みの経路へ戻るときは促さない。
- **受け取りの返事**: 待ち行列のコマは出したときに 1 枚ずつ `receve_decode_flag` を直接呼ぶ（Queued）。`decode_please` は
  SingleShotConnection を 1 回の emit で全部動かすので、待ち行列の経路では使わない（使うと 2 枚分の返事が 1 回で出る）。
- **リングの勘定は変わらない**: 待ち行列のコマは「GUI の未受け取り ≦ 2」（デコードの先行の上限 = `inflight_frames < 2`）の枠そのもの。
  あふれたら（来ないはず）古い方を捨てて返事をする。
- 使わない経路へ移るとき（`decode_view` に待ち行列を通らないコマが来た・一時停止・逆再生・エンコード設定を開く）は `flushPresentQueue`。
  一時停止は待っていた最後のコマを出してから止める。ファイルを閉じるときは捨てる（デコーダごと止める）。

### 2.5 vsync オン / オフ

- **vsync オン / オフ**は NVIDIA ドライバの「垂直同期」設定（DRS の `VSYNCMODE`）に合わせる（`DisplayProbe::vsyncPolicy`、起動時に 1 回。
  `g_vsync_swap_interval` / `g_vsync_paced`、`__global__.h`。動画情報の「Vsync」に出る。設定の変更は再起動で反映）。
  このアプリのプロファイル → 全体プロファイル → 既定 の順に読む。アプリに任せる（既定）/ 強制オン / フリップ間隔 → オン、
  強制オフ → オフ、高速（Fast Sync）→ すぐ描く、読めない（NVIDIA 以外）→ オン。G-SYNC の設定は表示だけ（動きは変えない）
  動画情報の表記は短くする: `On` / `On (adaptive)`（強制オン・アダプティブ）/ `Off` / `Fast Sync`、G-SYNC が有効なら ` · G-SYNC`
  （全画面のみなら ` · G-SYNC (fullscreen)`）。どの設定（強制オン・アプリの設定、このアプリ / 全体 / 既定）から決まったかは
  `RENDER_DEBUG=1` のログ `[display] vsync:` に出す。
  - オン（1 以上）: 表示のペースで vblank に合わせて出す。**リフレッシュより速い再生も同じ**で、vblank ごとに 1 コマを選び、
    同じ vblank に重なるコマ（次のコマの理想の時刻もその vblank に丸まる）は upload せずに捨てて返事だけする（`tryPresent`、CSV の `dropped`）。
  - オフ（0）: 表示のペースを使わず、届いたらすぐ描く（ティアリングは覚悟。ベンチマーク向け。描画 fps = upload の数）。
    裏に描いたコマは次の sync ですぐ表に入る。入る前に次のコマが来たら上書きする（最新のコマが出る）。
  - 以前はリフレッシュより速い再生だけすぐ出していて、16K 2 倍速（119.88fps、120Hz）で swap が毎回約 10.7ms ブロック
    （vsync ではなく GPU 待ち。swap interval 0 でも同じ）し、その間に届いた 2 コマを続けて upload して 1 枚目が出ないまま上書きされ、
    無駄な変換で GPU がさらに重くなって画面に出るのは 60fps に張り付いていた（HUD の描画 fps 約 120 は upload の数）。

## 3. 表示の間隔（何 vblank ごとに出すか）

### 3.1 決め方と経緯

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
  出せる速さ（リフレッシュ ÷ N）より速い再生では、出ないコマはデコーダが送らずに捨てる（2.3）。表示用 GPU に流れ込む
  コマ（転送・展開・変換の取り合い）が減るのが、展開の負荷への対処。
- 下げてすぐ上げた（境目にいる）ときは、次に下げるまでの間を倍にする（`noteIntervalRaise`。最大 16 秒）。初めから 1 秒待っていた頃は、
  ファイルを開いた直後や重い処理を外した後の戻りが毎回 1 秒遅れた。
- 間隔を変えたら、リフレッシュより速い再生かを決め直す（`setPresentInterval` → `updatePacing`）。

## 4. リフレッシュより速い再生のデコードの上限

- **デコードの上限（表示を落とさないための余裕）**: デコーダを上限で回すと表示の GPU（タイルを集める GPU）に余裕が無くなり、
  描画・Present が vblank に間に合わず表示が半分以下に落ちた（16K 60fps・4 GPU・圧縮なしの 4 倍速: デコード 135fps で
  表示 24〜32fps、`swap_ms` が 2〜3 周期・`kick_max_ms` 16〜34ms。2 倍速 = デコード 120fps なら 60fps。vsync オフは締め切りが無いので 135fps）。
  約 1 秒ごとに表示の取りこぼし（予定の vblank に出なかったコマ。処理 = GPU の処理が予定の sync に間に合わなかったのは sync の回数で、
  表示側 = 表に入った後に vblank を取りこぼしたのは、表示の実績 = DXGI の表示の統計 `PresentTimeline` で、統計が取れないときは
  前のコマから「予定の間隔 ＋ 0.5 周期」以上空いたことで判定する。予定の間隔は `presentEveryVblanks` の
  何 vblank ごとに出すか。時刻は画面に入った合図の時刻）を**原因で分けて**数え
  （`VideoEngine::classifyMiss` が分類して `framePresented` で渡す。CSV の `miss`）、表示側と処理だけを数える。GUI（画面に入った知らせが GUI スレッドに
  届くのが半周期以上遅れた = ウィンドウの移動・リサイズ、ほかの処理で GUI が止まった）はデコードを抑えても直らないので数えない。
  数えた取りこぼしが 1 割を超える区間が 2 つ続いたら（半分を超えるひどい区間なら 1 つで。16K 10bit・圧縮なしの 4 倍速で
  再生の始めが約 5 秒 16fps だった）
  刻み（`fps_thread`）の速さを届いたコマの速さ × 0.9 に下げる（リフレッシュより下げない。`applyDecodeCap` → `fps_thread::change_speed`）。
  上限がリフレッシュ ÷ 0.95 より遅い（リフレッシュより速い再生の判定に届かない）なら、リフレッシュちょうどにする
  （通常のペースは進みがリフレッシュ以下の前提。その間の値に止まると届く数が表示を上回り続けた）。
  100ms（または 6 周期）以上の止まりを含む区間は原因によらず捨てる（画面のロック・スリープの明けなど）。
  以前は止まりの長さだけで見ていて、ウィンドウの移動の 210ms の止まりで上限が 60 まで落ち、戻るのに 1 分近くかかっていた（8K 60fps の 4 倍速）。
  取りこぼしが 2% 未満なら 10% ずつ戻して試し（2 秒様子を見る）、選んだ再生速度に届いたら上限を外す。戻して大丈夫だったら、
  次に試すまでの間を初め（10 秒）に戻す（原因が無くなれば元の速さまで戻りきる）。戻して取りこぼしたら
  前の取りこぼさなかった上限へ戻し、次に試すまでの間を倍にする（10 → 20 → … 最大 160 秒）。表示のペースを抜けるとき
  （一時停止・シークなど）は刻みを選んだ再生速度に戻し、再生に戻ったら覚えた上限を使う。再生速度を変えるか別のファイルで取り直す。1 コマの重さが変わって表示の間隔（何 vblank ごと）が変わったときも取り直す
  （`resetDecodeCap`。画像処理を足した・外した。予定の vblank に遅れて間隔を上げた・それを試しに戻したときは重さは変わっていないので取り直さない）。
  以前は予定の間隔に関係なく 1.5 周期で数えていたので、重い処理で 3 vblank ごとに出すと毎回取りこぼし 100% になって上限が
  リフレッシュまで下がり、処理を外しても 10% ずつ戻るのを待って元の 240 コマ/秒まで約 30 秒かかった（16K の 4 倍速、2026-11-26）。
  上限は表示のペースの 1 コマの長さにも使う（`updatePacing` が min(選んだ速さ, 上限) で決める）。上限がリフレッシュまで下がれば
  リフレッシュより速い再生ではなく通常のペース（待ち行列 2 枚と理想の時刻）になり、コマの届き方のばらつきを吸収する。
  16K 10bit・4 GPU・圧縮なしでは運ぶ量が PCIe の上限近く（1 コマ約 400MB、vsync オフで 69fps = 約 27GB/s）で届き方がばらつき、
  待つのが一番新しい 1 枚だけのままだと、上限を 60 にしても空振りの vblank が出て 47〜52fps だった。
- 間隔の予定が変わったら今の区間を捨てて数え直す。再生の始めは予定が 1 のままなので、重い処理では予定が 3 に上がるまでの約 1 秒が
  取りこぼし 89% と数えられ、上限が 60 に下がっていた（上限が掛かるとデコーダが捨てなくなり、3 vblank に収まらず上限も戻らなかった）。
- リフレッシュの測り値は 59.99 / 60.00 と揺れるので、1% 未満の差は同じ上限とみなす（揺れのたびに掛け直していた）。

## 5. UI の通知（表示のペースの最中）

- **UI の定期更新は描画を積んだ直後へ寄せる**: 性能 HUD（`perfTimer_` 500ms。以前は 250ms）・動画情報（`infoTimer_` 500ms）・推移の記録（1 秒。
  `infoSampleTick`）の通知は、表示のペースの最中・拍で描いている間（`uiPaced`）は印だけ付け（`deferUi`）、拍の描画を積んだ直後（`VideoEngine::drawIssued` を
  Queued で受けて。次のコマの upload の後）にまとめて出す（`onDrawIssuedUi` → `flushDeferredUi`）。性能 HUD の集計（`collectPerf`。
  1.4〜2.2ms）もそこで行う。印が付いたまま次の刻みが来たら（コマが出ていない）その場で出す。拍で描いていないとき（表示のペースの外の
  描き方）はコマが画面に入った知らせ（`framePresented`）で出す。以前はコマが画面に入った知らせで出していたが、その知らせは vblank の
  ちょうどその時に届くので次の拍と重なり、QML の評価（2.4〜3.5ms）で拍が GUI スレッドに届くのが遅れ、240Hz・2 vblank ごとで遅れたコマの
  約 4 割（描き始めが締め切りに遅れた A の半分）になっていた（2026-11-29。Present ごとの記録の `gui_busy`）。
  以前はタイマーの時刻のまま出していて、`infoChanged` の評価（約 5ms）が upload の時刻に重なるとタイマーが遅れ（5→3 vblank、2.5 秒ごと）、
  追加の描画が 1 つの vblank に 3〜4 回重なると swap が 10〜16ms 止まった（6→2 vblank）。あわせて `videoInfo` / `gpus` は
  `infoChanged` / `stateChanged` ごとに 1 回だけ作って使い回す（バインディングごとに作り直していた）。
- 判定（`uiPaced`）は「表示のペースの最中か、拍で描いている」。`pacingActive`（待ち行列にコマがある・裏のコマがまだ表に入っていない）
  だけで見ていた頃は、2 vblank ごとで一番新しいコマだけを出すとき、コマとコマの間はどちらも偽になり、多くの更新がタイマーの時刻のまま
  出て拍と重なっていた（性能 HUD の QML の評価 1〜7.5ms で拍が遅れた 21 回のうち 16 回。2026-11-29）。

## 6. 組の輪（表・処理済み・裏・空き。videoengine_ring.cpp）

### 6.1 組と数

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

### 6.2 表へ入れる・作り直す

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
- 映像とヒストグラムの item は 1 回の描画（PresentHost の `renderFrame`）で両方描くので、どの sync で入れ替えてもよい。
  以前の Qt の窓では片方の item だけが描き直される sync があり、もう片方のノードが裏に回った組を貼ったまま描かれて
  前のコマや書きかけのコマが一瞬出ていた（そのための `armSwap` は経路と一緒に削除した）。
- 表示のペースは `backFree()`（書く組がある）を見て、無ければ次のコマを描かない（`backFreed` = 表に入れて組が空いたで再開）。
  すぐ出す経路（一時停止・シーク・vsync オフ）は上書きしてよい（処理済みの一番古いコマ。最新のコマが出る。CSV の `overwritten`）。
- 出してよい時刻（`setNextRelease`）付きのコマは、その時刻より前の sync では入れ替えない（2.1）。
- 大きさ・形式が変わったら表以外の組を作り直す（`rebuildRing`）。表は表示中なので触らず、空きに戻って裏にしたときに
`acquireBack` が作り直す（作ったときの大きさ・形式 `backW_` / `backH_` / `backRgba16_` が今と違えば）。
ヒストグラムのプロット先も同じ（`drawHistogram` が `histFbo` の無い組・大きさの違う組を作り直す）。
- 描画が貼っているかもしれないテクスチャは、すぐ消さずに `retiredGl_` に置き、表から外れて画面に入った描画を 2 回過ぎてから消す
（すぐ消すと名前が使い回され、item が別のテクスチャを貼ることがある）。FBO はコンテキスト間で共有されないのですぐ消す。
- VRAM は fbo・tempfbo が組の数だけ要る（16K の RGBA16 で 1 組約 1.1GB。組の数は空きメモリで決める）。

### 6.3 GL の資源を消す時期とスレッド

- 表から外れた組・作り直したテクスチャは `retireGl_` に置き、画面に入った描画を 2 回過ぎてから消す（すぐ消すと名前が使い回され、
  item が別のテクスチャを貼ることがある）。消すのは `SlotMaker` のスレッド（`destroyTextures`。16K の組は 1 つ 40〜70ms かかり、
  GUI スレッドで消していた頃は切り替えのたびに GUI が止まった）。消し終わるまで `retiredBytes_` に残し、空きメモリに足して数える。
- ファイルの後始末（`releaseFileResources` → `continueRelease`）は全部の組を外し、消し終えて GPU で終わったら `fileResourcesReleased`
  （`DECODE_CORE.md` 3.7）。

## 7. コマの入力（upload）

### 7.1 変換のストリームと優先度

- `interop_stream` は最高の優先度で作る（`displayStreamPriority`）。表示用 GPU はデコーダ（NVDEC の出力・転送・展開）で常に埋まっており、
  同じ優先度だと表示の作業が SM の割り当てで後ろに回る。最高にすると空いた SM から先に入る（実行中のブロックは止めない）。
  `CUDA_VIEWER_DISPLAY_PRIO=0` で既定。
- blocking のストリームは既定ストリーム（レガシー）と暗黙に同期する。表示用 GPU のタイルは ffmpeg / NVDEC が既定ストリームに出すので、
  blocking のままだと変換が「先のコマのデコード」の完了まで始まれず、デコーダを上限で回すと表示の処理が 3〜7 vblank 並んだ
  （16K 8bit で 34fps・10bit で 16fps。CSV の proc_q_ms 48 / 123ms、GPU での実行は 0.7 / 2.9ms）。
  `consumed` 付きのコマでは non-blocking にして自分のコマの `decode_ready` だけを待ち、代わりにデコーダは枠を使い回す前に `consumed` を待つ
  （`setInteropNonBlocking`。`DECODE_CORE.md` 5.3）。

### 7.2 データが揃ったコマだけを描く

- 揃っていないコマを裏に描くと、表示の GPU の処理がデータを待って vblank に遅れる（入れ替えを見送って同じ絵が続き 30fps、10bit ではちらつく）。
  それを見たデコードの上限が等倍まで下がっていた（16K 10bit・4 GPU・圧縮なしでデータが揃うのは送ってから約 30ms 後）。2.3 も参照。
- 圧縮転送で詰めたまま届いた別 GPU のタイルは、出すコマだけ upload で解凍する（`DECODE_CORE.md` 8.5.3）。

### 7.3 CUDA の失敗の扱い（upload と、そこから読むもの）

失敗は `CUDA_OK`（`src/main/apicheck.h`。同じ場所は最初の 5 回まで警告）で出し、壊れた絵・壊れた順番にならない手を取る。

| 失敗 | 扱い |
|---|---|
| 起動時に変換のストリーム・イベントを作れない | `VideoEngine::initialize` が false（起動できない旨を出す） |
| 変換のストリームを作り直せない（`setInteropNonBlocking`） | 既定のストリームで続ける（既定ストリームと同期するので blocking と同じく安全） |
| `decode_ready` を GPU で待てない | CPU で揃うのを待ってから変換する（揃う前のタイルを読まない） |
| 描画の合図（DrawOrderFence）を GPU で待てない | `detachDrawOrder` で CPU で待つ経路（1.3）に切り替える |
| 変換のカーネルの起動 | `launch_check` が警告（最初の 20 回）。そのコマはそのまま描く |
| 読み終えた印（`consumed`）を付けられない | 変換が終わるまで CPU で待つ（印が古いままだとデコーダが読み終える前の枠を使い回す） |
| 処理中のコマの印（`frameDone`）を付けられない | 次の回はそのコマを待たない（`frameDoneValid` を偽に） |
| スポイトのコピー・印 | そのコマは拾わない（古い値を読まない） |
| 画像保存の待ち・unmap | 保存を止めて理由を出す |
| エンコードへ渡す GL の完了の印 | エンコードを止める（`abortEncode`。完了前の FBO を読まない） |
| エンコードの変換の終わりを GPU で待てない | CPU で待ってから unmap する |
| 組のテクスチャの CUDA への登録（`SlotMaker`） | その組は CUDA を使う機能（エンコード・スポイト・画像保存）だけ使えない |
| 描画の canvas を D3D11 へ戻せない（`wglDXUnlockObjectsNV`） | その描画は Present しない |

## 8. 画面に出たコマの計測

### 8.1 流れ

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

### 8.2 取りこぼしの分類（classifyMiss）

- 3 = 処理: GPU の処理が予定の sync（`releaseGen`）に間に合わず、表に入るのが遅れた。sync の回数で分かる。表示の間隔を広げれば直る。
- 1 = 表示側: 表に入った後に vblank を取りこぼした。表示の実績（`PresentTimeline`。DXGI の表示の統計）で分かる（数えるのは 1 コマ遅れる）。
  統計が取れないときは前のコマから「予定の間隔 ＋ 0.5 周期」以上空いたこと。表示の間隔を広げても直らない。
- 2 = GUI: 表示側の遅れのうち、画面に入った知らせを GUI スレッドが受けるのが半周期以上遅れた（ウィンドウの移動・リサイズなど）。
- 以前は表示側の遅れも処理の遅れとして間隔を上げていて、240Hz で 2 → 3 → 4 → 5 と上げても遅れが止まらず fps が乱高下した。
- 予定の間隔に関係なく 1.5 周期で数えていた頃は、重い処理で 3 vblank ごとに出すと毎回「取りこぼし 100%」になり、デコードの上限が
  リフレッシュまで下がっていた。
- 処理に要る時間（`readySpanMs`）は表示のペースで出したコマ（`releaseGen` あり）だけで数える。ペースを使わずに出したコマ（再生の立ち上がり・
  シーク明け）はデータ待ちを含み（10bit で 22ms）、それが p99 に約 1 秒残って毎回 2 sync 先に出し、約 40 枚/秒になっていた（2026-12-03）。

## 9. 診断（RENDER_DEBUG）

環境変数 `RENDER_DEBUG=1` のときだけ、描画まわりのログと CSV を出す（`src/main/renderdebug.h`）。
エラー・警告（qWarning）は常に出す。

| 出力 | 中身 |
|---|---|
| ログ `[present]`（5 秒ごと） | Present の枚数・待ち行列・描画の時間・遅れたコマの分類、GUI スレッドの主な処理の回数と時間 |
| ログ `[pacing]`（10 秒ごと・変化のたび） | 表示のペースの方式・表示の間隔・1 コマに要る時間・デコードの上限 |
| ログ `[open]`・`[mem]` | ファイルの後始末と準備にかかった時間、GPU のメモリ |
| ログ `[mark]` | Ctrl+Shift+M を押した時刻（CSV と突き合わせる印） |
| ログ `[env]`・`[display]`・`[main]`・`[VideoEngine]`・`[present]`（起動時・変化したとき） | Qt の版・vsync の設定・電源管理モード・色深度、GL の文脈・描画の順番・vblank の時刻の出どころ・処理済みのコマの組の数など |
| `render_frames.csv` | 画面に出たコマごとの 1 行（受け渡しの時刻・vblank・処理の GPU の時間） |
| `render_present.csv` | Present ごとの 1 行（描き始め・GPU の描画・画面に出た時刻・遅れの分類・GUI スレッドを塞いでいた処理） |
| `render_gpu.csv` | 表示用 GPU の仕事（fetch / expand / decompress / convert / process）が走った時間 |

- CSV は `CUDA_VIEWER_LOG_FILE` と同じフォルダ（無ければカレント）に書く。時刻はどれも `mono_now_ns` の ms で、ログの行頭と同じ時計。
- 診断のための記録（GuiActivity の印）も RENDER_DEBUG=1 のときだけ取る。描画の GL タイムスタンプは表示の間隔に使う（`renderGpuMs`）ので常に取る。
- 動作を変える環境変数（診断用）: `CUDA_VIEWER_DRAW_ORDER=cpu`（描画の順番を CPU で待つ予備の経路）、`CUDA_VIEWER_PACING=0`（表示のペースを使わない）、
  `CUDA_VIEWER_DECODE_CAP=0`（デコードの上限を使わない）、`CUDA_VIEWER_DECODE_SKIP=0`（画面に出ないコマを捨てない）、`CUDA_VIEWER_DECODE_AHEAD=0`（デコードを先行させない）、
  `CUDA_VIEWER_DISPLAY_PRIO=0`（表示のストリームを既定の優先度に）、`CUDA_VIEWER_DISPLAY_BITS=8`（表示を 8bit に）。
- 削除した診断: `CUDA_VIEWER_PRESENT_LOG`・`CUDA_VIEWER_PRESENT_TRACE`（→ RENDER_DEBUG の CSV）、`QT_LOGGING_RULES=cuda.pacing=true`、`CUDA_VIEWER_PROC_BANDS`。

### 9.1 CSV の列

- Present ごとの CSV（`render_present.csv`。`PresentTrace`）。表示側の取りこぼしを、どの段で vblank を越えたかで分ける。
  `t_ms` は mono_now_ns の ms（ログの行頭・ほかの CSV と同じ値）。ほかの時刻の列は「その描画を起こした vblank」（拍の vblank。
  実際の時刻は DXGI の表示の統計の SyncQPCTime から取る）を 0 とした ms。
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
  2 = 動画情報 / 4 = 推移の記録の和。0 = なし）、`copy_gpu_ms`（canvas → バックバッファのコピーの GPU の時間。D3D11 の timestamp。
  読めなければ -1。5 秒ごとの `[present]` の行に平均・最大）。5 秒ごとの `[present] GUI スレッド:` の行に、印ごとの回数・平均・最大を出す
  （`emitPerf` / `emitInfo` / `emitSample` = その通知の QML の評価、`perfTake` = 性能 HUD の集計のうち PerfMeter::take）。
  5 秒ごとの `[present]` の行に映像のコマの内訳を出す。
- GUI スレッドの止まり（`render_stalls.txt`。`GuiStallWatch`）: GUI スレッドがイベントループに戻らないまま 20ms を越えたら、
  見張りのスレッドが GUI スレッドを一瞬止めて呼び出し履歴を取る（止まりの間 5ms ごと、最大 40 回）。止まりが終わったら同じ履歴を
  まとめ、多い順に関数名（PDB / エクスポート。リリースでも `force_debug_info` で PDB を出す）で書く。ログにも 1 行
  （`[stall] GUI スレッドが … ms 止まった（始まり t=…）`。t は CSV の t_ms と同じ時計）。
- GPU の仕事の CSV（`render_gpu.csv`。`GpuWorkLog`）: 表示用 GPU の重い仕事が走った時間を
  1 回 1 行。`kind`（`fetch` = デコーダが別 GPU のタイルを表示用 GPU へ取り込む（詰めたまま渡すとき）/ `expand` = デコーダが取り込みと解凍まで行う
  （それ以外）/ `decompress` = engine が upload で詰めたタイルを解凍（`DECODE_CORE.md` 8.5.3）/ `convert` = 変換 / `process` = GL の処理）、`id`、`start_ms` / `end_ms`
  （mono_now_ns の ms。ほかの CSV の `t_ms` と同じ値）、`dur_ms`。expand・convert は
  ストリームがその位置に来たときの CPU のコールバックの時刻、process は GL のタイムスタンプ。遅れたコマの描画と画面合成の時間帯に
  どの仕事が重なっていたかを見る。
  - 最初の計測（2026-11-29。240Hz・2 vblank ごと・16K 4 倍速、約 50 秒）: 映像のコマは画面合成の分で締め切りの 1 vblank 後に出るのが基準。
    基準より遅れが始まったコマ 282（約 5%）のうち、A 109（うち 79 が前の Present の空き待ち。その 72 は、前の vblank に出した表の変わらない
    Present = 保険のタイマーが出してよい sync の前に kickPresent したもの。→ `frameDue` で表に入るコマがあるときだけ描くよう直した）、
    B 114（描画が GPU で始まるまで約 2ms 待った。ほかの GPU の仕事の後ろに並んだ）、C 59（描画の終わりが締め切りの 0.6ms ほど前より後。
    基準どおりに出たコマの描画の終わりは最大 3.9ms・99% 3.5ms（周期 4.17ms）なので、画面合成が拾うのは締め切りより少し前まで）。
- コマごとの CSV（`render_frames.csv`）: 1 表示 1 行（HUD の ON/OFF と無関係。`steady` 列で再生中か分かる。`t_ms` は mono_now_ns の ms）。
  列は `t_ms, frame_no, step, present_interval_ms, upload_interval_ms, upload_to_present_ms, overwritten, steady,
  tick_interval_ms, tick_to_begin_ms, decode_ms, emit_to_recv_ms, recv_to_upload_ms, vblank_idx, vblank_step, swap_phase, refresh_ms, paced`。
  `paced` = 表示のペース（2 章）を通ったコマ。待ち行列で待った時間は `recv_to_upload_ms` に入る。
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

### 9.2 実測（表示を vblank に合わせる前）

- 実測（2026-11、4K 29.97fps・59.94Hz、HUD と動画情報を表示）: Canvas 版の推移グラフでは表示間隔が vblank 2 回以外になったのが 9.1%
  （σ 4.5ms）、乱れは性能 HUD の更新（250ms）の周期にそろっていた（upload→表示が 6ms → 15〜20ms に伸びて次の vblank へ押し出される）。
  推移グラフを C++ の `SparklineItem` に置き換えた。
- 実測（同じ素材、120Hz のモニター。上の 59.94Hz は誤りで、実際の vblank で数え直した）: 推移グラフを置き換えた後も、4 vblank 以外が約 10%。
  `swap_phase` が 0〜1 に一様（刻みと vblank がずれていく）で、境目を通る 1〜2 秒のあいだ 5・3 が交互に出ていた。
  さらに 29 コマごと（キーフレーム）に `decode_ms` が 3.4〜5.3ms。表示を vblank に合わせる（2 章）ようにした。
