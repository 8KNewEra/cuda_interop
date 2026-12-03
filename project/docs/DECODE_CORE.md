# デコード（再生）のコア

ファイルを開いてから、1 フレームが GL の入力テクスチャ（RGBA8 / RGBA16）に書かれるまで。
経路（AVI / CPU / NVDEC 1 タイル / NVDEC マルチタイル / マルチ GPU / 圧縮マルチ GPU）と 8bit / 10bit の組み合わせをすべて扱う。
1〜7 節が全経路の共通の仕組み、8 節がマルチ GPU デコード（割り振り・転送・圧縮・同期・性能 HUD・実測）の詳細。
テクスチャから先（画像処理・表示ツール・ヒストグラム）は `IMG_PROCESS_CORE.md`、画面は `QML_UI_CORE.md`、書き出しは `ENCODE_CORE.md`。

## 1. 全体像

```mermaid
classDiagram
    direction LR
    class PlayerController {
        start_decode_thread()
        decode_view(VideoFrame)
    }
    class decode_thread {
        <<abstract>>
        processFrame()
        get_decode_image()*
        high_res_seek_frame()*
        vd : VideoDecorder[タイル数]
        Frame : VideoFrame
    }
    class nvgpudecode {
        get_singledecode_image()
        get_multidecode_image()
        publish_decode_frame()
        transfer_remote()
        transfer_compressed()
    }
    class cpudecode {
        gpu_upload()
    }
    class avidecode {
        gpu_upload()
    }
    class YuvPlaneRing
    class XferCodec
    class audio_decode
    class VideoEngine {
        upload(VideoFrame)
        mergeToSurface()
        p010ToSurface()
        yuvToSurface()
    }
    class CUDA_ImageProcess

    decode_thread <|-- nvgpudecode
    decode_thread <|-- cpudecode
    decode_thread <|-- avidecode
    cpudecode *-- YuvPlaneRing
    avidecode *-- YuvPlaneRing
    nvgpudecode o-- XferCodec : 別GPUごと（圧縮時）
    decode_thread *-- audio_decode : 再生の音声
    PlayerController --> decode_thread : 生成（QThread へ移す）
    PlayerController --> VideoEngine : upload
    decode_thread ..> PlayerController : send_decode_image(VideoFrame)
    VideoEngine ..> CUDA_ImageProcess : 変換カーネル
```

- デコードは専用スレッド（`decode_thread` を `QThread` に移す）。画素の変換はしない。結果の GPU 上のポインタを `VideoFrame` に載せて送るだけ（ゼロコピー）。
- 変換（YUV → RGBA）は GUI 側（`VideoEngine::upload`、GUI スレッド）が CUDA で GL の入力テクスチャへ直接書く（surface）。
- 受け渡しは「GUI が 1 枚受け取ったらデコードが次へ進む」ハンドシェイク（3 節）。

## 2. ファイル

| ファイル | 役割 |
|---|---|
| `src/qmlui/playercontroller.cpp` | デコーダの選択（`start_decode_thread`）、`decode_view` で VideoEngine へ |
| `src/videoprocess/decode_thread.*` | 基底。ループ（`processFrame`）、ハンドシェイク、先行、シーク、フレーム番号と pts、エンコード用の音声 |
| `src/videoprocess/nvgpudecode.*` | NVDEC（`*_cuvid`）。1 タイル / マルチタイル、タイル間の pts 整列、マルチ GPU の転送 |
| `src/videoprocess/cpudecode.*` | CPU デコード（MP4 で NVDEC に入らないもの） |
| `src/videoprocess/avidecode.*` | AVI（CPU デコード） |
| `src/videoprocess/yuv_plane_ring.h` | CPU デコード系の GPU 上のプレーン（3 面のリング） |
| `src/videoprocess/audio_decode.*` | 再生の音声（別スレッド） |
| `src/videoprocess/decode_gpu_map.h` / `xfer_codec.*` | マルチ GPU のタイル割り振り / 圧縮転送（8 節） |
| `src/qmlui/videoengine.cpp` | `upload`（変換の選択）、`mergeToSurface` / `p010ToSurface` / `yuvToSurface` |
| `cuda_kernels/decode_8bit.cu` / `decode_10bit.cu` / `decode_rows.cuh` | 変換カーネル（5 節） |
| `src/main/__global__.h` | `VideoFrame`（受け渡し）、`DecodeInfo`（`VideoInfo`。大きさ・ビット深度・タイル構成） |

## 3. デコードスレッド（全経路共通。decode_thread）

### 3.1 デコーダの選択（`PlayerController::start_decode_thread`）

| 条件 | デコーダ |
|---|---|
| 映像が H.264（4096×4096 以下）/ HEVC・AV1（8192×8192 以下） | `nvgpudecode`（コンテナは問わない） |
| それ以外で拡張子 `.mp4` | `cpudecode` |
| それ以外で拡張子 `.avi` | `avidecode` |
| その他 | 「非対応の動画です」 |

- タイル分割の動画 = 1 ファイルに映像ストリームが 2 / 4 / 8 本（2×1 / 2×2 / 4×2。左上から行ごとの順）。NVDEC 経路だけが扱う。
  1 本の大きさが上の上限以下なら、全体は 16K（15360×8640 = 3840×4320 × 4×2）でもよい。

### 3.2 ループとハンドシェイク

```mermaid
sequenceDiagram
    participant T as 再生タイマー / エンコード
    participant D as decode_thread
    participant P as PlayerController（GUI）
    participant E as VideoEngine（GUI スレッド）
    T->>D: processFrame（再生の刻み）
    D->>D: get_decode_image（経路ごと）
    D->>P: send_decode_image(VideoFrame)
    P->>E: upload（変換 → 入力テクスチャ）
    P->>D: receve_decode_flag（1 枚受け取った）
    Note over D: 次の刻みで次のコマへ。<br/>受け取り前に刻みが来たら drop_flag で後から 1 回
```

- `processFrame` を呼んでよいのは刻み（再生タイマー、またはエンコード中の自己駆動）と `receve_decode_flag` の再投入だけ。
  1 表示フレームに 2 回デコードするとリングを追い越し、GUI が変換中の面を上書きする。
- **先行**: 順方向の通常再生だけ、GUI の未受け取り（`inflight_frames`）が上限未満なら受け取りを待たずに次の刻みでもデコードする
  （`can_decode_ahead`）。上限 = `decode_ahead_limit()` = min(`CUDA_VIEWER_DECODE_AHEAD`（既定 3、0〜3）, `max_decode_ahead()`)。
  `max_decode_ahead()` は既定 2、NVDEC はリフレッシュより速い再生の最中（`g_decode_skip_active`）だけ 3（3.6。リング 8 段）。
  `CUDA_VIEWER_DECODE_AHEAD=0`（または 1）で 1:1。
  返事（`receve_decode_flag`）で次のデコードへ進むのは、未受け取りが今の上限を下回ったときだけ（上限が 3 → 2 に下がったら、
  超えた分が表示されて返事が来るまで待つ）。以前は返事のたびに無条件で進めていて、4 倍速 → 1 倍速で 3 枚先行のまま定着し、
  GUI の待ち行列（2 枚）が届くたびにあふれて揃ったコマから捨てられ、表示が約 10fps に落ちた（数秒〜10 秒で偶然抜けていた）。
  返事はコマごとにちょうど 1 回（返事が欠けると、上限ぶん欠けた時点でデコードが止まる）。一時停止はボタンより 1 コマ後で止まる。
- **表示のペース（QML 版）**: 安定した順方向の通常再生は、GUI が受け取ったコマをすぐ出さず、vblank に合わせて出したときに返事をする（3.6）。
- **エンコード中**: タイマーを切り、「1 枚受け取ったら 1 枚デコード」で自己駆動（`receve_decode_flag` の `self_drive`）。先行しない。
- **シーク**: スライダー・1 コマ送り / 戻し・高精度シークは `high_res_seek_frame`（経路ごと）。重い間は `heavy_process_signal(false)` で操作を止める。
- フレーム番号 ↔ pts の変換は `frame_to_pts` / `pts_to_frame` だけを使う（丸めを 1 か所に）。fps の宣言が怪しいファイルは
  インデックスの最小間隔で補正（`fix_frame_grid`）。

### 3.3 受け渡し（`VideoFrame`。`__global__.h`）

| `src_mode` | 送り手 | 中身 |
|---|---|---|
| `SRC_NV12_TILE` | nvgpudecode | タイルごとの `d_y / d_uv / pitch`（NV12 か P010）、`tile_count`・`tile_w`・`tile_h`、`decode_ready`（GPU の完了イベント）、圧縮転送の `tile_packed[] / packed_delta`、表示に回らないとして送らなかった前のコマ数 `decode_skipped`（3.6） |
| `SRC_YUV_PLANE` | cpudecode / avidecode | `d_plane[3] / plane_pitch[3]`、`plane_format`（`YUVFMT_*`）、10bit BE の `plane_is_be` |

- ポインタの有効期間は、送り手のリングが一周するまで（NVDEC: `hw_frames` 8 段、CPU 系: `YuvPlaneRing` 3 面）。
- 同時に使うのは「GUI の未受け取り ≦ 先行の上限 ＋ GUI の GPU 処理中 2（`VideoEngine::kMaxFramesInFlight`）＋ デコード中 1」。
  NVDEC は 3 ＋ 2 ＋ 1 = 6 で 8 段に収まる（cuvid の `surfaces` = リング ＋ 20）。CPU 系は先行 2 のまま。
  リングや先行の上限を変えるときはこの式を守る（NVDEC のリングを増やすなら cuvid の `surfaces` も）。

### 3.4 音声

- 再生の音声は `audio_decode`（別スレッド。`audio_decode.h` の先頭に設計理由）。映像の位置（`play_pos_us_`、pts を秒にしたもの）に合わせる。
  音を出すのは順方向の通常再生中だけ。
- `decode_thread::get_decode_audio` はエンコードの入力（`Frame.audio_pcm`）を作るだけ（エンコード中だけ動く）。
- 音声のデコーダは `open_audio_decoder`（3 経路共通）。開けなければ音声なしで続ける（ファイルを開く失敗にはしない）。

### 3.5 失敗の扱い

| 失敗 | 扱い |
|---|---|
| 開く時（`initialized_ffmpeg` が false） | `decode_error` → GUI がダイアログ（従来どおり） |
| ファイルを読めない（`read_packet`。I/O の失敗が 50ms おき 3 回やり直しても続く） | `fail_decode` → `decode_error` → GUI がファイルを閉じてダイアログ |
| 末尾の壊れたデータ等（I/O 以外の読み込みの失敗） | EOF と同じ（終端の処理） |
| 壊れたパケット（`avcodec_send_packet`）・受け取りの失敗・シークの失敗・パケットの複製の失敗 | `warn_ffmpeg`（最初の 10 回と以降 100 回ごとにログ）で続ける |
| CPU / AVI の GPU への転送（同期 `cudaMemcpy2D`）の失敗 | `fail_decode` |
| 別 GPU のタイルの転送先を確保できない | `fail_decode` |
| 別 GPU のタイルの転送（CUDA API・nvCOMP の起動）の失敗 | そのコマは前のコマを再送（`publish_decode_frame` の先頭で取った `Frame` の写しへ戻す。番号は転送の後で進めるので進まない）。`kMaxXferFails`（30）回続いたら `fail_decode` |
| 圧縮転送の GPU 上の失敗（`XferCodec::deviceError`。8.12） | ログだけ |

- `fail_decode` は 1 回だけ `decode_error` を出し、以降の `processFrame` は何もしない。
- 再生のループ（1 タイル・CPU・AVI）は、終端 → 読み直し → 終端 を 2 回で打ち切り、範囲の終わりと同じ扱いにする
  （processFrame のミューテックスの中で回り続けると GUI まで固まるため。シークの側は従来から同じ打ち切り）。

### 3.6 表示のペース（vblank に合わせて出す。QML 版の PlayerController）

- 以前は届いたコマをすぐ `upload` していたので、画面に出る時刻 = 刻み（`fps_thread`。steady_clock）＋ デコード時間 ＋ GUI の待ち。
  刻みと画面の vblank は別の時計なのでゆっくりずれ、境目を通るあいだ swap の約 1ms の揺れで 5・3・5・3 vblank と行ったり来たりした
  （120Hz で 29.97fps の素材、10〜17 秒ごとに 1〜2 秒。キーフレームのデコード約 4ms も境目で効いた。実測は `IMG_PROCESS_CORE.md` 13.1）。
- **描画は PresentHost（GUI スレッド）**（`IMG_PROCESS_CORE.md` 3.1）。自前のフリップ型スワップチェーン（待ち行列 1 枚）の待機ハンドルを
  `QWinEventNotifier` で受けるので、GUI スレッド（コマの受け取り・upload・デコードへの返事・UI）は Present で止まらない。
  以前は Qt の窓で、GUI スレッドで描くと（basic）vsync オンの swap が前のコマが画面に出るまで止まり、リフレッシュ以上の再生が
  54〜56fps / 110〜116fps に張り付いた。描画スレッド（threaded）に分けても、swap の排他・拍の空回り止め・描画の開始の遅らせ等の
  対処が環境ごとに崩れたので、表示の経路ごと作り直し、Qt の窓の経路は削除した（2026-11-27）。
- engine は表示の組（fbo・tempfbo・ヒストグラムのプロット先・その CUDA の登録）を **2〜4 組の輪**で持つ（表示用 GPU の空きメモリで決める。
  `IMG_PROCESS_CORE.md` 3.3）。engine は「裏」にだけ書き、書き終えたコマは「処理済み」に並べ、描画は「表」だけを貼る。
  表へ入れるのは sync（`VideoItem::updatePaintNode` → `VideoEngine::syncFront`）。
- 安定した順方向の通常再生（`render_active_`・一時停止でない・逆再生でない・エンコードしていない・シークの保持中でない）だけ、
  `decode_view` は届いたコマを待ち行列 `presentQueue_` に置く。**書く組があり**（`VideoEngine::backFree`。無ければ `backFreed` = sync で表に入れた直後に再開）、
  **処理を始める時刻**（出す sync の、処理に要る時間 `readySpanMs` 前）になったら `tryPresent` が次に出すコマを選んで処理しておき（`showFrame` → `upload` → 返事）、そのコマを出す vblank V と
  **出してよい時刻**（V の 1 つ前の vblank − 0.5ms。`VideoEngine::setNextRelease`）を付ける。
  - `syncFront` は出してよい sync（`releaseGen`）より前の sync では入れ替えない。GPU の処理が終わっていないコマも入れない（IMG_PROCESS_CORE.md 3.3）。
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
- **vsync オン / オフ**は NVIDIA ドライバの「垂直同期」設定（DRS の `VSYNCMODE`）に合わせる（`DisplayProbe::vsyncPolicy`、起動時に 1 回。
  `g_vsync_swap_interval` / `g_vsync_paced`、`__global__.h`。動画情報の「Vsync」に出る。設定の変更は再起動で反映）。
  このアプリのプロファイル → 全体プロファイル → 既定 の順に読む。アプリに任せる（既定）/ 強制オン / フリップ間隔 → オン、
  強制オフ → オフ、高速（Fast Sync）→ すぐ描く、読めない（NVIDIA 以外）→ オン。G-SYNC の設定は表示だけ（動きは変えない）
  - オン（1 以上）: 表示のペースで vblank に合わせて出す。**リフレッシュより速い再生も同じ**で、vblank ごとに 1 コマを選び、
    同じ vblank に重なるコマ（次のコマの理想の時刻もその vblank に丸まる）は upload せずに捨てて返事だけする（`tryPresent`、CSV の `dropped`）。
    同じ vblank に 2 枚は出さない（`lastPresentedVNs_`）。
  - オフ（0）: 表示のペースを使わず、届いたらすぐ描く（ティアリングは覚悟。ベンチマーク向け。描画 fps = upload の数）。
    裏に描いたコマは次の sync ですぐ表に入る。入る前に次のコマが来たら上書きする（最新のコマが出る）。
  - 以前はリフレッシュより速い再生だけすぐ出していて、16K 2 倍速（119.88fps、120Hz）で swap が毎回約 10.7ms ブロック
    （vsync ではなく GPU 待ち。swap interval 0 でも同じ）し、その間に届いた 2 コマを続けて upload して 1 枚目が出ないまま上書きされ、
    無駄な変換で GPU がさらに重くなって画面に出るのは 60fps に張り付いていた（HUD の描画 fps 約 120 は upload の数）。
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
  - 以前は 1 vblank に進むコマ数を揃えていた（`stepK_`。デコードが追いつかなければ数を下げ、表示を一定にする）。8K の 2 倍速で
    デコーダの上限 150fps より遅い 120 コマ/秒に落ち、数を上げて試すたびに約 1 秒カクついたのでやめた。さらに前は待ち行列（2 コマ）から
    捨てるコマを選んでいて、1 vblank に 2 コマまで = 60Hz で 120 コマ/秒が上限だった。
- 使わない条件: 一時停止・シーク・コマ送り・逆再生・エンコード、vsync オフ、DWM の時刻が取れない、`CUDA_VIEWER_PACING=0`。
- **ログ**（qDebug。環境ごとの挙動の違いを追うため）:
  - `[env]` 起動時: Qt の版、表示の経路、垂直同期（ドライバの設定）、swap interval（Present の同期間隔）、表示のペースを使うか。
  - `[VideoEngine] vblank の時刻` 格子の出どころ（ウィンドウのモニター / DWM / 取れない）か周期が変わったとき。
  - `[pacing]` 表示のペースの使い方が変わったとき（通常のペース / 一番新しいコマ / 使わない理由）と、再生中 10 秒ごとのまとめ
    （表示 fps・進み・目標と上限・取りこぼしの原因別の数・Present の時間の中央値・GUI の遅れ・描画を頼んだ vblank の数）。
  - `[PlayerController] リフレッシュより速い再生: デコードの上限` 上限を変えたとき。
- 音声は従来どおりデコード側の映像位置（`play_pos_us_`）に合わせるので、待ち行列と裏のぶん（1〜2 コマ）音が先に出る。
- Widgets 版（MainWindow）は従来どおり（すぐ出す）。

### 3.7 ファイルの切り替え（前のデコーダの片付けを GUI スレッドで待たない）

- `stop_decode_thread` は拍（`fps_thread`）を止め、デコーダに `stopProcessing` と `QThread::quit` を出すだけで戻る。
  デコーダのデストラクタ（音声スレッドの停止、`cudaDeviceSynchronize`、NVDEC・FFmpeg・転送の解放）は
  デコードスレッドの上で `QThread::finished` → `deleteLater` のときに走る。
- 片付けの終わりは `QObject::destroyed`（派生のデストラクタが全部済んでから出る）を Queued で受け取る（`onDecoderRetired`）。
- 片付けの間に開いたファイルは `pendingOpenPath_` に置き、片付けが終わってから `start_decode_thread` で開く。
  デコーダは `VideoInfo` などの共有の状態を書く（デストラクタも `video_open_flag` を下ろす）ので、前の片付けと次の準備は重ねない。
  片付けの間に `closeFile` されたら開く予定は取りやめる。
- アプリの終了時だけは片付け中のスレッドを `wait` する（`waitRetiringDecoders`）。
- ファイルの切り替えは「前のファイルの後始末 → 新しいファイルの準備（3.8）→ 再生」を直列にする（2026-12-03）。
  後始末はデコーダの片付けと表示側の後始末（`VideoEngine::releaseFileResources`）の 2 つで、並んで進み、両方終わってから
  次のファイルを開く（`tryStartPending`）。
  - 表示側の後始末: 処理済みのコマを捨て、組（表・処理済み・裏・空き）と入力テクスチャ・画像保存用を全部消す。表の組は次の描画の sync で外してから消す
    （`syncFront` → `continueRelease`）。頼んでいた組は届きしだい捨てる。消した GL の資源は描画が 2 回過ぎてから消し
    （`retireGl`。大きいテクスチャを消すのは SlotMaker のスレッド: GUI スレッドで消すと 1 つ 40〜70 ms 止まった）、
    全部消えて GPU が手放したら `fileResourcesReleased`。次のファイルの最初のコマでは
    入力テクスチャなども作り直す（どのファイルも同じ手順で始める）。
  - 以前は前のファイルの組を次のファイルで使い回し、大きさの違う組は再生を始めた後に消していた。その最初のコマで GL の処理が
    16〜26 ms 待たされ、表示のペースが約 1 秒 2 sync 先に出していた（約 40 枚/秒）。
  - ウィンドウが隠れていて描かない間は表示側の後始末が進まない（見えて描いたときに進む）。
  - ログ: `[VideoEngine] 前のファイルの組を片付けた: … ms（描画 … 回を待った・GPU の終わりを待つ … ms）`・
    `[open] 前のファイルの後始末が終わった: 開く指示から … ms（デコーダ 止めてから … ms・表示側 … ms）→ 新しいファイルの準備へ`
- `QThread` 自体は `finished` で `deleteLater` しない。`finished` はデコーダのデストラクタ（`deleteLater`）より前に出るので、
  GUI スレッドで消すと `~QThread` がスレッドの終わりを待ち、片付けの間（約 0.33 秒）GUI スレッドが止まっていた
  （2026-12-03。`GuiStallSampler` で取った GUI スレッドのスタック: DeferredDelete → `~QThread` → `QThread::wait`）。
  止めたスレッドは `retiringThreads_` に置き、OS のスレッドまで抜けたもの（`wait(0)` が true）から消す（`deleteFinishedThreads`。
  次に止めるとき・片付けの終わりの知らせのとき）。
- 以前は GUI スレッドで `QThread::wait` していた。16K で約 0.26 秒、その間は拍・描画・入力が止まり、
  待機ハンドルの見張り（250 ms）も出ていた（2026-11-30）。
- ログ: `[open] デコーダに止める合図を出した`・`[open] 前のデコーダの片付けが終わった: 止めてから … ms`・`[open] 開く前の確認（canUseGpuDecode、GUI スレッド）: … ms`

### 3.8 開いた直後の準備（準備がそろってから再生を始める）

- デコーダの準備ができた（`send_slider_info` → `init_decodethread_complete`）ときは、まだ拍（`fps_thread`）も再生も始めない。
  `go1frame`（デコード設定の反映で開き直したときは `pause` ＋ 高精度シーク）を送り、`processFrame` を 1 回だけ呼んで
  最初のコマを 1 枚デコードし、止めたまま出す。
  - NVDEC のマルチ GPU では、最初のコマのデコードの中で別 GPU の圧縮転送の準備（GPU 1 台約 0.09 秒）が済む。
  - 表示側はそのコマの upload で組の数を決め、組を別スレッドで作る（SlotMaker）。全部そろうと `VideoEngine::ringCompleted`。
- 最初のコマが届き（`decode_view`）、組がそろった（`onRingCompleted`）ら `tryFinishPreparing` が再生を始める:
  1 コマの仕事の計測を測り直し（`restartWorkMeasure`。準備中の upload は数えない）、操作を戻し、`resumePlayback` と拍を始める。
- 準備中は操作させない（`setControlsEnabled(false)`。高精度シークの終わりの合図でも戻さない）。
- 以前は準備ができた時点で拍と再生を始めていた。最初のコマが届くまでの約 0.9 秒・組がそろうまでの約 0.2 秒の遅いコマで、
  表示の間隔を 1 → 2 vblank ごとに上げ（戻すまで 0.6 秒）、音声も 0.25 倍の速さから鳴らし始めていた（2026-12-03）。
- ログ: `[open] 準備がそろったので再生を始める: 開く指示から … ms（デコーダの準備まで … → 最初のコマまで … → 組がそろうまで …）`

## 4. 経路ごとのデコード

```mermaid
flowchart TD
    F[ファイル] --> Q{NVDEC で扱える?}
    Q -- いいえ --> X{拡張子}
    X -- mp4 --> C[cpudecode<br/>CPU でデコード → cudaMemcpy2D]
    X -- avi --> A[avidecode<br/>CPU でデコード → cudaMemcpy2D]
    C --> YP[SRC_YUV_PLANE<br/>YuvPlaneRing 3 面]
    A --> YP
    Q -- はい --> N{映像ストリーム数}
    N -- 1 --> S[get_singledecode_image]
    N -- 2/4/8 --> M[get_multidecode_image<br/>タイル間の pts 整列]
    S --> PUB[publish_decode_frame]
    M --> PUB
    PUB --> G{タイルの GPU}
    G -- 表示用 GPU --> L[hw_frames の面をそのまま]
    G -- 別 GPU・圧縮なし --> R[2 段コピー → r_y / r_uv]
    G -- 別 GPU・圧縮あり --> Z[XferCodec → 詰めたまま or r_y / r_uv]
    L --> NT[SRC_NV12_TILE + decode_ready]
    R --> NT
    Z --> NT
```

### 4.1 AVI（avidecode）

- FFmpeg の CPU デコーダ（`avcodec_find_decoder`、スレッド自動）。結果を `cudaMemcpy2D`（同期）で `YuvPlaneRing` の面へ。
- 対応する画素形式と `plane_format`:

  | FFmpeg | `YUVFMT_*` | 経路 |
  |---|---|---|
  | `uyvy422` | `UYVY422_8`（packed、plane[0] だけ） | 8bit |
  | `yuv420p` / `yuv422p` | `YUV420P_8` / `YUV422P_8` | 8bit |
  | `yuv420p10` / `yuv422p10`（LE / BE） | `YUV420P_10` / `YUV422P_10` | 10bit |
  | `gbrp10`（FFV1 など） | `GBRP_10`（plane = G, B, R） | 10bit |

- `gbrp10` は RGB の値がそのまま入る（リミテッドレンジの変換なし）。10bit 表示の検証用テスト素材はこれで作る（`QML_UI_CORE.md` 5.2）。

### 4.2 CPU（cpudecode。MP4 で NVDEC に入らないもの）

- H.264 / HEVC / AV1 のソフトウェアデコーダ（`selectDecoder`。H.264 だけフレーム並列）。
- 出力は `yuv420p`（8bit）か `yuv420p10`（10bit。BE も）。`gpu_upload` で 3 面を `cudaMemcpy2D`。
- 1 タイルのみ（`width_scale = height_scale = 1`）。

### 4.3 NVDEC 1 タイル（nvgpudecode::get_singledecode_image）

- `*_cuvid`（`h264_cuvid` / `hevc_cuvid` / `av1_cuvid`）を FFmpeg 経由で使う。表示用 GPU のコンテキストに置く（`primary_ctx`）。
- 出力は NV12（8bit）/ P010（10bit。値は 16bit の上位 10bit）。`hw_frames[ringNo]` の面を `Frame.d_y / d_uv` にそのまま載せる。
- cuvid は出力コピーを積むだけで戻るので、完了は `decode_ready` イベントで GUI に待たせる（`VideoEngine::upload` が `cudaStreamWaitEvent`）。
- 受信は `receive_into_slot`（`tmp_frame` へ受けて成功時だけリングへ移す。失敗でリングのコマを壊さない）。
- 1 タイルの動画は常に表示用 GPU でデコードする（マルチ GPU の重みは効かない）。

### 4.4 NVDEC マルチタイル・1 GPU（get_multidecode_image）

- タイルごとにデコーダ（`vd[i]`）。パケットはデコーダではなく `pending_[i]` に積み、`pump_stream` で 1 本入れたら必ず受け取る
  （cuvid の出力サーフェス 25 枚を食い潰さないため）。
- cuvid は出力の遅れがストリームごとに違うので、`align_tiles_pts` で一番進んだタイルに揃える。揃わないコマは出さず前のコマを再送
  （`check_tile_pts_mismatch`、連続 8 回で諦めて通す）。
- `publish_decode_frame` で全タイルのポインタを `Frame` に載せる（`tile_count`、`tile_w / tile_h` = 1 本の大きさ）。
  画面の大きさは `VideoInfo.width × width_scale` × `height × height_scale`。

### 4.5 NVDEC マルチ GPU（圧縮なし / 圧縮あり）

- タイルを GPU ごとの重みで割り振り（`decode_gpu_map.h`）、別 GPU のタイルはその GPU の cuvid でデコードしてから表示用 GPU へ送る。
  - 圧縮なし: 別 GPU → メインメモリ（ページ固定 3 枠）→ 表示用 GPU のリング `r_y / r_uv`（2 段コピー）。
  - 圧縮あり: `XferCodec`（nvCOMP。ANS / Bitcomp / Cascaded、差分あり / なし）。QML 版で条件を満たせば展開しただけの
    「詰めたまま」のタイルを渡し（`tile_packed`）、差分は GUI の変換カーネルが戻す。
- `decode_ready` は表示用 GPU の転送ストリームの最後で記録する（全タイルの完成）。GUI は従来どおりこれだけ待つ。
- 詳細（割り振り・同期・HUD・実測）は 8 節。

## 5. GUI 側の変換（VideoEngine::upload）

### 5.1 8bit / 10bit の経路の選択

- **10bit 経路（入力テクスチャ RGBA16）**: `wantsRgba16` が真のとき。NVDEC は `VideoInfo.bitdepth > 8`、CPU 系は 10bit のプレーン
  （`YUV420P_10` / `YUV422P_10` / `GBRP_10`）。QML 版だけ。
- **8bit 経路（RGBA8）**: それ以外。Widgets 版は常にこちら（10bit 素材も 8bit に落とす）。
- 切り替えは素材ごとに自動（テクスチャを作り直す）。以降の画像処理・ヒストグラム・書き出しもこの深さで動く
  （`IMG_PROCESS_CORE.md` 4.1）。

### 5.2 変換カーネルの一覧

| 入力 | 8bit 経路（RGBA8） | 10bit 経路（RGBA16） |
|---|---|---|
| NVDEC NV12 / P010（1・2・4・8 タイル、マルチ GPU・圧縮も） | `decode_rows_nv12_to_rgba8`（`decode_8bit.cu`） | `decode_rows_p010_to_rgba16`（`decode_10bit.cu`） |
| 　同、先頭・pitch が 16 の倍数でないとき（予備） | `nv12x*_to_rgba_merge_surf` / `NV12_to_RGBA_8bit_surf` | `p010_tiles_to_rgba16_surf` |
| `YUV420P_8` | `yuv420p_to_RGBA_8bit_surf` | — |
| `YUV420P_10` | `yuv420p_to_RGBA_10bit_surf`（8bit に落とす。Widgets 版） | `yuv420p10_to_rgba16_surf` |
| `YUV422P_8` | `yuv422p_to_RGBA_8bit_surf`（full range として読む旧仕様） | — |
| `YUV422P_10` | `yuv422p_to_RGBA_10bit_surf`（Widgets 版） | `yuv422p10_to_rgba16_surf` |
| `UYVY422_8` | `uyvy422_to_RGBA_8bit_surf` | — |
| `GBRP_10` | `rgb_to_RGBA_10bit_surf`（Widgets 版） | `gbrp10_to_rgba16_surf` |

- 色の行列は全経路 BT.709、レンジは limited（`YUV422P_8` だけ full）。HDR（PQ / HLG）は非対応（SDR として扱う）。
- NVDEC の本線は行ごとのカーネル（`decode_rows.cuh`）。1 ブロック = 1 タイルの Y 2 行 ＋ UV 1 行、1 スレッド 16 バイトずつ読み、
  タイルごとに読み方を切り替える（普段の NVDEC の並び / 圧縮転送の詰めた並び ＋ 差分戻し）。書き込みは共有メモリ経由でまとめる。
  タイル数によらず 1 回の起動（grid = (タイルの高さ / 2, タイル数)）。エンコード側の `encode_rows.cuh` と対。
- 入力テクスチャは GL の向き（上下逆）に書く。上下反転はシェーダの 1 パス目だけ（`IMG_PROCESS_CORE.md` 5 節）。

### 5.3 同期

- `Frame.decode_ready`（NVDEC 経路のみ）を `interop_stream` に待たせてから変換する。CPU 系は `cudaMemcpy2D` が同期なので待たない。
- **変換のストリームとリングの枠の使い回し**:
  - 表示用 GPU のタイル（ffmpeg / cuvid の出力）は CUDA の既定ストリーム（レガシー）に積まれる。`interop_stream` が blocking
    （`cudaStreamCreate`）だと既定ストリームと暗黙に同期し、変換が「先に積まれた先のコマのデコード」の完了まで始まれない。
    デコーダを上限で回すと表示の処理が GPU の待ち行列に 3〜7 vblank 並び、vsync オンで表示が 34fps（16K 8bit）・16fps（16K 10bit）に
    落ちていた（CSV の `proc_q_ms` 48 / 123ms。GPU での実行は 0.7 / 2.9ms。vsync オフは締め切りが無いので落ちない）。
  - NVDEC 経路でデコード完了をイベントで待てるとき（`dec_sync_by_event`）、デコーダは枠ごとの「読み終えた」印（`consumed_ev`、
    `VideoFrame::consumed`）を付けて送る。engine はこれが付いたコマでは `interop_stream` を non-blocking にし
    （`VideoEngine::setInteropNonBlocking`。変換は自分のコマの `decode_ready` だけを待つ）、変換の後に `consumed` を記録する。
  - デコーダは枠を使い回す前にその印を GPU 側で待つ（`nvgpudecode::wait_slot_consumed`。CPU は待たない）:
    表示用 GPU のタイルは `receive_into_slot` で面を ffmpeg へ返す前（既定ストリーム）、別 GPU のタイルは表示用 GPU のリングへ書く前
    （`transfer_remote` の 2 段目・`transfer_compressed` の展開。`xfer_stream_`）。blocking の暗黙の同期が守っていた分をこれで守る
    （別 GPU のタイルは以前から non-blocking の `xfer_stream_` で、リングの段数の余裕だけに頼っていた）。
  - 印が付かないコマ（CPU デコード・イベントが確立できない環境）は blocking のまま（既定ストリームとの暗黙の同期が保険）。
  - ヒストグラムは CUDA を使わない（GL のコンピュートシェーダ。IMG_PROCESS_CORE.md 9 章）。
  - ↑ を入れても 16K・4 GPU・圧縮なしの 4 倍速は vsync オンで 34fps / 17fps のままだった。測ると（CSV の `data_ready_ms`）、送ったコマの
    データが表示用 GPU に揃うのは送ってから約 60ms（8bit）・約 150ms（10bit）後で、変換・処理はその後なら数 ms で終わっていた。
    cuvid の出力・別 GPU からの転送は積むだけで戻るので、目標（240 コマ/秒）が運べる量（約 135 コマ/秒）を超えると NVDEC・コピーの
    待ち行列が満杯のまま回る（vsync オフは遅れて出るだけで速さは変わらない）。
- **送り出しの深さ**: `publish_decode_frame` の最後で、2 つ前に送ったコマの `decode_ready` を CPU で待ってから送る
  （`kReadyDepth` = 2、`readyFifo_`。待つのはデコードのスレッドだけ）。データがまだ揃っていない送り済みのコマは最大 2 つになり、
  転送は 2 本ずつ重なって流れるので運べる量は変わらず、遅れは約 2 コマ分になる。印（`decode_ready_ev` の枠）は 4 コマ先まで
  記録し直されないので、待つのはそのコマのもの。シーク・flush で取り直す（`clear_pending`）。
  16K・4 GPU・圧縮なしの 4 倍速で、データが揃うまで 61 → 14ms（8bit）・147 → 28ms（10bit）、vsync オンの表示 60fps・進み 140 / 72 コマ/秒
  （vsync オフの最大速度と同じかそれ以上）。vsync オフ・高速（`g_vsync_paced` = false）は待たない（届いたコマを全部描くので
  表示の GPU の仕事が多く、待つとデコード側の転送と重なりにくくなって 137 → 122fps に落ちた。締め切りが無いので遅れても速さは落ちない）。
- GUI の GPU 処理中は 2 フレームまで（`kMaxFramesInFlight`、`frameDone` イベント）。

## 6. パターン早見表

| パターン | デコーダ | 受け渡し | GPU 間転送 | 変換（8bit / 10bit） |
|---|---|---|---|---|
| AVI | avidecode（CPU） | `SRC_YUV_PLANE` | — | プレーン形式ごと（5.2） |
| MP4（NVDEC 不可） | cpudecode（CPU） | `SRC_YUV_PLANE`（yuv420p / p10） | — | `yuv420p_to_RGBA_8bit` / `yuv420p10_to_rgba16` |
| 1 GPU・1 タイル | nvgpudecode single | `SRC_NV12_TILE`（1） | — | `decode_rows_*` |
| 1 GPU・マルチタイル | nvgpudecode multi | `SRC_NV12_TILE`（2/4/8） | — | `decode_rows_*` |
| マルチ GPU・圧縮なし | nvgpudecode multi | `SRC_NV12_TILE`（別 GPU 分は `r_y / r_uv`） | 2 段コピー | `decode_rows_*` |
| マルチ GPU・圧縮あり | nvgpudecode multi | `SRC_NV12_TILE`（詰めたまま or `r_y / r_uv`） | XferCodec | `decode_rows_*`（差分戻しを兼ねる） |

## 7. Widgets 版（GLWidget）との違い

- 常に 8bit 経路（RGBA8）。詰めたままのタイルは読めないので、圧縮転送は表示用 GPU で差分を戻してから渡す
  （`g_AppSettings.gui_reads_packed_tiles = false`）。
- デコード側（decode_thread 以下）は共通。

## 8. マルチ GPU デコードの詳細

タイルを複数の GPU の NVDEC でデコードし、表示用 GPU に集めて表示する（4.5 節の詳細）。

### 8.1 使い方

- ファイル → デコード設定…（`qml/DecodePanel.qml`）で GPU ごとの重み（0..10）を決める。重み 0 の GPU は使わない。
  タイルの動画を開いているときは「このファイル」に割り振りの見込みが出る。反映は次に開いたとき（「OK して開き直す」で今の位置から開き直す）。
- 「転送の圧縮」は別 GPU から表示用 GPU へ送るタイルを nvCOMP で圧縮する（可逆）。既定は ANS・差分あり（圧縮率重視）。
  PCIe が太い構成（Gen4 x16 など）では Bitcomp・差分あり（速さ重視）の方が少し速い。
  使う GPU が 1 枚のときは転送が無いので「なし」表示で触れない（保存値はそのまま）。
- **タイル数の目安 = GPU の数 × NVDEC の基数**。1 タイル（= 1 デコードセッション）は NVDEC を 1 基しか使わない。
  例: RTX 5000 Ada（NVDEC 2 基）×4 なら 8 タイル。4 タイルだと各 GPU の NVDEC が半分遊ぶ（性能 HUD に「NVDEC 1/2 基のみ使用」）。

### 8.2 ファイル

| ファイル | 役割 |
|---|---|
| `src/videoprocess/decode_gpu_map.h` | タイルの割り振り（`assignDecodeTiles`）、重み、コーデック対応 |
| `src/videoprocess/nvgpudecode.*` | デコーダ作成（別 GPU のコンテキスト）、転送（`transfer_remote` / `transfer_compressed`）、NVDEC の基数、デコード待ちの内訳 |
| `src/videoprocess/xfer_codec.*` | 圧縮転送（`XferCodec`。`compress` / `decompress`。デコードは 1 つ = 1 枚の別 GPU、エンコードは 1 つ = 1 タイル） |
| `cuda_kernels/xfer_compress.cu` | 圧縮転送のカーネル（前処理・詰め・取り込み・差分戻し） |
| `src/videoprocess/decode_thread.*` | `VideoDecorder` の転送用フィールド、HUD 用シグナル、デコードの先行 |
| `src/qmlui/decodesettings.*` / `qml/DecodePanel.qml` | 設定画面 |
| `src/qmlui/perfmeter.*` / `qml/PerfHud.qml` | 性能 HUD |
| `cuda_kernels/decode_rows.cuh` | 行ごとの変換の共通部（タイル → RGBA。8.6） |
| `3rdparty/nvcomp/` | NVIDIA nvCOMP 6.0（ヘッダ・lib・DLL。DLL はビルド後に exe の横へコピー） |

### 8.3 タイルの割り振り（decode_gpu_map.h）

- 重み `GPUInfo::decode_weight`（ini の GPU グループ `decode_weight`）。未設定（-1）は表示用 GPU だけ 10、ほか 0 = 従来どおり 1 枚。
- そのコーデックを NVDEC で扱えない GPU は外す（AV1 は sm_86 以降）。使える GPU が無ければ全部を表示用 GPU。
- タイル分割していない動画（1 本）は表示用 GPU に固定（別 GPU に回しても分担にならず転送が増えるだけ）。
  設定画面も、GPU が 1 基か今のファイルが 1 タイルなら重みを変えられない（`DecodeSettings::weightsNote`。エンコード設定と同じ考え）。
- 最大剰余法。端数は 余りの大きい順 → 重みの大きい順 → 表示用 GPU → 番号の小さい順。
- 戻り値はタイルごとのデバイス番号で、表示用 GPU のタイルが先頭。結果は `VideoInfo.tile_gpu`。
  動画情報の「Decode GPU」に `3×2 + 0×2 + …`（GPU 番号×タイル数）。

### 8.4 1 コマの流れ

```
decode_thread::processFrame
  └ nvgpudecode::get_multidecode_image
      ├ read_into_pending / pump_stream（タイルごと。cuvid は avcodec_send_packet の中で
      │   パース → NVDEC 投入 → 完了待ち → 出力コピー発行 まで進む）
      └ publish_decode_frame
          ├ 表示用 GPU のタイル: hw_frames の面をそのまま Frame.d_y / d_uv に
          ├ 別 GPU のタイル   : r_y / r_uv（表示用 GPU 上のリング）を Frame に載せ、transfer_remote で送る
          └ decode_ready（全タイルの完成）を記録 → GUI は upload でこれだけ待つ
```

- 別 GPU の cuvid は、その GPU の FFmpeg デバイスコンテキスト（`primary_ctx=1`、`remote_hw_ctx`）で開く。
  Runtime API と同じ primary context なので、Runtime のイベントで順序を取れる。
- 転送の準備（`alloc_remote_tile`）はそのタイルの最初のコマで行う。転送先リングは `hw_frames` と同じ段数（`ringSize` = 8）。
  書く前に engine がその枠を読み終えたのを待つ（5.3 の `wait_slot_consumed`）。

### 8.5 転送

#### 8.5.1 圧縮しない（2 段コピー）

```
別 GPU  既定ストリーム: [cuvid 出力コピー] → (h2d_ev_[s] 待ち) → D2H → h_y/h_uv[s]（ページ固定）
表示用 GPU xfer_stream_: (local_ev_[s] と D2H 完了を待つ) → H2D → r_y/r_uv[ringNo] → h2d_ev_[s] → decode_ready
```

- 中継はメインメモリの `kStage` = 3 枠を順に使う。同じ枠の再利用は前回の H2D 完了（`h2d_ev_`）を待つ。
- `cudaMemcpy3DPeerAsync`（P2P 無しの環境ではドライバがメインメモリ経由）は約 2.4GB/s で頭打ちだったので 2 段にした。
- 帯域は PCIe で決まる（RTX 2070 on Gen3 x4 で約 3GB/s、Gen4 x16 で約 26GB/s）。

#### 8.5.2 圧縮する（XferCodec）

```
別 GPU（組 k のストリーム。2 組を交互）
  (既定ストリームの後) → xfer_fwd → nvCOMP 圧縮 → [cmpEnd] → (stageFree 待ち) → [sendBeg]
  → xfer_pack（メインメモリ hData_[s] へカーネルが直接書く）＋ ヘッダを DMA → [encEnd]
表示用 GPU xfer_stream_
  (local_ev_ と encEnd と consumed[ringNo] を待つ) → xfer_fetch（ヘッダと見込み分は DMA、超過分はカーネル）
  ─┬ 詰めたまま GUI へ（QML 版の通常）: 取り込み先[ringNo] まで。→ h2d_ev_[s] → decode_ready
   │   解凍は engine の変換ストリームで upload のとき（8.5.3）: decode_ready 待ち → nvCOMP 解凍（展開先[ringNo]）→ 変換
   └ それ以外: nvCOMP 解凍 → xfer_inv（差分を戻して r_y/r_uv[ringNo]）→ h2d_ev_[s] → decode_ready
```

- **詰めた並び**: タイルごとに Y（w×h）、UV（w×h/2）を 16 バイト境界で並べ、64KB のチャンクに切って一括圧縮。
- **前処理（差分あり）**: 行の中で Y は 1 つ左、UV は 2 つ左（U/V 交互）との差を bits ビットで巡回させ、ジグザグで正の数に。
  滑らかな絵ほど 0 付近に集まって縮む。可逆。P010 は >>6 して 10bit で扱う（12bit 素材は下位 2bit が落ちるが、表示も 10bit なので実害なし）。
- **xfer_pack**: チャンクの位置を 1 スレッドで決め（`hdr[0]` = 数、`[1]` = 合計、`[2..2+n)` = 大きさ、`[2+n..)` = 位置）、
  ページ固定・マップ済みのメインメモリへカーネルが直接書く。CPU は圧縮後の大きさを知らずに済み、実際のバイト数だけ PCIe を流れる。
  ブロック数は 32 に絞り、次のフレームの圧縮と並べる。
- **xfer_fetch**: 見込み（直近の実績 × 1.25 + 1MB、最初は全体の 1/4）までは `cudaMemcpyAsync`（コピーエンジン。SM を使わない）、
  超えた分だけカーネルがメインメモリから読む。見込みが外れても速さだけの問題。
- **2 組（kSets）**: 別 GPU の作業領域とストリームを 2 組持ち、前のフレームの送出と次の圧縮を重ねる。
  既定ストリームに積まないので cuvid の出力コピーも待たせない。
- 初期化に失敗したらそのファイルの間は圧縮なし（5.1）に戻る。
- **詰めたまま GUI に渡す**（QML 版、1 行が 16 バイトの倍数・高さ偶数）: 表示用 GPU では展開だけして差分は戻さず、
  `VideoFrame::tile_packed` を立てて展開先（`XferCodec` がリングの段数ぶん持つ）を `d_y / d_uv` に載せる。
  GUI の変換カーネルが差分を戻しながら RGBA にする（8.6 の「変換」）。差分戻しの書き出しと読み直し（16K 10bit で 1 フレーム約 0.6GB）が無くなる。
  10bit が表示用 GPU のメモリ帯域で頭打ちだったため入れた（8bit も同じ経路に揃えている）。
  Widgets 版（GLWidget）は読めないので `g_AppSettings.gui_reads_packed_tiles`（QML 版のときだけ true）で切り替える。
  詰めたまま渡すタイルは転送先リング `r_y / r_uv` を確保しない。条件を満たさないときは `xfer_inv` で戻して `r_y / r_uv` へ。
- Bitcomp だけはネイティブ API で全体を 1 本で圧縮する。圧縮後の大きさを `bitcompGetCompressedSizeAsync` で GPU 上に受け、
  `xfer_split` で 64KB の仮想チャンクに切り分けてから同じ `xfer_pack` / `xfer_fetch` を使う（仮想チャンクは隙間なく並ぶので、
  表示用 GPU では取り込んだ先頭からそのまま展開できる）。

#### 8.5.3 解凍は使う側で（詰めたまま渡すとき）

- デコーダは取り込み（`XferCodec::fetch`。メインメモリの枠 s → 表示用 GPU の取り込み先[ringNo]）までを行い、コマに
  `VideoFrame::pending_expand`（`RingExpand`。`XferCodec` を共有で持つ）を付けて送る。`decode_ready` は取り込みの完了。
- engine は upload で、変換ストリームが `decode_ready` を待った後、変換の直前に `pending_expand->run`（`XferCodec::expand`。
  取り込み先[ringNo] → 展開先[ringNo]）。解凍するのは表示に出すコマだけ、時刻は Present の直後（`vblankDrawIssued` の後の upload）だけ。
  解凍の時間は 1 コマの GPU の仕事（`gpuWorkMs`）に入り、表示の間隔の決め方にも入る。
- 取り込み先・チャンク表・ヘッダはリングの段数ぶん持つ（解凍が upload まで遅れるため。16K・別 GPU 3 枚で約 1.2GB）。
  デコーダが次にその段へ取り込む前に `consumed`（engine が変換の後に記録 = 解凍の後）を GPU 側で待つ（`wait_slot_consumed`）。
  出さずに捨てたコマは解凍しないので待つものも無い。メインメモリの枠は取り込みで空くので 3 段のまま。
- 経緯（2026-11-29）: 以前はデコーダが送ったコマを全部 xfer_stream_ で解凍していた。240Hz・16K の 4 倍速（2 vblank ごと）で、
  出すのは 120 コマ/秒なのに解凍は 170〜220 回/秒。時刻も vblank と無関係で、解凍と次のコマの変換が描画・画面合成の時間帯に
  重なると、描画が GPU で約 2ms 待たされて vblank に遅れた（Present ごとの記録 `CUDA_VIEWER_PRESENT_TRACE`。IMG_PROCESS_CORE.md 13.1）。
- 性能表示の「展開」は取り込みだけになる（解凍・差分戻しの内訳は -1）。解凍は engine の「変換」に入る。
  エンコード（save_encode）と、詰めたまま渡さないときは今までどおりデコーダが解凍まで行う（`XferCodec::decompress`）。

#### 8.5.4 方式

| 方式 | 結果（RTX 5000 Ada ×4、16K 8bit） |
|---|---|
| ANS ＋ 差分 | 圧縮率重視（既定）。圧縮率 約 9、展開 約 2.6ms。PCIe が細い構成（Gen3 x4 など）向け |
| ANS・差分なし | 圧縮率が落ちて取り込みが重い（展開 約 6.4ms） |
| Bitcomp ＋ 差分 | 速さ重視。ネイティブ API（`nvcomp/native/bitcomp.h`）で「転送の発行」約 0.4ms、RTX 5000 Ada ×4（Gen4 x16）では ANS より fps が少し高い。圧縮率は ANS より低いので PCIe が細い構成では不利。バッチ API では呼び出しが CPU を約 4ms 止めていた |
| Cascaded | 平坦な絵では縮むが、一般には ANS より低い |

LZ4 / Snappy は画像の差分と相性が悪く、GDeflate / Zstd は GPU での圧縮が遅いので入れていない。
圧縮率を上げるなら方式より前処理（左・上・左上からの予測）が効く見込み。

### 8.6 変換（GUI 側。VideoEngine::upload）

NVDEC のタイル（GPU 1 枚・マルチ GPU・圧縮あり / なし共通）は、行ごとの変換カーネル 1 本に揃えている。

| 経路 | カーネル（共通部 `cuda_kernels/decode_rows.cuh`） |
|---|---|
| 8bit → RGBA8 | `decode_rows_nv12_to_rgba8_kernel`（`decode_8bit.cu`） |
| 10bit → RGBA16 | `decode_rows_p010_to_rgba16_kernel`（`decode_10bit.cu`） |

- 1 ブロック = 1 タイルの Y 2 行と UV 1 行。1 スレッド 16 バイトずつ読み、詰めたタイルは差分を戻し、
  共有メモリを介して隣り合うスレッドが隣り合う画素を書く（8 画素おきに書く最初の版は書き込みがばらけて遅かった）。
- 条件は y / uv の先頭と pitch が 16 の倍数（NVDEC の出力・cudaMallocPitch は常に満たす）。満たさないときだけ
  画素ごとの旧版（8bit はタイル数ごとの `nv12x*_to_rgba_merge_surf_kernel` / `nv12_to_rgba_8bit_surf_kernel`、
  10bit は `p010_tiles_to_rgba16_surf_kernel`）。旧版は詰めたタイルを読めない。
- CPU デコード（`yuvToSurface`）・AVI と Widgets 版は別の経路のまま（形式が違い、GPU 律速でもないため）。
- 幅・高さが 16 の倍数でない素材（1366×768 など）も、行末は pitch の中まで読んで画面外を書かないので扱える（右端・下端を実機で確認済み）。

### 8.7 同期とバッファの関係（壊さないための条件）

- `hw_frames` / `r_y` / `r_uv` / 詰めたまま渡す展開先のリング（8 段。`ringNo` で同じ段を使う）: 同時に使うのは GUI の未受け取り ≦ 3（先行の上限）＋ GUI の GPU 処理中 2（`VideoEngine::kMaxFramesInFlight`）
  ＋ デコード中 1 = 6。先行の上限を上げるならリングも増やす。超えるとログに `RING OVERRUN`（防ぐ仕組みは無い）。
- メインメモリの枠（`kStage` = 3）: 再利用は前回の取り込み完了（`h2d_ev_[s]`）を待つ（圧縮なしは別 GPU の既定ストリーム、
  圧縮ありは組のストリームで待つ）。
- 圧縮ありの別 GPU 側: 組 k を使う前に、既定ストリームに組 k の前回の完了（`k.done`）を待たせる。
  以降の cuvid の出力コピーが、まだ読んでいる面を上書きしないための保険（面はリングが一周するまで残るので、実際にはまず待たない）。
- `decode_ready` は常に `xfer_stream_` の最後（表示用 GPU のタイル `local_ev_` も待たせてから）で記録する（`record_decode_ready`）。

### 8.8 デコードの先行（decode_thread）

- 順方向の通常再生だけ、GUI の未受け取り（`inflight_frames`）が上限（`decode_ahead_limit()`。通常 2、NVDEC のリフレッシュより速い再生で 3）
  未満なら受け取りを待たずに次の刻みでもデコードする。
  1:1 だと 1 コマの周期が「デコード待ち ＋ GUI の受け取り・描画」の合計になる。
- エンコード中・一時停止・逆再生・コマ送り・シークでは使わない。一時停止はボタンより 1 コマ後で止まる（コマ送り・戻しは正確に ±1）。
- `CUDA_VIEWER_DECODE_AHEAD=0`（または 1）で従来の 1:1。
- 8 タイルでは効く（外すと 205 → 150fps）。4 タイルでは NVDEC 律速で差が見えなかった。

### 8.9 性能 HUD の値

| 行 | 意味 |
|---|---|
| デコード（待ち） | `get_decode_image` の実時間。内訳（▸）: 読み込み / GPU ごとの送る・受取 / 転送の発行 / その他（CPU 実時間）。待ちはほぼ「送る」に出る |
| 圧縮 | 別 GPU の前処理＋圧縮（GPU ごとの最大） |
| 転送 | 圧縮なし: D2H。圧縮あり: メインメモリへの書き出し（枠の空き待ちは除く） |
| 展開 | 表示用 GPU の取り込み〜差分戻し（GPU ごとの合計）。内訳（▸）: 取り込み / nvCOMP 展開 / 差分戻し・書き込み |
| 圧縮率 · 実効 GB/s | 元 ÷ 圧縮後、元の大きさ ÷ 圧縮と送出の遅い方 |
| NVDEC | GPU ごとの使用率（NVML と PDH の VideoDecode の大きい方） |
| デコード上限（目安） | GPU ごとに fps ÷ 動いている基の使用率 の最小。使用率は全基の平均なので、タイル数 < 基数の GPU は「使用率 × 基数 ÷ タイル数」に直す。基数は `cuvidGetDecoderCaps` の `nNumNVDECs`（取れなければ 1） |

- GPU の時間はストリーム上の経過時間なので、並行して動く処理と SM を取り合った時間も含む（カーネルが速くなっても数字に出にくい）。
- HUD は安定して順方向に再生している間だけ更新する（それ以外は直前の値で止めて「停止中 ·」）。
- 内訳（▸）は既定で畳む。列幅は文字の実測（TextMetrics）、HUD が画面に収まらないときは縦にスクロールする。

### 8.10 設定・環境変数

| 項目 | 場所 |
|---|---|
| 重み | `GPUInfo::decode_weight`、ini の GPU グループ `decode_weight` |
| 転送の圧縮 | `g_AppSettings.decode_xfer_codec`（`none` / `ans` / `cascaded` / `bitcomp`、既定 `ans`）、ini `Decode/xfer_codec` |
| 差分 | `g_AppSettings.decode_xfer_delta`（既定 true）、ini `Decode/xfer_delta` |
| `CUDA_VIEWER_DECODE_AHEAD` | デコードの先行の上限（既定 3、0〜3。経路ごとの上限 `max_decode_ahead()` との小さい方）。0 / 1 で切る |

### 8.11 実測

#### RTX 5000 Ada ×4（Gen4 x16、NVDEC 2 基 ×4）、16K 60fps 素材の 4 倍速

| 条件 | 結果 |
|---|---|
| 8bit・8 タイル・Bitcomp・差分あり | **約 220fps**（現状の最良） |
| 8bit・8 タイル・ANS・差分あり | 約 205〜215fps |
| 8bit・4 タイル | 約 120fps（各 GPU の NVDEC が 1 基しか動かない） |
| 8bit・8 タイル・圧縮なし | 約 110fps（転送 約 5.8ms） |
| 10bit・8 タイル・Bitcomp・差分あり | **137〜138fps**（変換 約 3ms） |

- 10bit は当初 110〜114fps で頭打ちだった。1 フレーム約 4.7GB を表示用 GPU のメモリで読み書きしていて、
  114fps で約 540GB/s（公称 576GB/s）= メモリ帯域律速。差分戻しを変換カーネルに統合して（8.5.2「詰めたまま GUI に渡す」・8.6）解消。
  統合の最初の版は surface への書き込みがばらけて変換 5.5ms・103fps に落ち、共有メモリ経由にして 3ms になった。
- 8bit は帯域律速ではないので統合しても fps は同じ（経路を揃えるため同じにした）。
- 1 GPU・2 GPU 4 タイルは NVDEC 律速で、統合カーネルにしても変わらない（遅くもならない）。
- 残る上限は NVDEC（GPU によって 80〜93%）・表示用 GPU の総負荷・デコードと描画のやり取りがほぼ同時に効いていて、単独のネックは無い。

#### RTX 4080 SUPER ＋ RTX 2070（Gen3 x4）、16K 8bit 4 タイル

- 4080 SUPER 単体: NVDEC 80%、37fps 頭打ち。
- 3:1 で約 48fps（4080 の NVDEC が張り付く）。2:2 は 2070 の NVDEC が張り付いて約 42fps（ANS）。圧縮なしの 2:2 は転送（約 3GB/s）で約 30fps。

#### 試して効果がなく戻したもの

- 受け渡し枠 3 → 6、作業領域 2 → 3 組（待ちは変わらず）
- 展開を別 GPU ごとのストリームに分ける、取り込みの見込みを縮める（体感やや遅い）
- デコードの先行を外す（8 タイルで 205 → 150fps に落ちたので戻した。8.8）

### 8.12 XferCodec の共用（デコードとエンコード）

マルチ GPU エンコード（表示用 GPU → 別 GPU）でも同じ `XferCodec` を向きを逆にして使う。エンコード側の流れ・同期・実測は
`ENCODE_CORE.md` の 6 / 10 節。

`XferCodec` はクラスを分けずに共用している。nvCOMP・Bitcomp・`xfer_pack` / `xfer_fetch`・枠の管理はデコード側で調整済みで、
2 つに分けると修正を両方へ入れ忘れる危険の方が大きいため。向きで違うのは入口だけ。

| | デコード（別 GPU → 表示用 GPU） | エンコード（表示用 GPU → 別 GPU） |
|---|---|---|
| 呼び出し元 | `nvgpudecode::transfer_compressed` | `save_encode::transfer_remote` |
| 1 つの受け持ち | 1 枚の別 GPU のタイル全部 | 1 タイル |
| 圧縮の入口 | `compress`（AVFrame。`xfer_fwd` で前処理。既定ストリームの後。既定ストリームにも組の完了を待たせる） | `nextTight` ＋ `compressPacked`（変換カーネルが詰めた並びを書き済み。`inputReady` = 変換完了の後） |
| `decompress` の書き込み先 | 表示用 GPU のリング、または詰めたまま（`ringSize > 0`） | 別 GPU の NVENC 入力フレーム（`ringSize = 0`） |
| 枠の再利用（`stageFree`） | `h2d_ev_[s]` | `VideoEncoder::h2d_ev[s]` |
| GPU 上の失敗（`deviceError`） | ログだけ（表示なので続ける） | 中断（ファイルに残るため） |

- **中身（init / 圧縮 / pack / fetch / 展開）を変えたら、デコードとエンコードの両方で確かめる。**
- 失敗の見方: `compress` / `compressPacked` / `decompress` の戻り値は起動と CUDA API の失敗（その場）。nvCOMP のチャンクごとの結果・
  展開後の大きさ・受け渡しのヘッダ（`xfer_fetch` が範囲外を読まないよう検査）は GPU が `hFlag_`（Mapped のメインメモリ）へ書き、
  `deviceError` で数フレーム遅れて読む。Bitcomp はチャンクの結果を返さないのでヘッダの検査だけ。
- 片方だけ調整を変えたくなったら（チャンクの大きさ、組の数 `kSets`、取り込みの見込みなど）、`init` の引数か入口を足して分ける。

### 8.13 今後の候補

- タイルの割り振りをビットレート（デコードの重さの目安）で均す（NVDEC の偏り対策。計算上 約 235fps）
- デコード設定で「受け持ちタイル数 < NVDEC の基数」の GPU に注意を出す
- 前処理を 2 次元の予測にして圧縮率を上げる（取り込みが軽くなる）
