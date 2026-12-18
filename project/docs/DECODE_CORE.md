# デコード（再生）のコア

ファイルを開いてから、1 フレームが全解像度の入力（RGBA8 / RGBA16。D3D11 のテクスチャを CUDA に取り込んだ array）に書かれるまで。
経路（AVI / CPU / NVDEC 1 タイル / NVDEC マルチタイル / マルチ GPU / 圧縮マルチ GPU）と 8bit / 10bit の組み合わせをすべて扱う。
1〜7 節が全経路の共通の仕組み、8 節がマルチ GPU デコード（割り振り・転送・圧縮・同期・性能 HUD・実測）の詳細。
全解像度の入力から先（画像処理・表示ツール・ヒストグラム）は `IMG_PROCESS_CORE.md`、いつ画面に出すか（表示のペース・組の輪）は `RENDER_CORE.md`、画面は `QML_UI_CORE.md`、書き出しは `ENCODE_CORE.md`。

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
        get_decode_image()
        high_res_seek_frame()
        play_single()
        seek_single()
        decode_one_frame()
        publish_frame()*
        prepare_next_frame()
        clamp_seek_target()
        finish_at_end()
        receive_decoded()
        vd : VideoDecorder[タイル数]
        Frame : VideoFrame
    }
    class nvgpudecode {
        send_video_packet()
        drain_one()
        get_multidecode_image()
        high_res_seek_frame_multi()
        publish_decode_frame()
        transfer_remote()
        transfer_compressed()
    }
    class cpudecode {
        publish_frame()
    }
    class avidecode {
        publish_frame()
    }
    class YuvPlaneRing
    class XferCodec
    class audio_decode
    class VideoEngine {
        upload(VideoFrame)
        nvdecTilesToSurface()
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
- 変換（YUV → RGBA）は GUI 側（`VideoEngine::upload`、GUI スレッド）が CUDA で全解像度の入力へ直接書く（surface）。
- 受け渡しは「GUI が 1 枚受け取ったらデコードが次へ進む」ハンドシェイク（3 節）。

## 2. ファイル

| ファイル | 役割 |
|---|---|
| `src/qmlui/playercontroller.cpp` | デコーダの選択（`start_decode_thread`）、`decode_view` で VideoEngine へ |
| `src/qmlui/playercontroller_vram.cpp` | VRAM 不足の扱い（開いた後の空きの確認 3.8・画像処理の作業用が足りないときに切る） |
| `src/main/vrampolicy.h` | VRAM の残し方（全体の 1 割。表示の組・開くとき・画像処理で共通）と、その理由の実測 |
| `src/videoprocess/decode_thread.*` | 基底。ループ（`processFrame`）、ハンドシェイク、先行、シーク、フレーム番号と pts、エンコード用の音声 |
| `src/videoprocess/nvgpudecode.*` | NVDEC（`*_cuvid`）。1 タイル / マルチタイル、タイル間の pts 整列、マルチ GPU の転送 |
| `src/videoprocess/cpudecode.*` | CPU デコード（MP4 で NVDEC に入らないもの） |
| `src/videoprocess/avidecode.*` | AVI（CPU デコード） |
| `src/videoprocess/yuv_plane_ring.h` | CPU デコード系の GPU 上のプレーン（3 面のリング） |
| `src/videoprocess/audio_decode.*` | 再生の音声（別スレッド） |
| `src/videoprocess/decode_gpu_map.h` / `xfer_codec.*` | マルチ GPU のタイル割り振り / 圧縮転送（8 節） |
| `src/qmlui/videoengine.cpp` | `upload`（変換の選択）、`nvdecTilesToSurface`（NVDEC のタイル。8bit / 10bit）/ `yuvToSurface`（CPU デコード） |
| `cuda_kernels/decode_8bit.cu` / `decode_10bit.cu` / `decode_rows.cuh` | 変換カーネル（5 節） |
| `src/main/__global__.h` | `VideoFrame`（受け渡し）、`DecodeInfo`（`VideoInfo`。大きさ・ビット深度・タイル構成） |

## 3. デコードスレッド（全経路共通。decode_thread）

### 3.1 デコーダの選択（`PlayerController::probeSource`）

拡張子・コンテナでは選ばず、映像の中身（コーデック・画素形式・大きさ・映像の本数）で決める。`openFile` が開く前に調べ、
開けないときは今のファイルを閉じずに理由を警告で出す。ファイルを開く画面の既定の絞り込みは動画の拡張子の一覧で、「すべてのファイル」も選べる。
ドロップはファイルなら何でも受ける（開けるかはここで決める）。

| 条件 | デコーダ |
|---|---|
| 4:2:0 で、H.264（8bit・4096×4096 以下）/ HEVC・AV1・VP9（10bit まで・8192×8192 以下） | `nvgpudecode` |
| それ以外で映像が 2 本以上（タイル分割） | 開かない（NVDEC で扱える形式だけ。理由と映像の形式を出す） |
| それ以外で H.264 / HEVC / AV1 の `yuv420p` / `yuv420p10` | `cpudecode` |
| それ以外で `avidecode` が読める画素形式（4.1 の表） | `avidecode`（FFmpeg の汎用の CPU デコード。名前は AVI の頃のまま） |
| その他 | 開かない（「この画素形式にはまだ対応していません」と映像の形式を出す） |

- **1 本の動画の再生・シークは `decode_thread` に 1 つ**（CPU の 2 つと NVDEC の 1 本で共通。2026-12-17 にまとめた）:
  順再生 `play_single`（`prepare_next_frame` → `decode_one_frame` → `publish_frame` / ファイルの終わりなら `finish_at_end`）、
  高精度シーク `high_res_seek_frame`（`clamp_seek_target`・UI を止める）→ `seek_to` → `seek_single`（届かなければ `publish_seek_fallback`）。
  経路で違うのは `send_video_packet`（送って 1 コマ受け取る。EAGAIN なら 1 コマ受け取ってから送り直す）・`drain_one`（終わりで残りを出させる）・
  `publish_frame`（CPU は GPU の面へ上げる、NVDEC は `publish_decode_frame`）・`publish_seek_fallback` の 4 つだけ。
  前の 3 つは FFmpeg のソフトウェアデコードが既定で、NVDEC が上書きする。タイル分割は `nvgpudecode` の `get_multidecode_image` / `high_res_seek_frame_multi`。
  以前は cpudecode・avidecode・nvgpudecode（1 本）が同じ流れを持ち、終端まわりの直しを 3 か所に入れていた。

- NVDEC を 4:2:0・10bit までに絞るのは、変換が NV12 / P010 の前提のため（4:2:2・4:4:4・12bit は cuvid の出力の形が変わる）。
  H.264 の 10bit は Blackwell より前の NVDEC が扱えないので CPU へ回す。
- カバー画像（`AV_DISPOSITION_ATTACHED_PIC`）は映像の本数に数えない（デコーダ・音声の時刻合わせも同じ）。
- 以前（〜2026-12-15）は拡張子で決めていた: `.mp4` / `.avi` / `.mkv` / `.mov` 以外は開けず、NVDEC に入らないものは `.mp4` だけ
  `cpudecode`・`.avi` だけ `avidecode` で、MKV・MOV の NVDEC に入らない動画は「非対応」になっていた。VP9 は NVDEC で扱えるのに選んでいなかった。

- タイル分割の動画 = 1 ファイルに映像ストリームが 2 / 4 / 8 / 16 本（2×1 / 2×2 / 4×2 / 4×4。左上から行ごとの順）。NVDEC 経路だけが扱う。
  本数の上限と並びは `cuda_kernels/tile_layout.h`（`kMaxTiles` / `tileGrid`）の 1 か所で決め、デコード・変換・書き出し・UI が同じものを見る。
  ほかの本数（3 本など）は並びが決まらないので開かない（以前は 1×1 として開き、ずれた画像になっていた。2026-12-09）。
  1 本の大きさが上の上限以下なら、全体は 16K（15360×8640 = 3840×4320 × 4×2）・32K（30720×17280 = 7680×4320 × 4×4）でもよい。
  上限は 4×4 × 8192 = 32768×32768。

- **最後のコマ番号（スライダーの終端）**: `decode_thread::get_last_frame_pts`。大きさ（`VideoInfo.width / height`）はストリームの情報から。
  1. 最後のキーフレームへシークし、終端までのパケットを読む（`scan_tail_packets`。デコードしない）。pts の最大と映像のパケット数を数える
     （編集リストで捨てる指定 `AV_PKT_FLAG_DISCARD` のパケットは数えない）。
  2. 次のどちらかなら、同じ所からデコードして実際に出た最後のコマで決める（`decode_tail_last_pts`。以前と同じ結果）:
     - 怪しい素材（`tail_suspect`）: pts の無いパケット・終わり以外の読み込みエラー・壊れたパケットの印（`AV_PKT_FLAG_CORRUPT`）・
       入れ物の無い形式（`AVFMT_NOTIMESTAMPS` の生ストリーム・IVF・OBU）
     - デコードの見積もり（パケット数 × 1 コマの画素数 ÷ 1 秒あたりの画素数）が 1 秒以内。1 秒あたりは NVDEC 30 億（1 基で 40〜50 億の実測より控えめ）、
       CPU 3 億（仮の値。要実測）。デコードするのはタイル 0 の 1 本だけ
  3. それ以外はパケットの pts の最大を使う。
  - 2 でデコードしてもコマが 1 つも出なければ開かない（「デコードできるフレームがありません」）。
  - 例: 16K 4×2（タイル 3840×4320）でキーフレームの間隔 2 秒なら約 60 コマ・見積もり約 0.3 秒 → デコードで確かめる（以前と同じ）。
    16384×12288 の AV1 の CPU デコード（約 150 コマ）は見積もり約 100 秒 → パケット。キーフレームが少ない長い素材も NVDEC でもパケット。
  - ログ: `[decode] 終端 last_pts=… (… s) packets=N est=X s decoded=… ms|no [suspect=no_pts|read_error|corrupt|raw_stream]`
  - パケットで決めて、実際より後ろになりうるのは、入れ物は正常で中身だけ壊れた素材・切れた最後のパケットに印が付かない形式（TS など）。
    そのときは下の「範囲の終わりより前でファイルが終わったとき」で止まる。
  - 経緯: 以前（〜2026-12-15）は常に終端まで全コマをデコードしていて、16384×12288 の AV1（CPU デコード、約 150 コマ）で開くのに分単位かかった。
    一般のプレーヤー（mpv・VLC など）は入れ物の長さをそのまま使い、FFMS2 などコマ単位のツールは全パケットの索引を作る（デコードはしない）。
- **範囲の終わりより前でファイルが終わったとき**（終端が実際より後ろだったとき）: そこを終端として止める（`finish_at_end`）。ログ `[decode] 範囲の終わりより前でファイル終了`（ファイルごとに 1 回）。
  警告は 1 コマ足りなくても出す（`ended_before_range`。正常なファイルは最後のコマが範囲の終わりの番号そのもの。2026-12-15 に 1 本・タイル分割でそろえた）。
  ファイルの終わりで読み直しはしない（再生・シークとも）。以前は 1 本の動画の再生とシークで、今の位置 + 1 から `AVSEEK_FLAG_ANY` で
  1 回読み直していた。終わりまで読み切った後なので新しいコマは出ず、キーフレームでない所から参照無しでデコードすることになる。
  NVDEC は参照が無くてもコマを出すので壊れた絵になり、シークでは取れていた正しいコマを上書きしていた
  （2026-12-17。B フレームの HEVC で 0 から 1 コマ戻す = 終端へのシーク で、592 が緑に崩れて出た）。
  - 再生: 1 本は以前から「2 回目の終端は範囲の終わりと同じ扱い」（`decode_end` → 範囲の先頭へ）。タイル分割は、終端で引き切っても揃わないタイルが
    あれば同じく終える（以前は前のコマを送り直し続け、終端で止まったまま・書き出しは終わらなかった）。
  - シーク: 目標のコマが無ければ、キーフレームから終わりまでデコードして取れた最後のコマをそのまま出す（`publish_seek_fallback` ほか。読み直さない）。
    タイル分割で、終わりのタイルのコマがそろわない（左 590・右 592 など）ときは、そのシークで全タイルに出てきた一番後ろのコマ（588）へ
    1 回だけシークし直す（`high_res_seek_frame_multi`。2026-12-17。以前はそろわない絵を publish 側が弾いて前のコマを送り直し、終端ボタンが効かなかった）。
    再生では、そろわないコマは出さずに終わるので、もともと 588 で先頭へ戻っていた。
  - 書き出し（`VideoEngine::encodeFrame`）: 前と同じ番号のコマ（送り直し）は書かず、前より小さい番号（先頭へ戻ったコマ）が来たら終える
    （以前は `decode_end` の直後に届く先頭のコマを最後に 1 枚書くことがあった）。スライダーの終端は詰め直さない。
- **1 コマもデコードできない素材**（3 でパケットから決めて開けたもの）: シークで終わりまで読み直しても取れず、まだ 1 枚も送っていなければ
  `fail_no_frame` → `decode_error`（「デコードできるフレームがありません」）でファイルを閉じる。以前は開いた直後の最初のコマを永久に待った（3.8）。
- **終端の吐き出し（デコーダに残ったコマを出させる）**: 受け取りは全部 `decode_thread::receive_decoded` を通す。デコードのエラーは飛ばして受け取り続ける。
  フレーム並列（CPU デコード）では壊れたパケットのエラーが後の受け取りで返る。以前はそこで「デコーダは空」とみなし、
  後ろに残っていた正常なコマを捨てていた（2026-12-15。B フレームのある H.264 で最後の 10 サンプルを壊した素材が、デコードできる 588・592 を出さず 587 で止まった）。
  NVDEC（`receive_into_slot`）と終端を確かめるデコード（`decode_tail_last_pts`）も同じものを使う。
  受け取れなかったときは出力先（リングの枠）を触らない。`avcodec_receive_frame` は出せるコマが無くても最初に出力先を空にするので、
  枠へ直接受け取ると終端の最後の 1 回で取れていた最後のコマが消える（2026-12-17。CPU デコードで終端ボタンが効かなかった:
  終わりまでデコードして取れた 592 が消え、空の枠なので `publish_frame`（当時は `gpu_upload`）が前のコマを送り直していた）。別の枠へ受け取り、取れたときだけ移す。
- 確かめる素材: `tools/broken_tail`（終端だけ壊れた素材・全部壊れた素材）。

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
| 開く時（`initialized_ffmpeg` が false） | `fail_open` で `Error_String` に理由を入れて false → `decode_error` → GUI がダイアログ（従来どおり） |
| ファイルを読めない（`read_packet`。I/O の失敗が 50ms おき 3 回やり直しても続く） | `fail_decode` → `decode_error` → GUI がファイルを閉じてダイアログ |
| 末尾の壊れたデータ等（I/O 以外の読み込みの失敗） | EOF と同じ（終端の処理） |
| 壊れたパケット（`avcodec_send_packet`）・受け取りの失敗・シークの失敗・パケットの複製の失敗 | `warn_ffmpeg`（同じもの = どこで・どのエラー はファイルごとに 1 回ログ。省いた回数は閉じるときに `[decode] 同じ失敗のため省略: N 回`）で続ける |
| CPU / AVI の GPU への転送（同期 `cudaMemcpy2D`）の失敗 | `fail_decode` |
| 別 GPU のタイルの転送先を確保できない | `fail_decode` |
| 別 GPU のタイルの転送（CUDA API・nvCOMP の起動）の失敗 | そのコマは前のコマを再送（`publish_decode_frame` の先頭で取った `Frame` の写しへ戻す。番号は転送の後で進めるので進まない）。`kMaxXferFails`（30）回続いたら `fail_decode` |
| 圧縮転送の GPU 上の失敗（`XferCodec::deviceError`。8.12） | ログだけ |
| 開く時に表示用 GPU を選べない（`cudaSetDevice`） | `initialized_ffmpeg` が false（`Error_String` に理由）→ `decode_error` |
| 転送の途中で GPU を選べない・戻せない | その転送の失敗として扱う（上の「別 GPU のタイルの転送の失敗」） |
| GPU で待つ印（`decode_ready` のイベント）を付けられない | デコーダの側でコピーの終わりを CPU で待ってから渡す（`decode_ready` なし） |
| 音声のシーク・壊れた音声パケット | 警告を出して続ける（`FF_OK`） |

- `fail_decode` は 1 回だけ `decode_error` を出し、以降の `processFrame` は何もしない。
- FFmpeg 自身のログ（`av_log`。壊れたパケットでパーサが出す `missing picture in access unit with size N` など）は
  `src/main/ffmpeglog.*` が Qt のログへ流し、**同じ内容はファイルごとに 1 回だけ**出す（同じ内容 = 発信元と、数字を除いた本文が同じ）。
  壊れた素材ではパケットごとに出て、ループ再生では終端に着くたびに繰り返し、ほかのログが読めなくなっていた（2026-12-15）。
  シークが終端へ届かなかったときの `[nvgpudecode] 終端へ届きませんでした …` も、同じ (目標, 届いた所) はファイルごとに 1 回。
  開くたび（`probeSource` の先頭）に数え直し、前のファイルで省いた数を `[ffmpeg] 前のファイルで同じ内容のため省略: N 行（M 種類）` で出す。
  FFmpeg の `AV_LOG_SKIP_REPEATED` は続けて全く同じ行しかまとめないので使わない。`CUDA_VIEWER_LOG_FILE` のファイルにも残るようになった（以前は stderr だけ）。
- ダイアログに出る文言（`fail_open` / `fail_decode` の引数）は短く、何が起きたかだけを書く（「ファイルを開けません（…）」「デコードできるフレームがありません」など）。
  原因の推測や経緯は書かない。FFmpeg・CUDA のエラー文字列は括弧で後ろに付ける。ダイアログの題が「デコードエラー」なので、本文に「デコードに失敗しました」は重ねない。
  書き出し中に起きたときは同じ文言が書き出しの状態の行に「中断: … · 途中まで保存」として出る。
- CUDA / FFmpeg の戻り値は全部見る。続けられるものは `CUDA_OK` / `FF_OK`（`src/main/apicheck.h`。同じ場所は最初の 5 回まで警告）で
  警告して、代わりの手（CPU で待つ・そのコマを捨てる）を取る。見ないのは解放（`cudaFree`・`cudaEventDestroy`・`cudaStreamDestroy` など。
  失敗しても取れる手が無い）と、終わりを知らせる `avcodec_send_packet(nullptr)`（すでに終わっていれば EOF が返るだけ）。
- 回復できない GPU のエラー（illegal memory access など、CUDA のコンテキストが壊れるもの）は、以降の CUDA の呼び出しが全部失敗し、
  ファイルを開き直しても cuvid が `INVALID_DEVICE` などで失敗し続ける（プロセスを終えるまで戻らない）。QML 版は `GpuFault`
  （`src/qmlui/gpufault.*`）が GPU ごとの印（終わったイベント）を 1 秒ごとに問い合わせて見つけ、再生を止め（書き出し中ならキャンセル）、
  「再起動してください」を 1 回出す。以降は開く・再生・書き出しを断る（同じ知らせを出す）。後始末はしない（壊れたコンテキストでは
  片付けの途中で待ち続けるおそれがある）。どこで起きたかは各所の `[CUDA]` のログで見る。印は GPU のプライマリコンテキストが
  動き出してから作る（先に作ると FFmpeg の `primary_ctx` が "incompatible flags" で失敗して経路が変わる）。
- 再生のループ（1 タイル・CPU・AVI）は、終端 → 読み直し → 終端 を 2 回で打ち切り、範囲の終わりと同じ扱いにする
  （processFrame のミューテックスの中で回り続けると GUI まで固まるため。シークの側は従来から同じ打ち切り）。

### 3.6 表示のペース（vblank に合わせて出す。QML 版の PlayerController）

表示のペース（vblank に合わせて出す・リフレッシュより速い再生・表示しないコマを送らない・デコードの上限・UI の通知）は
`RENDER_CORE.md` 2〜5 章へ移した。デコーダ側の要点だけ:

- 表示のペースの最中は、受け取りの返事を待ち行列から出したときに 1 枚ずつ返す（`receve_decode_flag`。リングの勘定は変わらない）。
- 出せる速さより速い再生では、どのみち出ないコマをデコーダが送らずに捨てる（`can_skip_for_display`。`CUDA_VIEWER_DECODE_SKIP=0` で使わない）。
  判断の式と経緯は `RENDER_CORE.md` 2.3。
  ★ 捨てたコマではリングを回さない（次のデコードは同じ枠へ書く）。捨てるたびに回すと、GUI が vblank を待って持っている
  コマ（未受け取り）の枠まで一周して上書きする。60Hz・重い画像処理（1 コマ約 33ms）で 1 秒に約 190 コマ捨てたとき、
  表示用 GPU でデコードしたタイルだけ新しいコマになって絵が割れた（別 GPU のタイルは捨てたコマを転送しないので古いまま）。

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
  - 表示側の後始末: 処理済みのコマを捨て、組（表・処理済み・裏・空き）と全解像度の画像・画像保存用を全部消す。表の組は次の描画の sync で外してから消す
    （`syncFront` → `continueRelease`）。全部消えて GPU が手放したら `fileResourcesReleased`（`RENDER_CORE.md` 6.3）。次のファイルの最初のコマでは
    全解像度の画像なども作り直す（どのファイルも同じ手順で始める）。
  - 以前は前のファイルの組を次のファイルで使い回し、大きさの違う組は再生を始めた後に消していた。その最初のコマで GL の処理が
    16〜26 ms 待たされ、表示のペースが約 1 秒 2 sync 先に出していた（約 40 枚/秒）。
  - ウィンドウが隠れていて描かない間は表示側の後始末が進まない（見えて描いたときに進む）。
  - ログ: `[VideoEngine] 前のファイルの組を片付けた: … ms（描画 … 回を待った・GPU の終わりを待つ … ms）`・
    `[open] 前のファイルの後始末が終わった: 開く指示から … ms（デコーダ 止めてから … ms・表示側 … ms）→ 新しいファイルの準備へ`
- `QThread` 自体は `finished` で `deleteLater` しない。`finished` はデコーダのデストラクタ（`deleteLater`）より前に出るので、
  GUI スレッドで消すと `~QThread` がスレッドの終わりを待ち、片付けの間（約 0.33 秒）GUI スレッドが止まっていた
  （2026-12-03。一時的に入れたサンプラーで取った GUI スレッドのスタック: DeferredDelete → `~QThread` → `QThread::wait`）。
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
- 再生を始める前に VRAM の残りを測る（`openVramShortage`。NVML）。このファイルで使う GPU（表示用 ＋ タイルをデコードする GPU）の
  どれかで空きが全体の 1 割を切っていたら、再生せずに閉じて「VRAM 不足」の警告を出す（2026-12-12）。
  - Windows（WDDM）は VRAM が足りなくても確保を失敗させず、メインメモリへ追い出して続ける。そのまま再生すると、
    GUI スレッドがドライバの中で 1 回 0.3〜1.6 秒待たされ続けて固まる（落ちない・エラーも出ない。
    `[stall] … 一番多い先頭: nvcuda64!…`）。NVIDIA の「CUDA - システムメモリ フォールバック ポリシー」を「優先しない」にしても同じだった。
  - 実測（32K 10bit・4×4 タイル、34.4 GB の GPU）: 4-4-4-4 は表示用 GPU の空き 1.8 GB（5%）で固まり、
    1-5-5-5 は空き約 6.2 GB（18%）で再生できた。足りないときは表示用 GPU の重みを下げるか、VRAM の多い GPU を使う
    （確保を減らす工夫はしない。README の判断）。
  - 開いた後に測るのは、見積もりの式を持たずに、実際に確保した後の値（他のプロセスの分も含む）で決めるため。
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
    N -- 1 --> S[decode_thread::play_single<br/>CPU デコードと共通]
    N -- 2/4/8/16 --> M[get_multidecode_image<br/>タイル間の pts 整列]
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

### 4.1 汎用の CPU デコード（avidecode。AVI に限らない）

- FFmpeg の CPU デコーダ（`avcodec_find_decoder`、スレッド自動）。結果を `cudaMemcpy2D`（同期）で `YuvPlaneRing` の面へ。
  コンテナ・コーデックは問わない（3.1 の表で NVDEC にも `cpudecode` にも入らないもの）。読めるかは画素形式で決まる（下の表）。
- 対応する画素形式と `plane_format`:

  | FFmpeg | `YUVFMT_*` | 経路 |
  |---|---|---|
  | `uyvy422` | `UYVY422_8`（packed、plane[0] だけ） | 8bit |
  | `yuv420p` / `yuv422p` | `YUV420P_8` / `YUV422P_8` | 8bit |
  | `yuv420p10` / `yuv422p10`（LE / BE） | `YUV420P_10` / `YUV422P_10` | 10bit |
  | `gbrp10`（FFV1 など） | `GBRP_10`（plane = G, B, R） | 10bit |

- `gbrp10` は RGB の値がそのまま入る（リミテッドレンジの変換なし）。10bit 表示の検証用テスト素材はこれで作る（`QML_UI_CORE.md` 5.2）。

### 4.2 CPU（cpudecode。H.264 / HEVC / AV1 の 4:2:0 で NVDEC に入らないもの）

- H.264 / HEVC / AV1 のソフトウェアデコーダ（`selectDecoder`。どれもフレーム並列・スレッド数は自動）。
  以前は H.264 だけ並列で、`thread_count` の既定が 1 なので libdav1d・HEVC は 1 スレッドだった（16K の AV1 で 1 コマ秒単位）。AV1 は `libdav1d` があればそれ
  （FFmpeg の `av1` は GPU の hwaccel が無いとデコードできない）。
- 出力は `yuv420p`（8bit）か `yuv420p10`（10bit。BE も）。`publish_frame` で 3 面を `cudaMemcpy2D`。
- 1 タイルのみ（`width_scale = height_scale = 1`）。

### 4.3 NVDEC 1 タイル（流れは decode_thread::play_single / seek_single）

- `*_cuvid`（`h264_cuvid` / `hevc_cuvid` / `av1_cuvid` / `vp9_cuvid`）を FFmpeg 経由で使う。表示用 GPU のコンテキストに置く（`primary_ctx`）。
- 出力は NV12（8bit）/ P010（10bit。値は 16bit の上位 10bit）。`hw_frames[ringNo]` の面を `Frame.d_y / d_uv` にそのまま載せる。
- cuvid は出力コピーを積むだけで戻るので、完了は `decode_ready` イベントで GUI に待たせる（`VideoEngine::upload` が `cudaStreamWaitEvent`）。
- 受信は `receive_into_slot`（`tmp_frame` へ受けて成功時だけリングへ移す。失敗でリングのコマを壊さない）。
- 1 タイルの動画は常に表示用 GPU でデコードする（マルチ GPU の重みは効かない）。
- パケットの投入は `send_video_packet`、終わりは `drain_one`（再生・シーク共通。流れは CPU デコードと同じ `decode_thread`）。EAGAIN（出力が満杯）なら 1 枚受け取ってから同じパケットを送り直す
  （受け取れたときも送り直す。以前は受け取れたらそのパケットを捨てていて、そのぶんコマが欠けた）。

### 4.4 NVDEC マルチタイル・1 GPU（get_multidecode_image）

- タイルごとにデコーダ（`vd[i]`）。パケットはデコーダではなく `pending_[i]` に積み、`pump_stream` で 1 本入れたら必ず受け取る
  （cuvid の出力サーフェス 25 枚を食い潰さないため）。
- cuvid は出力の遅れがストリームごとに違うので、`align_tiles_pts` で一番進んだタイルに揃える。揃わないコマは出さず前のコマを再送
  （`check_tile_pts_mismatch`、連続 8 回で諦めて通す）。
  ファイルの終わりで揃わない（遅れているタイルにもう読むパケットが無い）ときは、そのタイルのデコーダに残っている分を出させて揃え直し
  （`drain_lagging_tiles`）、それでも揃わなければ今のコマ（全タイルにある最後のコマ）を終端にして先頭へ戻る（`finish_at_end`）。
  終わりが壊れていてタイルで残るコマが違う素材（588 の次が左 590・右 592）で、以前は 588 で 1 コマ送りが 1 回空振りしてから先頭へ戻っていた（2026-12-17）。
- `publish_decode_frame` で全タイルのポインタを `Frame` に載せる（`tile_count`、`tile_w / tile_h` = 1 本の大きさ）。
  画面の大きさは `VideoInfo.width × width_scale` × `height × height_scale`。
- 各タイルから 1 枚ずつ取り出すのは `collect_tile_frames`（再生・シーク共通。まだ取れていないタイルにだけ投入し、
  読み足しの回数 `kLoopGuard` で打ち切る）。

### 4.6 nvgpudecode の関数の分け方（2026-12-09 に整理）

| 段 | 関数 |
|---|---|
| 開く | `initialized_ffmpeg` → `create_display_device`（表示用 GPU の FFmpeg デバイスコンテキスト。primary_ctx → current_ctx → 既定）→ ファイル・映像ストリームの本数（`tileCountSupported`）→ `open_tile_decoder`（タイルごと。別 GPU は `remote_hw_ctx`）→ 動画情報 → `describe_tile_layout`（並び・NVDEC の基数・割り振りの表示）→ `init_ready_events`（`decode_ready` / `consumed`）→ 音声 |
| 1 コマの下ごしらえ | `prepare_next_frame`（`decode_thread`。シーク・逆再生の flush と範囲の端。NVDEC・CPU 共通）、`flush_decoders`（映像・音声の flush。NVDEC は保留パケットの破棄も）、`send_eof` |
| 取り出し | 単一 `send_video_packet` / `drain_one`（流れは `decode_thread::decode_one_frame`）、マルチ `collect_tile_frames` → `align_tiles_pts` |
| 引き渡し | `publish_decode_frame`（別 GPU のタイルは `transfer_remote` / `transfer_compressed`） |
| シーク | `clamp_seek_target`（`decode_thread`。範囲外の目標を端へ）→ `seek_to` → 単一 `decode_thread::seek_single` / マルチ `high_res_seek_frame_multi`（目標のコマまでデコード。届かなければ `publish_seek_fallback`。マルチで終わりのタイルがそろわなければ `newest_frame_in_all` へシークし直す） |

### 4.5 NVDEC マルチ GPU（圧縮なし / 圧縮あり）

- タイルを GPU ごとの重みで割り振り（`decode_gpu_map.h`）、別 GPU のタイルはその GPU の cuvid でデコードしてから表示用 GPU へ送る。
  - 圧縮なし: 別 GPU → メインメモリ（ページ固定 3 枠）→ 表示用 GPU のリング `r_y / r_uv`（2 段コピー）。
  - 圧縮あり: `XferCodec`（nvCOMP。ANS / Bitcomp / Cascaded、差分あり / なし）。QML 版で条件を満たせば展開しただけの
    「詰めたまま」のタイルを渡し（`tile_packed`）、差分は GUI の変換カーネルが戻す。
- `decode_ready` は表示用 GPU の転送ストリームの最後で記録する（全タイルの完成）。GUI は従来どおりこれだけ待つ。
- 詳細（割り振り・同期・HUD・実測）は 8 節。

## 5. GUI 側の変換（VideoEngine::upload）

### 5.1 8bit / 10bit の経路の選択

- **10bit 経路（全解像度の入力 RGBA16）**: `wantsRgba16` が真のとき。NVDEC は `VideoInfo.bitdepth > 8`、CPU 系は 10bit のプレーン
  （`YUV420P_10` / `YUV422P_10` / `GBRP_10`）。QML 版だけ。
- **8bit 経路（RGBA8）**: それ以外。
- 切り替えは素材ごとに自動（全解像度の画像を作り直す）。以降の画像処理・ヒストグラム・書き出しもこの深さで動く
  （`IMG_PROCESS_CORE.md` 4.1）。

### 5.2 変換カーネルの一覧

| 入力 | 8bit 経路（RGBA8） | 10bit 経路（RGBA16） |
|---|---|---|
| NVDEC NV12 / P010（1・2・4・8・16 タイル、マルチ GPU・圧縮も） | `decode_rows_nv12_to_rgba8`（`decode_8bit.cu`） | `decode_rows_p010_to_rgba16`（`decode_10bit.cu`） |
| 　同、先頭・pitch が 16 の倍数でないとき（予備。本数によらない） | `nv12_tiles_to_rgba8_surf` | `p010_tiles_to_rgba16_surf` |
| `YUV420P_8` | `yuv420p_to_RGBA_8bit_surf` | — |
| `YUV420P_10` | — | `yuv420p10_to_rgba16_surf` |
| `YUV422P_8` | `yuv422p_to_RGBA_8bit_surf` | — |
| `YUV422P_10` | — | `yuv422p10_to_rgba16_surf` |
| `UYVY422_8` | `uyvy422_to_RGBA_8bit_surf` | — |
| `GBRP_10` | — | `gbrp10_to_rgba16_surf` |

- 10bit のプレーンは必ず 10bit 経路に入る（`wantsRgba16`）ので、10bit のプレーンを RGBA8 に落とすカーネル（`yuv420p_to_RGBA_10bit_surf` など 3 本）は
  使われていなかった。2026-12-15 に消した。
- 色の行列とレンジは素材ごと（5.4）。HDR（PQ / HLG）は非対応（伝達特性・色域は変換せず SDR として扱う）。
- NVDEC の本線は行ごとのカーネル（`decode_rows.cuh`）。1 ブロック = 1 タイルの Y 2 行 ＋ UV 1 行、1 スレッド 16 バイトずつ読み、
  タイルごとに読み方を切り替える（普段の NVDEC の並び / 圧縮転送の詰めた並び ＋ 差分戻し）。書き込みは共有メモリ経由でまとめる。
  タイル数によらず 1 回の起動（grid = (タイルの高さ / 2, タイル数)）。エンコード側の `encode_rows.cuh` と対。
- 変換カーネルは画像の上の行を 0 行目に書く。全解像度の画像はそのまま上が 0 行目で、どこでも反転しない。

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
  - ヒストグラム・処理パス・表示用の縮小も同じ `interop_stream` に積む（`IMG_PROCESS_CORE.md` 3.1）。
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

### 5.4 色の行列とレンジ（`decode_thread::set_color_info`・`cuda_kernels/yuv_matrix.h`）

- デコーダが開くときにストリームの `color_space` / `color_range` から決めて `VideoInfo.yuv_matrix` / `yuv_full_range` に入れる。
  VideoEngine が毎コマ `makeYuvCoef`（行列・レンジ・値のビット数 → 係数）で作り、変換カーネルへ値渡しする（`YuvCoef`）。
- 行列: BT.709 / BT.601（BT.470BG・SMPTE 170M）/ BT.2020（非定輝度。定輝度も同じ係数で読む）/ SMPTE 240M / FCC。
  **情報が無いとき（unspecified）は大きさで決める**: 全体（タイル分割は並べた全体）の幅が 1280 以上か高さが 576 を超えれば BT.709、
  それ以外は BT.601（mpv などと同じ。2026-12-15 に決めた）。動画情報の画素形式に「BT.601（推定）」のように出る。
  扱えない行列（YCgCo など）も大きさで決め、ログに `[decode] 未対応の色行列。解像度から推定` を出す。
- レンジ: `color_range` が JPEG か、画素形式が `yuvj*`（MJPEG など）なら full、それ以外は limited。動画情報に「· Full」が付く。
- BT.709 の係数は以前のカーネルに書いていた値（8bit: 1.1644 / 1.7927 / 0.2132 / 0.5329 / 2.1124、10bit: 1.5748 / 0.1873 / 0.4681 / 1.8556）
  をそのまま使い、式の形も変えていないので、**BT.709 limited の素材の NVDEC 経路は以前と 1 画素も変わらない**。
  ほかの行列は Kr / Kb から計算する。
- CPU デコードの 8bit のカーネル（`yuv420p` / `yuv422p` / `uyvy422`）は NVDEC の 8bit と同じ式（`yuv8_to_rgba_8bit`。小数点以下は切り捨て）にした。
  以前は整数の係数で四捨五入していたので、BT.709 の素材でも 1 段ずれる画素がある。
  `yuv422p` の 8bit は以前だけ full range 決め打ちだった（旧実装の名残）が、今はほかと同じく素材の情報で決める（無ければ limited）。
- 以前（〜2026-12-15）は全経路 BT.709 limited 決め打ちで、BT.601 の SD 素材・BT.2020 の素材・full range の素材の色がずれていた
  （書き出しも同じずれのまま書いていた）。
- 書き出しは今も BT.709 limited で書く（`ENCODE_CORE.md` 4.1）。全解像度の画像は RGB なので、元の行列によらず正しい BT.709 になる。

## 6. パターン早見表

| パターン | デコーダ | 受け渡し | GPU 間転送 | 変換（8bit / 10bit） |
|---|---|---|---|---|
| NVDEC・cpudecode に入らないもの（AVI など） | avidecode（CPU） | `SRC_YUV_PLANE` | — | プレーン形式ごと（5.2） |
| H.264 / HEVC / AV1 の 4:2:0（NVDEC 不可） | cpudecode（CPU） | `SRC_YUV_PLANE`（yuv420p / p10） | — | `yuv420p_to_RGBA_8bit` / `yuv420p10_to_rgba16` |
| 1 GPU・1 タイル | nvgpudecode single | `SRC_NV12_TILE`（1） | — | `decode_rows_*` |
| 1 GPU・マルチタイル | nvgpudecode multi | `SRC_NV12_TILE`（2/4/8） | — | `decode_rows_*` |
| マルチ GPU・圧縮なし | nvgpudecode multi | `SRC_NV12_TILE`（別 GPU 分は `r_y / r_uv`） | 2 段コピー | `decode_rows_*` |
| マルチ GPU・圧縮あり | nvgpudecode multi | `SRC_NV12_TILE`（詰めたまま or `r_y / r_uv`） | XferCodec | `decode_rows_*`（差分戻しを兼ねる） |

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
  表示用 GPU の重みは 1 以上（`minDecodeWeight`。ini に 0 が残っていても 1 として扱う）。
- そのコーデックを NVDEC で扱えない GPU は外す（AV1 は sm_86 以降）。使える GPU が無ければ全部を表示用 GPU。
- タイル分割していない動画（1 本）は表示用 GPU に固定（別 GPU に回しても分担にならず転送が増えるだけ）。
  設定画面は、GPU が 1 基なら重みを変えられない（`DecodeSettings::weightsNote`）。1 タイルの動画を開いていても変えられ、
  次に開くタイル分割の動画から効く（以前は 1 タイルの動画を開いていると変えられなかった）。
- 最大剰余法。端数は 余りの大きい順 → 重みの大きい順 → 表示用 GPU → 番号の小さい順。
- 表示用 GPU は（そのコーデックを扱えれば）必ず 1 タイル以上を受け持つ。重みの比で 0 に丸められたら、一番多く受け持つ GPU から 1 つ移す。
  全部を別 GPU に回すと、全タイルが転送・展開を通って揃うのを待つことになり、表示用 GPU の NVDEC も遊ぶため。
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
   │   解凍は engine の変換ストリームで upload のとき（8.5.3）: decode_ready 待ち → nvCOMP 解凍（展開先。1 面）→ 変換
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
- **詰めたまま GUI に渡す**（1 行が 16 バイトの倍数・高さ偶数）: 表示用 GPU では展開だけして差分は戻さず、
  `VideoFrame::tile_packed` を立てて展開先（`XferCodec` が 1 面持つ）を `d_y / d_uv` に載せる。
  GUI の変換カーネルが差分を戻しながら RGBA にする（8.6 の「変換」）。差分戻しの書き出しと読み直し（16K 10bit で 1 フレーム約 0.6GB）が無くなる。
  10bit が表示用 GPU のメモリ帯域で頭打ちだったため入れた（8bit も同じ経路に揃えている）。
  詰めたまま渡すタイルは転送先リング `r_y / r_uv` を確保しない。条件を満たさないときは `xfer_inv` で戻して `r_y / r_uv` へ。
- Bitcomp だけはネイティブ API で全体を 1 本で圧縮する。圧縮後の大きさを `bitcompGetCompressedSizeAsync` で GPU 上に受け、
  `xfer_split` で 64KB の仮想チャンクに切り分けてから同じ `xfer_pack` / `xfer_fetch` を使う（仮想チャンクは隙間なく並ぶので、
  表示用 GPU では取り込んだ先頭からそのまま展開できる）。

#### 8.5.3 解凍は使う側で（詰めたまま渡すとき）

- デコーダは取り込み（`XferCodec::fetch`。メインメモリの枠 s → 表示用 GPU の取り込み先[ringNo]）までを行い、コマに
  `VideoFrame::pending_expand`（`RingExpand`。`XferCodec` を共有で持つ）を付けて送る。`decode_ready` は取り込みの完了。
- engine は upload で、変換ストリームが `decode_ready` を待った後、変換の直前に `pending_expand->run`（`XferCodec::expand`。
  取り込み先[ringNo] → 展開先）。解凍するのは表示に出すコマだけ、時刻は Present の直後（`vblankDrawIssued` の後の upload）だけ。
  解凍の時間は 1 コマの GPU の仕事（`gpuWorkMs`）に入り、表示の間隔の決め方にも入る。
- 取り込み先・チャンク表・ヘッダはリングの段数ぶん持つ（解凍が upload まで遅れるため。16K・別 GPU 3 枚で約 1.2GB）。
  デコーダが次にその段へ取り込む前に `consumed`（engine が変換の後に記録 = 解凍の後）を GPU 側で待つ（`wait_slot_consumed`）。
  出さずに捨てたコマは解凍しないので待つものも無い。メインメモリの枠は取り込みで空くので 3 段のまま。
- 展開先（解凍した詰めた並び）は 1 面だけ持つ。解凍とそれを読む変換は engine の変換ストリームに順に積むので、
  次のコマの解凍は前のコマの変換が読み終えた後になる（同じコマを upload し直すときも、そのたびに解凍し直す）。
  以前はリングの段数ぶん持っていて、32K 10bit・別 GPU のタイル 12 本（1-5-5-5）で約 8GB 余分だった（2026-12-12）。
  ★ 展開先を変換ストリーム以外で読む処理を足すときは、展開先を分けるか、その処理も同じストリームに積むこと。
- 経緯（2026-11-29）: 以前はデコーダが送ったコマを全部 xfer_stream_ で解凍していた。240Hz・16K の 4 倍速（2 vblank ごと）で、
  出すのは 120 コマ/秒なのに解凍は 170〜220 回/秒。時刻も vblank と無関係で、解凍と次のコマの変換が描画・画面合成の時間帯に
  重なると、描画が GPU で約 2ms 待たされて vblank に遅れた（Present ごとの記録 `render_present.csv`。RENDER_CORE.md 9.1）。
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
  画素ごとの予備（8bit は `nv12_tiles_to_rgba8_surf_kernel`、10bit は `p010_tiles_to_rgba16_surf_kernel`。どちらも本数によらない
  同じ形）。予備は詰めたタイルを読めない（そのときは変換の失敗としてログ）。選ぶのは `VideoEngine::nvdecTilesToSurface`。
  以前の 1 ストリーム / x2 / x4 / x8 の結合カーネル（Widgets 版用）は 2026-12-10 に Widgets 版と一緒に削除した。
- CPU デコード（`yuvToSurface`）・AVI は別の経路のまま（形式が違い、GPU 律速でもないため）。
- 幅・高さが 16 の倍数でない素材（1366×768 など）も、行末は pitch の中まで読んで画面外を書かないので扱える（右端・下端を実機で確認済み）。

### 8.7 同期とバッファの関係（壊さないための条件）

- `hw_frames` / `r_y` / `r_uv` / 詰めたまま渡す取り込み先のリング（8 段。`ringNo` で同じ段を使う）: 同時に使うのは GUI の未受け取り ≦ 3（先行の上限）＋ GUI の GPU 処理中 2（`VideoEngine::kMaxFramesInFlight`）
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
| Decode (wait) | `get_decode_image` の実時間。内訳（▸）: Read / GPUn send・recv / Issue copies / Other（CPU 実時間）。待ちはほぼ send に出る |
| Compress | 別 GPU の前処理＋圧縮（GPU ごとの最大） |
| Transfer | 圧縮なし: D2H。圧縮あり: メインメモリへの書き出し（枠の空き待ちは除く） |
| Decompress | 表示用 GPU の取り込み〜差分戻し（GPU ごとの合計）。内訳（▸）: Fetch / nvCOMP decompress / Delta decode + write |
| ratio · effective GB/s | 元 ÷ 圧縮後、元の大きさ ÷ 圧縮と送出の遅い方 |
| NVDEC | GPU ごとの使用率（NVML と PDH の VideoDecode の大きい方） |
| Decode limit (est.) | GPU ごとに fps ÷ 動いている基の使用率 の最小。使用率は全基の平均なので、タイル数 < 基数の GPU は「使用率 × 基数 ÷ タイル数」に直す。基数は `cuvidGetDecoderCaps` の `nNumNVDECs`（取れなければ 1） |

- GPU の時間はストリーム上の経過時間なので、並行して動く処理と SM を取り合った時間も含む（カーネルが速くなっても数字に出にくい）。
- HUD は安定して順方向に再生している間だけ更新する（それ以外は直前の値で止めて「paused ·」）。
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
