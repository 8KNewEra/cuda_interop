# エンコード（書き出し）のコア

画像処理を反映したフレーム（全解像度の処理後 = CUDA の array）を、NVENC で動画ファイルに書き出すまで。
1 GPU 1 タイル / 1 GPU マルチタイル / マルチ GPU（圧縮なし・圧縮あり）と 8bit / 10bit の組み合わせをすべて扱う。
入力側（デコード）は `DECODE_CORE.md`、圧縮転送（`XferCodec`）の中身は `DECODE_CORE.md` の 8.5 / 8.12（デコードと共用）、
設定画面は `QML_UI_CORE.md` の 4.7、入力（画像処理の結果）は `IMG_PROCESS_CORE.md`、利用者向けの説明は `manual.html` の「動画の書き出し」。

## 1. 全体像

```mermaid
classDiagram
    direction LR
    class EncodeController {
        prepare() / start()
        tileAllowed() / sizeNote()
        updateTileAllocation()
        buildTileGpuMap()
    }
    class EncodeSettings {
        codec / preset / rc_mode ...
        encode_tile / width_tile / height_tile
        tile_gpu_map
        output_depth / dither
        xfer_codec / xfer_delta
    }
    class PlayerController {
        openEncodeSettings()
        start_encode()
        setEncodeState()
    }
    class VideoEngine {
        encode_mode()
        encodeFrame()
        stopEncode()
    }
    class save_encode {
        encode(Frame, srcTex)
        encode_video()
        encodeRowsTiles()
        transfer_remote() / transfer_peer()
        encoder_loop()（ワーカー）
        audio_loop()
    }
    class VideoEncoder {
        codec_ctx（NVENC）
        hw_frames : FrameSlot[ring]
        st / rst
        codec : XferCodec
    }
    class FrameSlot {
        frame（NVENC の入力）
        d_y / d_uv（変換の書き込み先）
        ready
    }
    class XferCodec
    class CUDA_ImageProcess

    EncodeController --> EncodeSettings : 編集
    PlayerController --> EncodeController
    PlayerController --> VideoEngine : encode_mode
    VideoEngine *-- save_encode : エンコード中だけ
    save_encode *-- "1..16" VideoEncoder : タイルごと
    VideoEncoder *-- FrameSlot : リング
    VideoEncoder o-- XferCodec : 別GPU・圧縮時
    save_encode ..> CUDA_ImageProcess : encode_rows_*
    save_encode ..> EncodeSettings : 読む
```

- 1 タイル = 1 本の NVENC ストリーム（`VideoEncoder`）。タイル分割すると 1 フレームを 2 / 4 / 8 / 16 本に分けて並列に書き出す。
- 変換（RGBA → NV12 / P010）は表示用 GPU で全タイルまとめて 1 回。別 GPU が受け持つタイルはその後で送る。
- NVENC への投入と書き込み（mux）はタイルごとのワーカースレッド。描画スレッドは変換と転送を発行するだけで待たない。

## 2. ファイル

| ファイル | 役割 |
|---|---|
| `src/qmlui/settings/encodecontroller.*` / `qml/panels/EncodePanel.qml` | 設定画面。タイル分割の可否、GPU の重みとタイルの割り振り、転送の圧縮 |
| `src/qmlui/player/playercontroller_encode.cpp` | `openEncodeSettings` / `start_encode`（範囲の先頭へシーク → 自己駆動のデコード → 進捗） |
| `src/qmlui/engine/videoengine.cpp` | `encode_mode`（`save_encode` の生成・破棄）、`encodeFrame`（全解像度の処理後の texture object と処理の終わりの印を渡す） |
| `src/videoprocess/encode/save_encode.*` | エンコーダ本体。クラスは 1 つで、`save_encode.cpp` = 生成・初期化・1 フレームの変換・解放、`_transfer` = 別 GPU への転送（6 節）、`_worker` = NVENC のスレッドと枠の空き待ち（7 節）、`_audio` = 音声（8 節）、`_common.h` = エラーの文言などの共有の部品 |
| `src/videoprocess/encode/encode_chroma.*`、`cuda_kernels/chroma_format.h` | 色差の形式の判定と、面の大きさの式（4.1.0） |
| `cuda_kernels/encode_rows.cuh` / `encode_8bit.cu` / `encode_10bit.cu` | 変換カーネル（5 節） |
| `src/videoprocess/common/xfer_codec.*` / `cuda_kernels/xfer_compress.cu` | 圧縮転送（デコードと共用） |
| `src/main/__global__.h` | `EncodeSettings`、`encode_out_10bit`、`nvenc_surface_estimate` / `encode_ring_size`、`codec_max_bitrate` |
| `src/info/logfile_control.cpp` | ini（`Encodesetting/*`）の読み書き |

## 3. 開始から終了まで

```mermaid
sequenceDiagram
    participant U as エンコード設定（EncodeController）
    participant P as PlayerController
    participant D as decode_thread
    participant E as VideoEngine（描画スレッド）
    participant S as save_encode
    participant W as ワーカー（タイルごと）
    U->>P: 開始（tile_gpu_map を作る）
    P->>E: encode_mode(ENCODING) → new save_encode
    P->>D: 範囲の先頭へシーク・再生（自己駆動）
    loop 1 フレームごと
        D->>E: VideoFrame（デコード結果）
        E->>E: 全解像度の入力 → 画像処理（全解像度の処理後）
        E->>S: encode(Frame, 処理後の texture object, 処理の終わりの印)
        S->>S: 変換・転送を発行（待たない）
        S->>W: ジョブ（slot）
        W->>W: ready を待つ → NVENC → mux
        E-->>D: 受け取り → 次のフレーム
    end
    P->>E: 範囲の終端・キャンセルで stopEncode → close（ワーカー終了・trailer）→ delete
    E->>P: encode_finished（失敗なら encode_error）
```

- 書き出すのは**再生範囲（開始〜終了）**、**画像処理を反映した全解像度の処理後**（表示ツールは入らない）。
- エンコード中はデコードの再生タイマーを切り、「1 枚受け取ったら 1 枚デコード」で進む（コマを落とさない）。
- `save_encode` のコンストラクタが例外を投げたら（VRAM 不足、エンコーダを開けない、出力ファイルを開けない等）`encode_error` でエラー表示して元に戻る。
  コンストラクタは本体 `init` を try で囲み、失敗したらスレッドを止めて `release_all(false)` で途中まで確保したもの（CUDA のメモリ・ストリーム・イベント、XferCodec、FFmpeg のコンテキスト）を全部返してから投げ直す。
  trailer は書かず、開いた出力ファイルは消す。音声スレッドとワーカーはヘッダを書き終えてから起動する（動いている `std::thread` を残して例外にすると `std::terminate`）。
- 途中の失敗（ディスクの空き不足・書き込みエラー・NVENC のエラー・転送や変換の失敗）は `save_encode::fail` が記録する（どのスレッドからでも、最初の 1 件）。
  以降の `encode_video` は何もしない。VideoEngine は毎フレーム `failed()` を見て、立っていたら `close()`（吐き切り → trailer）→ delete し、
  `encode_error`（「中断: …」）を出す。終わりの通知はエンコーダを閉じたときの 1 回だけ。
  VideoEngine 側の受け渡し（処理の終わりの印を付ける・全解像度の画像が無い）の失敗も中断する（`abortEncode`。黙って戻ると毎コマ同じ失敗を繰り返して終わらない）。途中までのファイルは残す（MP4 / MOV は trailer を書けないと再生できないことがある）。
  開始前は、CBR / VBR なら目標ビットレート × 本数 × 長さで保存先の空き容量を見積もり、足りなければ開始しない（EncodeController::start。CQ / CQP は見ない）。
  始めない理由は `EncodeController::refuseStart` で設定画面の状態欄に出す（設定を変えたら消す。`refused_`）。1 タイルの大きさ（`tileW` / `tileH`）とリングの段数（`encodeRing`）は
  VRAM の表示（`vramInfo`）と見積もり（`vramShortage`）で同じ関数を使う。設定画面の「必要 VRAM」は GPU ごとの量で、警告の「必要」と同じ計算（`vramNeed`）。
  短い待ち行列（下の `compact_ring`）で始めたときの量を出すので、空きがあるときに実際に使う量はこれより多い。
  VRAM も GPU ごとに見積もって空き（NVML。0.5 GB は残す）と比べ、足りない GPU があれば開始しない（`EncodeController::vramShortage`。
  数えるのはタイルのプール ring 面、NVENC の中の分 1 本あたり 10 面、エンコーダを置く GPU ごとの決まった分 1.6 GB、
  別 GPU へ送るタイルの XferCodec（表示用 GPU に ≒ 5 面・受け取る GPU に ≒ 2 面）か圧縮なしの中継 ring 面。
  NVENC・決まった分・5 面は 32K・16 タイル・av1_nvenc p1 の実測 4 つ（別 GPU 3 本・5 本、表示用 GPU 5 本 + 送る 11 本・1 本 + 送る 15 本）に合わせた。
  式は `vramCost`、根拠はそのコメント）。
  案内は、エンコードの重みを変えれば入る割り振りがあるとき（`weightsCanFit`）は「その GPU の重みを下げて」。無いとき（`vramAdvice`）は「色差を変えるか、デコード設定で表示用 GPU の重みを下げて」。
  4:2:0 なら色差、元の動画のタイルをほかの GPU へ回せない（`canMoveDecodeTiles`）ならデコード設定の方は出さず、どちらも無ければ「ほかのアプリを閉じて」。
  表示用 GPU は必ず 1 タイル以上を受け持ち、送るタイルの分も使うので、重みを下げても減り方は小さい。
  足りなければ、B フレームなしのときは待ち行列を短くして（`compact_ring`: async 4 → 2・surfaces 8 → 4・ring 12 → 6）もう一度見積もり、入ればそれで始める。
  画質は変わらない。16384×12288 の 4 タイル（1 面 75.5MB）で 9.4 → 6.4GB（2026-12-23）。プールの予備 4 面は使われていなかったのでやめた。
  全体の 1 割を残す形は、余裕のある GPU まで断ったのでやめた（残しは 0.5 GB）。
  NVENC の分を数えなかったときは、表示用 GPU に 5 タイルで 34.23 / 34.4 GB まで埋まり、Windows がメモリを追い出して
  エンコード中に GUI が数秒ずつ止まり、終わった後の再生も遅いままだった（2026-12-09）。見積もりは `[encode] VRAM:`、準備の後の実際は `[mem] エンコードの準備の後:` に出るので、ずれたら式を直す。
- エンコードの終わり（範囲の終端・キャンセル・終端に届いた・設定画面を閉じた）では必ずエンコーダを閉じる（`VideoEngine::stopEncode`。`start_encode` の
  待ちのループを抜けたとき、`finished_encode` の先頭）。以前は「次のコマが来たら閉じる」だけで、キャンセル後に再生が止まると残り、
  次の開始で使い回されて不正アクセスになった。開始時（`encode_mode(ENCODING)`）に前回のエンコーダが残っていたら、警告を出して
  結果を通知せずに閉じてから作り直す（使い回さない）。
- 状態（`STATE_NOT_ENCODE` / `ENCODE_READY` / `ENCODING`）は `PlayerController::setEncodeState` で PlayerController・デコーダ・
  VideoEngine に同時に入れる（VideoEngine は `ENCODING` を受けたときにエンコーダを作る。失敗は `encode_error`）。
  閉じるのは `VideoEngine::stopEncode` の 1 か所（close → 結果を `encode_finished` / `encode_error` で 1 回だけ通知 → delete）。
- CUDA API・nvCOMP の戻り値はエンコード中も全部見る（`save_encode::ck`、XferCodec の戻り値）。nvCOMP のチャンクごとの結果と展開後の大きさ、
  受け渡しのヘッダは GPU 上で検査して印を立て（`XferCodec::deviceError`、数フレーム遅れて分かる）、見つけたら中断する。
- VRAM 不足は開始時に出る（NVENC のフレーム・エンコーダ・転送の中継・XferCodec）。XferCodec は確保できなければ圧縮なしへ、
  メインメモリ経由の準備ができなければデバイス間コピーへ落とし、それ以外は例外（文言に「VRAM」を含める）→ 解放 → エラー表示。
- 終了は `save_encode::close()`（デストラクタも呼ぶ。ワーカーへ EOS → 吐き切り → 音声 flush → `release_all(true)`: trailer → 解放）。キャンセルでもファイルは正しく閉じる。
  - 途中で止めたときの確認（2026-12-15、コードで追った）: 1 コマの変換と全タイルへの投入は `encode_video` の 1 回で済み、キャンセルが効くのはコマの間だけなので、
    タイルのファイルはどれも同じコマ数で終わる。投入済みのコマは NVENC まで渡して吐き切ってから trailer を書く。閉じた後に届いたコマはエンコーダが無いので何もしない。
  - 範囲の終わりより前でファイルが終わったとき: 送り直されたコマ（前と同じ `decode_seq`）は書かず、先頭へ戻ったコマ（前より小さい番号）が来たら終える（`VideoEngine::encodeFrame`。`DECODE_CORE.md` 3.1）。
  - 送り直しは番号では見分けない（2027-01-02）。番号は pts から丸めて作るので、間隔が一定でない素材では別のコマが同じ番号になり、1 コマ落ちていた。
    重なったコマも書くので、終わりは枚数ではなく「範囲の最後の番号まで書いたか」で見る（`encodeReachedEnd`）。
  - コマの時刻は「最初のコマからの番号の差」（`save_encode::encode`。2027-01-02）。以前は書いた順の連番で、コマの抜けた素材（画面が変わったときだけ
    記録するスマホの画面録画。6157 コマぶんの長さに 691 枚）が詰まって早送りになり、音ともずれた。抜けの無い素材では連番と同じ。
    進捗も枚数ではなく範囲の中の位置で出し（`encodePosition`）、終わりに「素材に無いコマ N」を付ける。速度は書いた枚数で出す。
  - 書き出し中にデコードが失敗したとき（ドライブが外れた等の `decode_error`）: 先にエンコーダを中断して閉じ（`VideoEngine::abortEncodeWith`。ここまでのファイルは残る）、
    それからファイルを閉じる。待ちのループは `encode_error` で抜ける。以前はファイルだけ閉じて、書き出し中のまま待ち続けた（2026-12-15）。
  - 進捗の総数は範囲の両端を含むコマ数（終了 − 開始 + 1）。終わったときの表示は実際に書いたコマ数（`VideoEngine::lastEncodeFrames`）で、
    足りなければ「範囲の途中でファイル終了（N / M フレーム）」を付ける。以前は総数が 1 少なく、完了なら総数で埋めていた
    （いつも「599 / 599」・終わりが早くても 100%。2026-12-15 に終端だけ壊れた素材で見つけた）。
- **書き出し中にウィンドウを閉じる操作**（閉じるボタン・Alt+F4・タスクバー）: 閉じずに「書き出し中です / 書き出しを中止して閉じますか？」を出す
  （`PresentHost` の閉じる操作を `PlayerController::allowWindowClose` が止め、`closeConfirmRequested` → MainView の AlertDialog）。
  「はい」でいつものキャンセルをし（`cancelEncodeAndQuit`）、`start_encode` がファイルを閉じ終えてから `quitRequested` → 窓を閉じる。
  - 経緯: 書き出しの待ちのループは GUI スレッドでイベントを回しながら待つので、以前は閉じると窓だけ消え、見えないまま最後まで書き出してから終わっていた
    （ファイルは正しく閉じるが、終わったと思って強制終了すると MP4 / MOV は再生できなくなる）。
  - 強制終了・クラッシュ・停電では MP4 / MOV は索引（moov）を最後に書くので再生できない（FFmpeg の標準の動き）。MKV は途中まで再生できる。分割形式の MP4 にはしていない。

## 4. 出力の形

### 4.1 8bit / 10bit

| 入力（全解像度の処理後 / FBO） | コーデック × プロファイル | NVENC への入力 | 変換カーネル |
|---|---|---|---|
| RGBA8（8bit 経路） | すべて | NV12 | `encode_rows_rgba8_to_nv12` |
| RGBA16（10bit 経路） | H.264、または HEVC / AV1 の 8bit | NV12（ディザあり / なし） | `encode_rows_rgba16_to_nv12` |
| RGBA16（10bit 経路） | HEVC Main 10 / AV1 Main（10bit） | P010（値は上位 10bit） | `encode_rows_rgba16_to_p010` |
| RGBA16F（HDR 素材。4.1.1） | HEVC Main 10 / AV1 Main（10bit） | P010（BT.2020 の PQ / HLG） | `encode_rows_rgba16f_to_p010` |

画像処理（補正を含む）は、この変換の前に全解像度の処理後へ入っている（`IMG_PROCESS_CORE.md` 5・5.6）。変換は読むだけ。

- 判定は `encode_out_10bit()`（設定画面と `save_encode` で共用）: 10bit 経路 × HEVC / AV1 × `output_depth = 10`。
- SDR の書き出しの行列とレンジは BT.709 limited で、VUI にもそう書く。原色の印だけは素材と同じにする（P3 や BT.2020 の SDR 素材。値を変えていないので。
  印が無い素材と、HDR 素材を SDR にしたものは BT.709）。デコードは素材の行列で RGB にしている（`DECODE_CORE.md` 5.4）ので、
  BT.601 などの素材も BT.709 として正しく書き直される。
- ディザ（10bit → 8bit）は座標とチャンネルのハッシュで ±0.5 段階（フレーム間で同じ）。設定 `dither`。

#### 4.1.0 色差（4:2:0 / 4:2:2 / 4:4:4。`PLAN_CHROMA.md`）

| 色差 | NVENC への入力（8bit / 10bit） | カーネル | HEVC のプロファイル |
|---|---|---|---|
| 4:2:0（既定） | NV12 / P010 | 上の表のもの | Main / Main 10 |
| 4:2:2 | NV16 / P216 | 同じ名前 ＋ `_422` | `rext` |
| 4:4:4 | YUV444P / YUV444P16（U と V が別の面） | 同じ名前 ＋ `_444` | `rext` |

- 判定は `encode_chroma()`（`encode_chroma.h`。設定画面と `save_encode` で共用）。希望（`EncodeSettings::chroma`）が使えなければ 4:2:0 で書き、設定画面にそう出す。
  4:2:0 以外は HEVC で、GPU の世代（4:4:4 は 7.5 以上、4:2:2 は 12.0 以上）と、FFmpeg の `hevc_nvenc` の対応形式の両方がそろう GPU が 1 枚でもあるとき。
- 面の数・行数・1 行の要素数・VRAM の見積もりは `cuda_kernels/chroma_format.h` の式を使う。書き込み先・中継・転送は面の番号（0 = Y、1 = UV か U、2 = V）で回す（`FrameSlot::d` / `TileSize` / `VideoEncoder::stage`）。
- タイルは対応する GPU だけに割り振る（`EncodeController::gpuBlock`。表示用の GPU も、対応しなければ外す）。別 GPU への転送は圧縮なし・ありとも 3 形式に対応（6 章）。

#### 4.1.1 HDR 素材の書き出し（2026-12-26）

HDR 素材（PQ / HLG / Log。`PLAN_HDR.md`）のときだけ、設定に「色」が出る（`EncodeSettings::color_mode`）。

| 色 | 出力 | 入力にする画像 |
|---|---|---|
| 元の動画に合わせる（既定） | PQ は PQ、HLG は HLG のまま。BT.2020・limited・10bit。圧縮しない | 処理後（`procPlane()`、RGBA16F） |
| S-Log3 のまま（LUT を使わない Log 素材だけ。`PLAN_HDR.md` 8） | 元の曲線・色域・行列。limited・10bit | 処理後（同じ） |
| SDR にする | BT.709。8bit / 10bit を選べる | SDR の画像（`frames_.sdr()`。`ensureSdr` が処理後を圧縮した RGBA16） |

- 判定は `encode_keep_hdr()`（設定画面と `save_encode` で共用。結果は `save_encode::hdrOut`）。表示モード（モニターに合わせる・そのまま・SDR で表示）には左右されない。
- NVENC の H.264 は 8bit だけなので選べない。H.264 を選んであったら HEVC に替え、SDR に戻したら元に戻す（`codecBeforeHdr_`）。
- 式は `hdr_color.h` の `hdrFromLinear`（読み込みの `hdrToLinear` の逆）。原色が BT.2020 でない素材は読み込みで BT.2020 に直してあるので、出力はいつも BT.2020。
- 明るさの情報（MaxCLL / MaxFALL・作ったモニター）は素材のものを引き継ぐ。無ければ書かない。範囲を切り出しても測り直さない。
  画像処理をかけたときは MaxCLL / MaxFALL を書かない（`hdrGraded_`。測り終わるのが書き出しの後になる）。
  - 映像の中: `decoded_side_data` に入れると NVENC が書く（`set_color_tags`）。入れ物（mp4 / mov / mkv）: `coded_side_data`（`copy_light_info`）。タイルごとに同じものを書く。
- 転送の圧縮・タイル分割・マルチ GPU は SDR の 10bit と同じ道（違うのは変換カーネルと印だけ）。
- 引き継がないもの: HDR10+ と Dolby Vision のコマごとの情報（HDR10 / HLG の動画になる）。画像処理は全部入る（`IMG_PROCESS_CORE.md` 5.5）。
- 確かめ方: `tools/test_hdr/check_export.bat` に書き出した動画を落とす（色の印・明るさの情報・色見本の値を元の素材と比べる）。
  補正をかけたものは、かけた値を渡すと、同じ式で計算した期待値と比べる（`--grade`）。
- 実機で確かめたこと（2026-12-26、RTX 5000 Ada。`tools/test_hdr` の素材）:

| 書き出し | 見たもの | 結果 |
|---|---|---|
| PQ 4K（`pq_chart_4000`）、HEVC / AV1 | `check_export` | 色見本の差 0.00 / 0.01（1023 段）。色の印と明るさの情報は素材と同じ |
| HLG 4K、AV1 | 同上 | 差 0.01。印も同じ |
| PQ 8K、AV1、8 タイル（4×2） | 同上。アプリで開いた画面（縮小表示）の画素 | 差 0.00。継ぎ目に線・段差なし |
| HLG →「SDR にする」、AV1 10bit | アプリで開いた画面の画素と、SDR の期待値 | 差は最大 0.6（255 段） |
| SDR 10bit → AV1 10bit | 元の動画の画面との差 | 0.01（255 段） |
| SDR 8bit → HEVC 8bit | 同上 | 最大 2（255 段）。8bit の YUV と RGB の行き来の丸め（変換は以前と同じカーネル） |

  まだ: HDR の書き出しをマルチ GPU に分けたとき・転送の圧縮ありのとき（書き出しの GPU の分け方は記録していない）、mkv / mov、16K / 32K、書き出しの速さ。
- 計算で確かめたこと: デコード → 半精度 → 書き出しの往復で、PQ・HLG とも灰色の全段と無作為の約 100 万色が元の 10bit の値に戻る。
  mp4 / mkv / mov に書いた印と明るさの情報が読み戻せる。SDR 用のカーネルは以前と同じ PTX。

### 4.2 大きさとタイル分割

- 書き出す大きさは**偶数に切り下げる**（4:2:0。奇数なら右端 1 列・下端 1 行を捨てる）。`save_encode` の `width_ / height_`
  が書き出す大きさ、`texW_ / texH_` が入力の大きさ（入力は元の大きさで読む。上の行が 0 行目）。
  設定画面の情報欄に注記（`EncodeController::sizeNote`）。
- タイル分割（`encode_tile` = 1 / 2 / 4 / 8 / 16 → 1×1 / 2×1 / 2×2 / 4×2 / 4×4。`cuda_kernels/tile_layout.h` の `tileGrid`）は、
  1 タイルの幅・高さが偶数になり、かつ NVENC の上限（1 本 8192、H.264 は 4096）に収まるものだけ選べる（`EncodeController::tileAllowed`）。
  以前は 8 タイルのとき 1 本の大きさを調べていなかった（2026-12-09 に直した）。
  奇数になる分割を許すと NVENC が偶数に切り上げ、余った列が未初期化のまま入って色がにじむ（1366 の 2 分割 → 1368 幅になった）。
- **GeForce の同時エンコード数**: GeForce（TITAN を含む）は NVENC の同時セッションがシステム全体で 8 本まで（NVENC Application Note。
  プロ向けの GPU は制限なし）。1 タイル = 1 セッションなので:
  - エンコードに使う GPU（重み 1 以上）が全部 GeForce なら、タイルの選択肢は 8 本まで（`tileAllowed` → `allEncodeGpusSessionLimited`。
    GeForce かどうかは GPU 名で見る: `sessionLimitedGpu`）。
  - プロ向けの GPU が混ざっていれば 16 本まで出し、開始の前に GeForce に割り当てた本数が 8 本以下か確かめる（超えたら重みを下げるよう出して開始しない）。
  - 選べる並びが 1 つも無いとき（32K は 4×4 = 16 本しか無いので GeForce だけでは書き出せない）は、`blockReason` に理由を出して
    開始ボタンを無効にする。縮小して書き出す機能は入れない（2026-12-10 に決めた。ややこしくなるため）。
  - 他のアプリ（OBS・ブラウザ等）もこの 8 本を使うので、開始時にエンコーダを開けないことはある（ENOMEM →「VRAM 不足か同時使用数の上限」）。
- タイルの並びは左上から行ごと（デコードと同じ）。1 ファイルに映像ストリームを並べるか、タイルごとに別ファイル（`separate_files`。
  `out.mp4` → `out.tile0.mp4` …、音声はタイル 0 だけ）。書き出したタイル分割のファイルはこのアプリの NVDEC 経路でそのまま開ける。

- **向き（回転・反転）**: 絵は元の向きのまま書き、見えている向きを表示行列（`AV_PKT_DATA_DISPLAYMATRIX`。mp4 / mov / mkv とも書ける）で付ける。
  再生する側が回す（ほとんどのプレーヤーとこのアプリ。見ないソフトでは横倒しに見える）。絵を回さないのは、幅と高さが入れ替わると
  タイルの分け方と NVENC の幅の上限に影響するため。
- **VR・立体の形式**: 絵は元の並びのまま。形式は、設定画面を開くときに `PlayerController::exportVr` が決める（今映している形式。
  オフなら元のファイルの記載だけ）。次の 2 つで残す。
  - 記載（`save_encode::write_vr_info`）: `AV_PKT_DATA_SPHERICAL` / `STEREO3D`。FFmpeg が書けるものだけ付ける。
    タイル分割（1 本ずつが絵の一部）と、向きを直す印のある素材には付けない。

    | | mp4 | mkv | mov |
    |---|---|---|---|
    | 360° / 180° | ○ | ○ | ○ |
    | 正距円筒の一部・キューブマップ（記載のあったもの） | ○ | ○ | － |
    | 左右・上下の立体 | ○（右目が先は －） | ○ | － |
    | 魚眼・EAC・記載のないキューブマップ | － | － | － |

  - 名前の目印（`vrNameMark`）: 保存名の末尾に `_360_TB` などを足す。足した名前を `vrFromName` で読み戻し、同じ形式になるものだけを使う。
    名前だけで読めるなら足さない。足した分は `name_mark` に覚えておき、次に設定画面を開いたとき外して付け直す。
    足した名前のファイルがもうあれば `(1)` を付ける。

## 5. 1 フレームの流れ（save_encode::encode_video）

```
0) wait_slot_free     リングの slot を前に使ったフレームが NVENC から離れるまで待つ（全タイル）
1) 書き込み先         表示用 GPU のタイル: FrameSlot::d[面] = NVENC の入力フレームの面
2) 変換（st）         入力ができた印を待つ（処理の終わり。`inputReady`）→ encode_rows_*（全タイルを 1 回で）→ [ev]
                      圧縮転送のタイルは XferCodec の詰めた並びへ（encodeRowsTiles）
3) ev を返す          呼び出し側は ev を変換のストリームに待たせてから、次のコマで入力を書き換える
4) 転送の発行         タイルごと（6 節）。最後に fs.ready を記録
5) ジョブの投入       submit_job → ワーカーが fs.ready を待って avcodec_send_frame → パケットを mux
```

### 5.1 変換（cuda_kernels/encode_rows.cuh。デコード側の decode_rows.cuh と対）

- 1 ブロック = 1 タイルの Y 2 行 ＋ UV 1 行、1 スレッド = 横 2 画素（テクスチャの 2×2 を読み、Y を 4 つと、その平均から U / V）。
  起動は grid = (タイルの高さ / 2, タイル数)。タイル数・8bit / 10bit によらず 1 回。
- タイルごとに書き方を切り替える（`NV12Tiles::packed`）。普段は NV12 / P010 の並び（P010 は `<<6`）。圧縮転送のタイルは
  XferCodec の詰めた並びへ値をそのまま（差分ありなら `xfer_fwd` と同じジグザグの差分）書く。左隣の値はワープ内シャッフル・
  共有メモリ・区間の繰り越しで受け取る。
- 色の計算は `encode_8bit.cu`（`luma_8bit` / `chroma_8bit`）と `encode_10bit.cu`（`nv12_luma_255` / `p010_luma` など）だけ。
- 4:2:2 / 4:4:4 は `convertWide`（色差も 2 行ずつ書く。4:2:2 は横 2 画素の平均、4:4:4 は平均なし）。4:2:0 と 1 本にまとめない: 使うレジスタが増えて 4:2:0 が遅くなりうる。
  カーネルは `ENCODE_ROWS_KERNELS` で 3 形式まとめて作り、`cuda_imageprocess.cpp` の `CHROMA_KERNEL_PICK` が `NV12Tiles::chroma` で選ぶ。
- 行の先頭が 2 要素の境界に無いときは 1 要素ずつ書く。UV の行は確保した要素数を超えて書かない。

## 6. タイルの行き先（パターン）

| パターン | タイルの GPU | 変換の書き込み先 | 転送 | ready を記録するストリーム |
|---|---|---|---|---|
| 1 GPU・1 タイル / 1 GPU・マルチタイル | 表示用 | NVENC の入力フレーム | なし | `st`（表示用 GPU） |
| マルチ GPU・表示用 GPU のタイル | 表示用 | NVENC の入力フレーム | なし | `st` |
| マルチ GPU・別 GPU・圧縮なし | 別 | 中継 `FrameSlot::d`（表示用 GPU） | 2 段コピー（`transfer_remote`） | `rst`（別 GPU） |
| マルチ GPU・別 GPU・圧縮あり | 別 | XferCodec の詰めた並び（表示用 GPU） | 圧縮転送（`transfer_remote`） | `rst` |
| 準備に失敗（primary_ctx で開けない等） | 別 | 中継 `FrameSlot::d` | デバイス間コピー（`transfer_peer`。遅い） | `st` |

- タイルの割り振り: GPU ごとの重み（`GPUInfo::tile_weight`、0〜10）の比で按分（`updateTileAllocation`）。`tile_gpu_map` は
  表示用 GPU のタイルが先頭。今の設定で使えない GPU（AV1 非対応、選んだ色差に非対応）は外す（`gpuBlock` / `applyGpuRestriction`）。
  表示用の GPU が選んだ色差に対応せず、使える GPU の重みが全部 0 のときは、使える先頭の GPU に任せる（`encodeWeights`。設定の重みは変えない）。デコードの重み（`decode_weight`）とは別。

### 6.1 別 GPU への転送（save_encode::transfer_remote）

```mermaid
flowchart LR
    subgraph P[表示用 GPU]
        CV[変換 encode_rows_*]
        RL[中継 FrameSlot::d]
        TG[詰めた並び<br/>差分込み]
    end
    subgraph M[メインメモリ]
        H[stage 枠 s<br/>ページ固定]
        HC[圧縮データ 枠 s<br/>マップ済み]
    end
    subgraph R[別 GPU]
        AF[NVENC の入力フレーム]
    end
    CV -->|圧縮なし| RL
    CV -->|圧縮あり| TG
    RL -->|st: D2H| H
    TG -->|組のストリーム:<br/>compressPacked| HC
    H -->|rst: H2D| AF
    HC -->|rst: decompress<br/>取り込み・展開・差分戻し| AF
```

- 別 GPU のエンコーダは `primary_ctx=1` で開く（Runtime API と同じコンテキストにして、こちらのストリームから AVFrame へ書くため）。
- メインメモリの枠は 3 つ（`kXferStage`）をフレームごとに順に使う。PCIe は上り下りが独立なので、表示用 GPU の書き出しと
  別 GPU の読み込みは重なる。
- 同期の条件（壊さないため）

  | 再利用するもの | 待つもの |
  |---|---|
  | メインメモリの枠 s | 前回の読み込み完了 `h2d_ev[s]`（別 GPU） |
  | XferCodec の組（2 組を交互） | 変換の前に `nextTight` の `reuseDone`（組の前回の圧縮完了） |
  | 中継 `FrameSlot::d`、NVENC の入力フレーム | `wait_slot_free`（NVENC が参照を離すまで） |
  | ワーカーが NVENC へ渡す | `fs.ready`（別 GPU の `rst` の最後） |

- 圧縮の準備に失敗した GPU は圧縮なしで送る（進捗の所に出す。`xferUncompressed`）。
- 圧縮するタイルは中継を確保しない。圧縮の設定は `xfer_codec` / `xfer_delta`（既定 ANS・差分あり。選択肢はデコード設定と共用）。
- 120 フレームごとにログ（`[save_encode] 圧縮転送 …`: 圧縮 / 送出 / 展開の ms（タイルの最大）、圧縮率）。

## 7. NVENC とリング

- `hw_frames_ctx`（`AV_PIX_FMT_CUDA`、sw_format は `encodePixFmt()`）から `encodeRingSize` 枚を確保してリングにする。
- **不変条件 `encodeRingSize > nvenc_surfaces_`**（崩れるとデッドロック）。B フレームがあると NVENC は入力を抱えたまま出力しないので、
  こちらのリングが NVENC の入力プールより大きくなければ、NVENC が出力を始める前にこちらが空き待ちで止まる。
  - `b_frames_` = min(設定, 7, コーデックの上限 H.264 4 / HEVC 5 / AV1 7)
  - `async_depth_` = B フレームあり 1 / なし 4、`nvenc_surfaces_ = nvenc_surface_estimate()`、`encodeRingSize = encode_ring_size()`
    （式は `__global__.h`。設定画面の VRAM 見積もりと共用）
- slot の空きは「ワーカーが送り終えた（`submitted_to_worker`）」と「AVFrame の参照カウント」で判定する（出力順に依存しない）。
- ワーカー（`encoder_loop`）: ジョブを取る → `cudaEventSynchronize(fs.ready)` → `avcodec_send_frame`（EAGAIN ならパケットを回収して再試行）
  → パケットを `av_interleaved_write_frame`（1 ファイル構成ではロックを共有）。Windows ではスレッド優先度と MMCSS を固定
  （前面のウィンドウが変わると fps が落ちるため）。
- レート制御は `rc` を必ず明示（CBR / VBR / CQ / CQP）。ビットレートの設定値は常に「1 ストリームあたり」。
- エンコーダが GPU のフレーム（`AV_CODEC_HW_CONFIG_METHOD_HW_FRAMES_CTX`）を受け取れなければ開始時に例外（`initialized_ffmpeg_codec_context`）。
- 表示用 GPU のタイルかどうかは `VideoEncoder::dev == g_openglDeviceID` で見る（`tile_gpu_map` は開始時にだけ読む）。

## 8. 音声

- 入力は `decode_thread::get_decode_audio`（エンコード中だけ `Frame.audio_pcm` を作る）。`save_encode::encode` がキューに積み、
  音声スレッド（`audio_loop`）が FIFO でコーデックのフレーム長にそろえてエンコードする。
- 頭は書き出す最初のコマの時刻にそろえる（`finish_seek_audio` / `push_encode_audio`）。開始位置へのシーク中に読んだ音声を時刻付きで控え、
  それより前は捨て、音声が後から始まる素材は無音で埋める。範囲の終わりがファイルの途中なら、終わりより後も捨てる。
  以前（〜2027-01-01）は、1 本の動画ではシーク中の音声を全部捨てて頭が欠け（ProRes の MOV で約 0.5 秒、音が先に鳴る）、タイル分割ではキーフレームからの音声を全部入れていた。
- AAC / FLAC / PCM（16 / 24 / 32bit float）。コンテナに入らない組み合わせは UI が出さない（MOV に FLAC は AAC に落とす）。ゲインは float のうちに掛ける。
- 音声を含めない設定、または素材に音声が無いときは音声ストリーム自体を作らない。
- 音声エンコーダ（`audio_enc_ctx` / `audio_fifo` / `swr_enc`）を触るのは音声スレッドだけ（ロックは要らない。書き込みの `muxMutex` は映像と共有）。
- 終わり（範囲の終端・キャンセル）: 音声スレッドは終わりの合図の後も待ち行列が空になるまでエンコードしてから、変換器（swr）に残った分 → FIFO の残り（無音で埋める）→ 吐き切りの順に書く（`audio_flush`）。
  以前（〜2026-12-15）は `while (audioRunning)` で、合図の時点で残っていた音声（止める直前の数コマ分）を捨てていた。swr の残り（44.1 → 48kHz などで数 ms）も書いていなかった。

## 9. 設定（ini `Encodesetting/*`）

| 項目 | キー |
|---|---|
| 保存先・自動で足した目印・コンテナ・別ファイル | `encode_path` / `name_mark` / `container` / `separate_files` |
| コーデック・色差・プロファイル（深さ）・ディザ | `codec` / `chroma`（420 / 422 / 444） / `output_depth` / `dither` |
| プリセット・チューニング・B フレーム・GOP | `preset` / `tune` / `b_frames` / `gop_size` |
| レート制御・ビットレート | `rc_mode` / `pass_mode` / `target_bit_rate` / `max_bit_rate` / `cq` / `bitrate_basis` |
| タイル分割・分割エンコード | `encode_tile` / `split_encode_mode` |
| 音声 | `audio_enable` / `audio_codec` / `audio_bitrate` / `audio_gain_db` |
| 別 GPU への転送の圧縮 | `xfer_codec`（`none` / `ans` / `bitcomp` / `cascaded`、既定 `ans`）/ `xfer_delta`（既定 true） |

GPU ごとの重みは ini の GPU グループ（`tile_weight`）。

## 10. 実測（RTX 5000 Ada ×4、Gen4 x16、16K 8bit、転送を消した上限は 120fps）

| 別 GPU への転送 | fps |
|---|---|
| デバイスをまたぐ `cudaMemcpy2DAsync`（以前） | 64 |
| 2 段コピー（圧縮なし） | 85 |
| ANS・差分あり（変換と前処理が別 / 統合） | 113 / 113 |
| Bitcomp・差分あり（変換と前処理が別 / 統合） | 104 / 116 |

- 圧縮は表示用 GPU で行う。ANS は圧縮そのものが重く、前処理の統合が効かない。Bitcomp は圧縮が軽いので統合の効果がそのまま出た。
  既定は ANS（PCIe が細い構成でも安全）。
- 元の動画のタイルを別 GPU でデコードしているときは、読む側の転送の圧縮（`decode_xfer_codec`）でも速さが決まる
  （16K 10bit・3 枚で、なし 35.7fps → Bitcomp 82.9fps）。設定画面が知らせる（`sourceXferNote`）。4:2:2 / 4:4:4 の実測は `PLAN_CHROMA.md` 4。
- ANS で圧縮 0.9ms / 送出 0.84ms / 展開 1.05ms・圧縮率 7〜9。転送はネックではなく、残りは表示用 GPU の負荷。
- 10bit（P010）も圧縮転送を通して 10bit の段が残ることを確認済み（ramp10 系のテスト素材）。
- 奇数サイズ（1365×767 → 1364×766）で、右端の列・下端の行が除かれ、内側の色に漏れが無いことを確認済み。

**HDR（PQ）の 16K の書き出し（2026-12-26。RTX 5000 Ada ×4、`perf_pq_16k_2x2` を 10 回つないだ 1800 コマ → AV1 10bit、2×2、p1 / ull、CQP 19）**

| 補正 | 処理時間 | 平均 |
|---|---|---|
| オフ | 28.35 秒 | 63.5fps |
| 画像補正・色補正・トーンカーブをオン | 29.35 秒 | 61.3fps |

- 平均には、エンコーダを作る時間とファイルを閉じる時間（合わせて約 3 秒）が入る。同じ設定の 180 コマでは 33fps と出るので、速さは長い動画で測る。
  この表は、書き出しの変換が読みながら補正していたときのもの（今は YUV → RGB の変換と一緒）。
  今の形で測り直すと、オフ 29.10 秒（61.9fps）、明るさ 20・コントラスト 20・彩度 120 で 31.33 秒（57.4fps）。オフの変換は変えていないので、
  測るたびに 0.7 秒ほど揺れる。この後、掛け算を表にした（`IMG_PROCESS_CORE.md` 5.6）。
  続けて測ると、オフ 28.40 秒（63.4fps）、画像補正と色補正で 30.52 秒（59.0fps）。補正で増えるのは 1 コマ約 1.2ms で、表にしても書き出しの差は
  ほとんど縮まらなかった。準備の約 3 秒を除くと、補正ありで約 65fps。
  180 コマとの差から出した、書き出しだけの速さは約 70fps。
- 一番忙しい GPU は、3D（CUDA）も Video Encode も 90% 台（タスクマネージャー）。どちらも上限に近い。

**1 台で 16K の連番を 4 タイルに（2026-12-23。RTX 4080 SUPER 16GB、16384×12288 の PNG 8bit RGBA → HEVC 8bit 2×2、8192×6144 × 4、1 本 100Mbps）**

| プリセット | fps | NVENC | メモ |
|---|---|---|---|
| p1 | 17 | 69% | PNG の展開（CPU 93%）が上限。3648 枚で約 3 分 40 秒、GPU のメモリ 12.8GB |
| p4 | – | 張り付く | エンコーダが上限になる |

- できた動画の再生は 24fps（NVDEC 約 91%。1 台でこの大きさはほぼ上限。15360×8640 の 4 タイルなら計算上 37fps 前後。未確認）。
- 同じコマの画面（約 1/16 に縮めた表示）を連番と比べて、差の平均 約 0.5 段・99.8% の画素が 2 段以内・タイルの継ぎ目に段差なし。
