# CUDA Master VideoViewer 仕様・引き継ぎ

このアプリの全体像・作業の進め方・今の状態・今後の予定。**新しいセッションはこれを最初に読む**（GitHub 向けの紹介は 1 つ上の `README.md`）。

## 0. 新しいセッションの始め方

1. この文書を読む（1 = 何のアプリか、2 = どこに何があるか、3 = 作業の約束、7 = 今の状態、8 = 今後の予定）。
2. 触る所の資料だけを読む。全部読む必要はない:

   | 触る所 | 読む資料 | 主なコード |
   |---|---|---|
   | ファイルを開く・デコード・連番・EXR のレイヤー・マルチ GPU デコード | `DECODE_CORE.md` | `src/videoprocess/`、`src/qmlui/player/playercontroller_open.cpp`、`cuda_kernels/decode_*` |
   | いつ・どのコマを画面に出すか、カクつき・fps | `RENDER_CORE.md` | `src/qmlui/player/playercontroller_present.cpp`、`src/qmlui/engine/videoengine_present.cpp`・`_ring.cpp`、`src/qmlui/present/` |
   | 画像処理・表示ツール・拡大・回転・画像保存 | `IMG_PROCESS_CORE.md` | `src/qmlui/engine/`、`src/imageprocess/`、`cuda_kernels/proc_filters.*`・`display_view.*` |
   | 動画の書き出し | `ENCODE_CORE.md` | `src/videoprocess/encode/`、`src/qmlui/settings/encodecontroller.*` |
   | 画面・操作・設定 | `QML_UI_CORE.md` | `qml/`、`src/qmlui/player/` |
   | 4:2:2 / 4:4:4 の書き出しとタイル再生（完了。実測あり） | `PLAN_CHROMA.md` | `cuda_kernels/chroma_format.h`、`encode_rows.cuh`・`decode_rows.cuh` |
   | HDR の動画（読み方・制限・今後）、HDR モニターへの出力 | `PLAN_HDR.md`、出力と検証は `RENDER_CORE.md` 1.5 | `cuda_kernels/hdr_color.h`、`src/qmlui/present/` |
   | 32K の計画と計測 | `PLAN_32K.md` | – |

   `RENDER_CORE.md`・`DECODE_CORE.md` は長い。各資料の「ファイル」の表と目次（`#` の行）で当たりを付けて、要る節だけ読む。
3. 3 節の手順で PC のファイルを取り込み、直して、確かめて、書き戻す。

## 1. 何のアプリか

8K / 16K / 32K のタイル分割動画と、連番・1 枚の画像を、デコードから画像処理・表示・書き出しまで GPU の中で済ませるビューア・エンコーダ。
Windows 専用・NVIDIA の GPU 専用（Turing 以降。マルチ GPU 対応）。主な使い道は次の 2 つ。

- 高解像度の動画・CG の連番を、縮小コピーを作らずにそのまま滑らかに見る
- 16K の連番などを読み、タイル分割の動画（2×2・4×2・4×4）に変換して、NVDEC で滑らかに再生できるようにする

**処理の流れ**: ファイル → NVDEC / gpuimg / CPU（FFmpeg）→ CUDA で RGBA8 / RGBA16（全解像度）→ 画像処理 → 画面に映る範囲だけを縮小・表示ツール
→ D3D11 のテクスチャ → Qt Quick → 自前の DXGI スワップチェーン。書き出しは画像処理の後の全解像度 → NVENC。GPU の外へは出さない。

### できること

| 分野 | 内容 |
|---|---|
| 再生 | 逆再生・コマ送り・ジャンプ・範囲の繰り返し・速度 0.25〜4 倍・高精度シーク・音声 |
| 連番・画像 | 1 枚選ぶと同じ並びを連番として開く / 1 枚の画像・動画は、同じフォルダの前後へ移動。透明度（市松・黒・白の背景）、EXR のレイヤーの切り替え（深度・法線なども） |
| 表示 | 拡大・パン（1 画素が 32px まで）、回転・反転（ファイルの向きを自動で反映）、VR（360° / 180°・魚眼・キューブマップ・EAC）の見回しと立体の片目表示、全画面、動画情報・ヒストグラム・波形モニター・性能 HUD |
| HDR | PQ / HLG の動画を HDR モニターへ（モニターに合わせる・そのまま・SDR で表示）。書き出しは HDR のままか SDR。8bit の PQ / HLG、Dolby Vision プロファイル 5 も。画像処理は SDR と同じものがかかる |
| 画像処理 | 画像補正・色補正・トーンカーブ・ぼかし / シャープ・輪郭 / ピーキング・平均化（書き出しと画像保存に入る） |
| 表示ツール | 比較・チャンネル・タイル境界・スポイト・ゼブラ（画面だけ） |
| 画像保存 | PNG・TIFF（8 / 16bit、透明も）・JPEG・BMP |
| 書き出し | H.264 / HEVC / AV1、8 / 10bit、最大 16 タイル、マルチ GPU、音声 |

### 上限

| もの | 上限 | 理由 |
|---|---|---|
| 画像・動画の大きさ | 32768×32768 | タイル 4×4、全解像度の面 2×2（`split_image.h`） |
| タイル 1 本 | 8192×8192（H.264 は 4096×4096） | NVDEC / NVENC |
| CPU（FFmpeg）で読む画像 | 約 2.6 億画素（16384×12288 は可） | FFmpeg の制限 |
| VRAM | 足りなければ開かない・処理を切る | `src/main/vrampolicy.h` |

### 開ける動画・画像と、書き出せる動画

開けるかは拡張子ではなく映像の中身で決める（`PlayerController::probeSource`。詳しくは `DECODE_CORE.md` 3.1・4.1）。
入れ物（コンテナ）は FFmpeg が読めるものなら何でもよい。確認用の素材は `tools/test_data/` の bat で作る（連番・1 枚の画像・動画。開いたときの結果の表は同じ場所の `README.md`）。

| 経路（動画情報の Decode Mode） | 条件 | GPU への渡し方 |
|---|---|---|
| `NVDEC` | H.264: 4:2:0・8bit・4096×4096 以下 / HEVC・AV1・VP9: 4:2:0・10bit まで・8192×8192 以下。映像 1 本なら、GPU が扱えるときは H.264 / HEVC の 4:4:4・4:2:2・12bit なども（下の表） | NVDEC の出力の面のまま → CUDA で RGBA8 / RGBA16 |
| `NVDEC Tiled ×N (列×行)` | 映像 2 / 4 / 8 / 16 本（2×1 / 2×2 / 4×2 / 4×4）で、1 本ずつが上の条件。複数 GPU に割り振る | 同上 |
| `CPU (FFmpeg)` | 映像 1 本で NVDEC に入らないもの。FFmpeg にデコーダのあるコーデックは全部（AV1 は libdav1d） | プレーンのまま上げて CUDA で RGBA8 / RGBA16（画素形式の表で読む） |
| `CPU (FFmpeg) + swscale (… → …)` | 上のうち直接読めない画素形式（パレット・1bit・ベイヤー・XYZ・ビッグエンディアンの 5〜6bit の RGB） | swscale で並べ替えてから同じ変換 |
| `Image Sequence (GPU: gpuimg)` | 番号の付いた画像の並び（2 枚以上）のうち、PNG（8 / 16bit。展開は CPU）・JPEG（グレー / YCbCr）・TIFF（非圧縮 / LZW / Deflate / PackBits、8 / 16bit・浮動小数）・EXR（NONE / ZIPS / ZIP / PIZ / DWAA / DWAB。マルチレイヤー・マルチパートも。レイヤーは操作パネルで切り替え）・DPX（8〜16bit の RGB / RGBA / 輝度） | gpuimg が GPU でデコードしたものをそのまま CUDA で RGBA8 / RGBA16 |
| `Image Sequence (CPU)` | 上に入らない作り（パレットの PNG・CMYK・B44 / PXR24 / タイル形式の EXR など）と、BMP・TGA・WebP・JPEG 2000・JPEG XL・QOI・HDR など | CPU と同じ |
| `Still Image (GPU: gpuimg)` / `Still Image (CPU)` | 画像を 1 枚だけ開いたとき（番号が無い、同じ並びが 1 枚だけ、番号がまばら、「この 1 枚」を選んだ）。条件は連番と同じ。再生はしない | 連番と同じ |

画像の条件の詳しい表・連番と 1 枚の分け方・実測は `DECODE_CORE.md` 4.6。

主なコーデックの行き先:

| コーデック | 行き先 |
|---|---|
| H.264 4:2:0 8bit（4096 以下） | NVDEC |
| H.264 10bit・4:2:2、4096 超 | RTX 50（Blackwell）は NVDEC、ほかは CPU |
| H.264 4:4:4 | CPU（扱える NVDEC が無い） |
| HEVC / AV1 / VP9 4:2:0 10bit まで（8192 以下） | NVDEC |
| HEVC 4:4:4・12bit | RTX 20 以降は NVDEC |
| HEVC 4:2:2 | RTX 50 は NVDEC、ほかは CPU |
| AV1 / VP9 4:4:4・12bit、インターレースの 4:2:2 など、8192 超（16K の 1 本など） | CPU |
| ProRes（422 / 4444）・DNxHD / DNxHR・MJPEG・FFV1・UT Video・v210・無圧縮（AVI / MOV / NUT）・MPEG-2・MPEG-4 Part 2 など | CPU |

CPU の経路の画素形式（FFmpeg の全画素形式のうち）:

- 直接読む 187 形式: YUV 8〜16bit（4:2:0 / 4:2:2 / 4:4:4 / 4:1:1 / 4:1:0 / 4:4:0。平面・NV12 / P010 などの半平面・UYVY / Y210 などの packed）、
  RGB 1〜16bit（packed・平面）、GRAY、浮動小数（half / float。リニアとして sRGB に直す）
- swscale で並べ替える 23 形式、読めない 4 形式（`uyyvyy411`・`bgr4`・`rgb4`・`xv30be`）
- 8bit 以下は RGBA8、9bit 以上と浮動小数は RGBA16 で処理する。アルファは画像（連番・1 枚）だけ読み、背景（市松模様・黒・白）と重ねる。動画は読まない（表示は不透明）
- YUV → RGB の行列とレンジは素材の情報から（無ければ大きさで推定。動画情報の Bit Depth の行に出る）

開けないもの: タイル分割で上の NVDEC の条件に入らないもの、途中で画素形式・大きさが変わる動画・連番、映像の入っていないファイル、HEIC の写真（小さな画像に分けて持つもの）、カメラの RAW。

動画・写真に書かれた向き（スマホの縦の動画など）は自動で直す。手で回転・反転もできる（操作パネル、R / Shift+R / H / V）。画像保存は見えている向き、動画の書き出しは回す印を付ける。

書き出し（NVENC。`ENCODE_CORE.md`）: H.264 / HEVC / AV1、入れ物は MP4 / MKV / MOV（AV1 は MOV に入れない）、8bit / 10bit、
音声は AAC / FLAC / PCM（MP4 に PCM・MOV に FLAC は入れない）。タイル分割で書き出したファイルはこのアプリの NVDEC 経路でそのまま開ける。

## 2. どこに何があるか

```
cuda_interop/                 git のルート
  project/
    cuda_interop.pro          qmake。ソース・カーネル・外部ライブラリ・DLL のコピーを全部ここで決める
    README.md                 GitHub 向けの紹介
    qml.qrc / qml/            画面。MainView.qml・Theme.qml、panels/（パネル・ダイアログ）、params/（処理の項目）、controls/（部品）、qmldir（部品の一覧）
    cuda_kernels/             CUDA カーネル（.cu）と、CPU 側とも共用するヘッダ（.h / .cuh）
    src/
      main/                   起動、共有の設定と受け渡しの型（__global__.h）、ログ・診断の土台
      qmlui/                  qmlapp（起動）・mediaprobe（プロパティ）
        player/               QML の窓口 PlayerController（1 クラスを役割ごとに 9 ファイル）
        engine/               変換・処理・表示用の絵（VideoEngine を 5 ファイル）、VideoItem
        present/              画面に出す（窓・スワップチェーン・vblank）
        hmd/                  HMD に出す（OpenXR）と、HMD の中の操作パネル・ファイル一覧
        settings/             書き出し・デコード・画像保存・フィルタの設定
        diag/                 性能 HUD・診断
      videoprocess/           decode_thread（再生の土台）・audio_decode
        nvgpu/                NVDEC（nvgpudecode を 4 ファイル）、割り振り、対応の判定
        cpu/                  FFmpeg の CPU デコード
        seq/                  連番・1 枚の画像
        encode/               書き出し（save_encode を 4 ファイル）
        common/               GPU 間の圧縮転送
      imageprocess/           カーネルの起動口、全解像度の画像の入れ物
      info/                   GPU の使用率、ini の読み書き
    docs/                     この資料
    tools/                    test_data（素材を作る bat と、開いたときの正しい結果の表）、pixfmt・broken_tail（照合・壊れた動画）、dev_check（Linux での確認）、*_proto（本体に入れる前の試作）
    3rdparty/                 外部ライブラリ（git には入れない）
  build/                      ビルドの出力（git には入れない）
```

ファイル名が `<クラス>_<役割>.cpp` のものは、1 つのクラスの中身を分けただけ（宣言は `<クラス>.h` に 1 つ）。先頭の 1 行に何の役割か書いてある。

資料のうち、人が読むのは `manual.html`（利用者向けの操作）と `engineer_manual.html`（開発者向けの図入りの概要）。ほかの `.md` は作業するための詳しい記録。
`CHECK_D3D11.md` は D3D11 化の確認の記録（2026-12-08 に済み）。

### gpuimg（別のライブラリ）

画像のデコード・エンコードを GPU でするのは、作者の自作ライブラリ **gpuimg**（別のフォルダ・別の git。PC の「ドキュメント」の下の `gpuimg`）。
アプリはビルド済みのもの（`3rdparty/gpuimg` の include / lib / bin）を使う。今は 0.9（デコードと EXR のレイヤーの API が要る）。
直したら、gpuimg をビルド → テスト → `3rdparty/gpuimg` へインストール → アプリをビルドし、exe の横の `gpuimg.dll` が新しくなったか確かめる:

```
cmake -S . -B build
cmake --build build --config Release --clean-first --parallel
ctest --test-dir build -C Release
cmake --install build --config Release --prefix <project>/3rdparty/gpuimg
```

中の作りは gpuimg の `README.md` と `docs/DECODE.md`。gpuimg のソースは LF、このアプリは CRLF。

## 3. 作業の約束

- **原因を突き止めて直す。** 症状を隠す対処（待ち時間を足す・値を丸めて見えなくする など）はしない。
- **どの環境でも同じ動きにする。** 環境で経路を切り替えるのは、理由がはっきりしている場合だけ。
- **直す前に測る。** ログ・CSV・HUD・スクショの画素で原因を確かめてから直す。一時的なログは、原因が分かったら消して資料に残す。
- **読みやすいコードにする。** 1 ファイルに詰め込まず、役割ごとに分ける。コメントは短く、理由・経緯・実測は資料に書く。
- **資料は「今の作り」を先に、「以前の作りと、なぜ変えたか」を後に**書く。作りを変えたら、同じ作業の中で資料も直す。
- 新しい機能を足す前に、使う人の要望と手間を短く示して、進めてよいか聞く。大きい作業は「整理 → 確認 → コミット → 次」と区切る。
- やりとりは日本語で短く。専門用語より、何が起きて何をすればよいかを先に書く。

### ファイルの書き換え方（Claude）

PC 側でビルドと実行をする。Claude はビルドできないので、手元で確かめられることを確かめてから渡し、結果を教えてもらう。

1. PC 側のファイルを取り込み、手元の写し（git）と同じか比べる。違えば PC 側が正しい。
2. 直す。PC 側のソースは **UTF-8・CRLF**（`tools/test_data/make_data.py` など `.py` は LF。元の改行のまま書く）。
3. 下の「手元で確かめる」をする。
4. 取り込んだときの更新時刻を付けて書き戻す（その後に PC 側で編集されていたら書き込まれない）。
5. 手元の git にコミットする。**PC 側の git のコミットは本人がする**（コミットメッセージの案を渡す）。Claude は PC のファイルを消せないので、消すものは `del` のコマンドを渡す。

ビルドのお願いに必ず書くこと: qmake のやり直しが要るか（ファイルを足した・消した・`.pro` / `.qrc` を変えたとき）、DLL の差し替えが要るか、見てほしい所と正しい結果。

### 手元で確かめる（Linux。GPU も Qt 6.8 も無い環境）

- **文法**: `tools/dev_check/check_syntax.sh`（g++ と Qt 6 のヘッダ、CUDA のヘッダ）。Windows の API を使うファイルは見られない（一覧はスクリプトの中）。
- **GPU の計算**: カーネルの本体を CPU で動かし、別の道筋の結果と比べる（例 `tools/dev_check/view_turn_test.sh`: 回転しながら描いた絵 ＝ 先に回した画像を描いた絵）。
- **中身を変えない整理**（ファイルを分ける・移す）: 前後で、空行と include を除いた全部の行と、`nm` の関数の一覧が同じことを確かめる。
- **QML**: `player` などを偽物にして、PySide6 か小さな C++ で描いて見る（`QT_QPA_PLATFORM=offscreen`）。
- **ファイルの読み書き**: `tools/test_data/make_data.py` で素材を作り、別のソフト（FFmpeg・Pillow・OpenEXR）の結果と比べる。
- GPU での実行・MSVC でのビルド・速さは、PC でしか分からない。

## 4. 開発環境

| もの | 版・置き場 |
|---|---|
| Windows | 10 / 11（64bit） |
| Qt | 6.8 以降（6.8.3・6.10.3 で使っている）、MSVC 2022 64bit。`rhi/qrhi.h` を使うので 6.6 より前は不可 |
| CUDA Toolkit | 13.0。`3rdparty/NVIDIAGPUComputingToolkit/CUDA/v13.0`。nvcc の対象は sm_75 / 86 / 89 / 90 / 120（Turing 以降） |
| FFmpeg | 9.1（avcodec-63。自前でビルドした LGPL v2.1 以降の共有ライブラリ版）。`3rdparty/ffmpeg`。外部の部品は libdav1d・libjxl・zlib・NVENC / NVDEC だけ（ビルドの手順とソースは `source/`、部品のライセンスは `licenses/`）。x264 / x265 などは入っていないので、素材を作る `tools/test_data`・`tools/test_hdr` は環境変数 `FFMPEG` で GPL 版を指す（前の版を `3rdparty/ffmpeg_gpl_20250520` に残してある） |
| nvCOMP | 6.0。`3rdparty/nvcomp`（マルチ GPU の圧縮転送） |
| NVAPI | `3rdparty/nvapi`（ドライバの設定の読み書き） |
| gpuimg | 0.9。`3rdparty/gpuimg`（2 節） |

- ファイルを足す・消すときは `cuda_interop.pro`（QML は `qml.qrc`・`qml/qmldir` も）に登録して、**qmake をやり直して**からビルドする。
- 要る DLL はビルドの後に exe の横へコピーされる（`.pro` の `DEPLOY_DLLS`）。`cuda_kernels/` の `.h` / `.cuh` を変えると全カーネルを作り直す。
- 使っている PC: RTX 5000 Ada × 4、RTX 5090、RTX 4080 SUPER、RTX 2070 など。資料の実測は、どの GPU で測ったかを添えてある。

## 5. 環境変数（診断・比較用）

| 変数 | 効果 |
|---|---|
| `RENDER_DEBUG=1` | 描画まわりの詳しいログと CSV（`RENDER_CORE.md` 9） |
| `CUDA_VIEWER_LOG_FILE=<パス>` | ログをファイルへ（CSV も同じフォルダへ） |
| `CUDA_VIEWER_PACING=0` / `_DECODE_CAP=0` / `_DECODE_SKIP=0` / `_DECODE_AHEAD=n` | 表示のペース / デコードの上限 / 出ないコマを捨てる / 先行の枚数（`RENDER_CORE.md` 9） |
| `CUDA_VIEWER_DISPLAY_PRIO=0` / `_DISPLAY_BITS=8` | 変換のストリームの優先度を既定に / 画面を 8bit に |
| `CUDA_VIEWER_FRAMES=d3duav` / `cuda` | 全解像度の画像の置き場（`IMG_PROCESS_CORE.md` 3.2） |
| `CUDA_VIEWER_VIEW_TAPS=1..4` | 縮小表示の読みの数（`IMG_PROCESS_CORE.md` 8） |
| `CUDA_VIEWER_HDR_GRADE=pq / log` | HDR 素材の補正の目盛りを替える（比べる用。`IMG_PROCESS_CORE.md` 5.5） |
| `CUDA_VIEWER_PROC=fast` | HDR 素材の補正を、全画素ではなく表示で読む分だけにかける（比べる用。`IMG_PROCESS_CORE.md` 5.6） |
| `CUDA_VIEWER_HDR=0` | PQ / HLG を HDR として扱わない（`PLAN_HDR.md` 4） |
| `CUDA_VIEWER_NVDEC_EXT=0` | 4:4:4・4:2:2 などを NVDEC で試さない（`DECODE_CORE.md` 3.1） |
| `CUDA_VIEWER_SEQ_GPU=0` / `_SEQ_SPLIT=0` / `_SEQ_GPU_WORKERS=n` | 連番: gpuimg を使わない / PNG を 1 段で / 作業スレッドの上限（`DECODE_CORE.md` 4.6.9） |

## 6. 気を付けること（前に踏んだもの）

- **名前**: 表示用 GPU（メインのモニターの GPU）を表す `g_openglDeviceID` と `GPUInfo::openglEnable`（ini のキーも同じ）は GL の頃の名前のまま（ini の互換）。
- **GUI スレッドを待たせない。** 重い確保・解放は別スレッド、合図は Queued。`cudaStreamSynchronize` を GUI で呼ばない。
- **コマ置き場の使い回し**は、GUI が読み終えた印を GPU の上で待ってから（`DECODE_CORE.md` 4.6.6・8.7）。減らすと絵が割れる。
- **カーネルの引数の配列を実行時の番号で引かない**（nvcc 13 の本番のカーネルだけ値を読み違えた。`DECODE_CORE.md` 4.1）。
- **先読みの余白**: 4 バイト単位で読む GPU の処理には、末尾に余白を持たせて確保する（gpuimg の TIFF 書き出しで、2MB の倍数のときだけ落ちた）。
- **primary_ctx の失敗**: `[nvdec] primary_ctx 失敗: -129` は今は毎回出る既知のログで、2 つ目のやり方でつながっている（`CHECK_D3D11.md` の注）。
- 表示用 GPU は PCIe x16 のスロットに挿す（x4 だと CPU で読む 8K の連番が転送で頭打ち）。
- 画面を直したとき、映像の上に `Canvas` を重ねない（GUI スレッドで動いて、カクつく。`QML_UI_CORE.md` 8）。

## 7. 今の状態（2027-01-02）

動くもの（1 節）はすべて PC で確かめてある。予定していた機能は大体そろった。残りの候補は 8 節。

| 日付 | したこと | 詳しくは |
|---|---|---|
| 01-02 | HMD:「HMD に表示」を次の起動でも覚える、`--hmd`（Steam の VR の一覧から起動できる）、動画が無いときは一覧から始める | `RENDER_CORE.md` 10.6 |
| 01-01 | 書き出しの音声の頭と終わりを映像にそろえる | `ENCODE_CORE.md` 8 |
| 01-01 | FFmpeg を自前でビルドした LGPL 版（9.1）に替える | 4 節 |
| 01-01 | VRAM 不足の警告: HMD の中にも出す、数字を HUD と同じ 1024 刻みに、直し方の案内を構成に合わせる | `DECODE_CORE.md` 3.8、`ENCODE_CORE.md` 3、`RENDER_CORE.md` 10 |
| 01-01 | 4:2:2 / 4:4:4 の書き出し（HEVC）とタイル分割の再生。複数 GPU・圧縮転送にも対応。16K 4:4:4 10bit を 5090 ＋ 5000 Ada 2 枚で 60fps 以上（実機） | `PLAN_CHROMA.md` |
| 12-29 | SDR 素材の HDR 化（明るい所を伸ばす・縞をならす）。16K 60fps まで実機で確認 | `RENDER_CORE.md` 1.10 |
| 12-28 | VR（360° / 180°・魚眼・キューブマップ・EAC）と立体の 2D 表示、MV-HEVC（空間ビデオ）の片目。MV-HEVC（素材待ち）のほかは実機で確認済み | `IMG_PROCESS_CORE.md` 8.2、`DECODE_CORE.md` 4.2 |
| 12-28 | 波形モニター（CUDA。輝度・RGB・パレード、SDR は %、HDR は nit）。16K60 の SDR・Log ＋ LUT で 60fps（Log ＋ LUT でヒストグラムも出すとぎりぎり） | `IMG_PROCESS_CORE.md` 9.2 |
| 12-27 | Log 素材（S-Log3）: 露出、`.cube` の LUT、Log のままの書き出し。16K 60fps まで実機で確認（12-28） | `PLAN_HDR.md` 8 |
| 12-27 | HDR 対応の仕上げ: Dolby Vision プロファイル 5、8bit の PQ / HLG（どちらも作ったサンプルを実機で確認）、重複した処理の整理、説明書の HDR の章 | `PLAN_HDR.md` 3・5・6 |
| 12-27 | 「モニター」タブ: 場面ごとの明るさ、縮め方（BT.2390 / Spline）、はみ出す色、モニターの最大の手動、画面のガンマ、素材の種類・色の範囲、広い色の SDR、Dolby Vision の知らせ。実機で確認 | `RENDER_CORE.md` 1.5〜1.9、`PLAN_HDR.md` 2 |
| 12-26 | 再生中のフィルタを「品質重視 / 速さ重視」で切り替え。間に合わないときの知らせ。補正とフィルタを全部入れて 16K HDR 60fps（実機） | `IMG_PROCESS_CORE.md` 5.7 |
| 12-26 | HDR 素材のぼかし・シャープ・輪郭・平均化（流れは SDR と同じ。補正の目盛りの上で計算）。実機で確認 | `IMG_PROCESS_CORE.md` 5.5 |
| 12-26 | 補正を YUV → RGB の変換とまとめる（SDR / HDR、再生・書き出し共通。式は変えない）。再生の速さと書き出しの色は実機で確認 | `IMG_PROCESS_CORE.md` 5.6 |
| 12-26 | HDR 素材の補正（画像補正・色補正・トーンカーブ）。補正を ON にして 16K 60fps（実機） | `IMG_PROCESS_CORE.md` 5.5・5.6 |
| 12-26 | HDR のままの書き出し（PQ / HLG、HEVC・AV1 の 10bit）、素材の原色を読む。実機で確認 | `ENCODE_CORE.md` 4.1.1 |
| 12-25 | HDR モニターへの出力（3 つの表示モード）。実機で確認、16K 60fps でも SDR と同じ速さ | `RENDER_CORE.md` 1.5 |
| 12-24 | HDR の動画（PQ / HLG）を RGBA16F で読み、SDR に圧縮して表示・保存・書き出し | `PLAN_HDR.md` |
| 12-24 | 大きいファイルを役割ごとに分けた（playercontroller・videoengine・nvgpudecode・save_encode）。資料を整理 | 2 節 |
| 12-24 | 回転・反転。ファイルに書かれた向きを自動で反映、画像保存は見えている向き、書き出しは印を付ける | `IMG_PROCESS_CORE.md` 8.1、`ENCODE_CORE.md` 4 |
| 12-24 | EXR のレイヤー（Blender のマルチレイヤー・マルチパート・深度や法線の表示） | `DECODE_CORE.md` 4.6.12 |
| 12-24 | 4:4:4・4:2:2・12bit などを、GPU に聞いて NVDEC で開く | `DECODE_CORE.md` 3.1 |
| 12-23 | 透明度のある画像、前後の画像への移動、窓の使い回し | `DECODE_CORE.md` 4.1・4.6、`engineer_manual.html` 9 |
| 12-20 | 連番・1 枚の画像を GPU で（gpuimg） | `DECODE_CORE.md` 4.6 |
| 12-17 | CPU デコードの画素形式を 187 種に | `DECODE_CORE.md` 4.1 |
| 12-15 | 拡張子ではなく中身でデコーダを選ぶ、色の行列とレンジ、終端の壊れた素材 | `DECODE_CORE.md` 3.1・5.4 |
| 12-12 | VRAM が足りないときに固まる前に止める、32K の確認 | `DECODE_CORE.md` 3.8 |
| 12-10 | Widgets 版を削除して QML だけに | `QML_UI_CORE.md` |
| 12-09 | タイル 16 本・32K の置き場 | `PLAN_32K.md` |
| 12-08 | 表示を GL から D3D11 へ | `RENDER_CORE.md`、`CHECK_D3D11.md` |

**未対応**: HEIC など 8 節のもの。

## 8. 今後の予定

2026-12-27 に決めた順番は、素材待ちを除いて済んだ: Log ＋ LUT（済み）→ 波形モニター（CUDA。済み）→ VR 素材の 2D 表示（済み。MV-HEVC と HDR の VR 素材は、素材があれば確かめる）→ RTX Video SDK（試した。超解像は差が小さく見送り、AI HDR の代わりに自前の HDR 化を入れた: `tools/rtx_video_proto`）→ HMD（済み。PICO 4 Ultra で確認。操作パネルとファイル一覧も: `RENDER_CORE.md` 10）。
Log は、S-Log3 を確かめた後に V-Log・C-Log3・Apple Log を足す。ほかの候補:

| 候補 | 要る場面 | 手間の見込み |
|---|---|---|
| EXR の露出調整、深度の黒と白を手で決める | 1.0 を超える所・深度を細かく見たい | 小 |
| 連番に音声（WAV）を付ける、残り時間の表示、コマンドラインでの変換 | 連番 → タイル動画の変換を楽にする | 小〜中 |
| HEIC（iPhone の写真） | そのまま開きたい | 中（1 枚が小さな HEVC に分かれているのを NVDEC で読んで並べる） |
| 色のプロファイル（ICC）と広色域 | 広色域の写真・モニターで正確な色 | 中〜大 |
| EXR の HDR 表示 | HDR の画像を見る | `PLAN_HDR.md` 7 |
| カメラの RAW | 現像せずに見る | 大（LibRaw など） |
| 絵も回して書き出す | 回転の印を見ないソフトに渡す | 小〜中（印は Windows 標準・MPC-BE で効くので、今は要らない） |

細かい候補は各資料にもある（`QML_UI_CORE.md` 9、`DECODE_CORE.md` 4.6.11・8.13）。

### 見送っているもの

- **32K の画像処理を各 GPU に分ける**（`PLAN_32K.md` の 3-3 以降）: 今の画像処理では効果が小さい（2026-12-15）。
- **PNG を GPU で展開する**: 試したが、1 本の圧縮列は並列にしにくく、CPU（libdeflate）に勝てなかった。
- **全解像度を RGBA16F にそろえる**: 今の整数のままで足りる（2026-12-15）。HDR 対応でも、RGBA16F にするのは HDR 素材の入力だけにした（2026-12-24）。
- **primary_ctx の失敗のログの文言**: 実害は無い（6 節）。気になったら「失敗」と出さないように直す。

### 検討の記録

- **VRR の全画面で、120fps 固定ではなく描けたら出す**（2026-12-08 に検討）。
  - 今: VRR の間も 240Hz の格子（4.165ms）で拍を刻むので、1 コマに 4.4〜4.9ms かかる 16K 4 倍速は 2 拍ごと = 120fps になる。
  - ドライバの Fast Sync で試すと、全画面（G-SYNC）では約 230 枚/秒が間隔 4.2ms・ばらつき ±0.9ms で出た（動画の進み 237 コマ/秒の 96〜97%）。
    ただし Fast Sync はウィンドウで 1・2・3 vblank が混ざり（平均 150 枚/秒・±2.6ms）、等倍の再生でも vblank に揃えず、軽い動画では GPU が空回りするので常用はしない。
  - 案: VRR の間だけ、自分で刻む拍の周期を max(リフレッシュの上限, 1 コマに要る時間 × 余裕) にする（`VblankClock` に周期を渡す口、
    `PlayerController::presentEveryVblanks` で「何拍ごと」を上げる代わりに周期を伸ばす・縮める、`notePresentMiss` も周期側へ）。
    表示のペースの残り（理想の時刻・デコーダの間引き・遅れの数え方）は周期の値が変わるだけで今のまま使える。3 ファイル 100〜150 行の見込み。
  - 確かめる: 全画面 約 205〜230fps・ウィンドウ 120fps のまま、等倍 60fps で 16.7ms のまま（周期を伸ばさない）、画像処理のオン・オフで周期が
    行ったり来たりしない、ループ・逆再生・シーク・音ずれ。弊害: 全画面とウィンドウの差が大きくなる、間隔が処理時間に合わせて少し揺れる、
    一部のパネル（VA・有機 EL）では間隔が大きく変わると明るさが揺れることがある。
  - 3-0 で 1 コマの処理時間を測り直すので、その後に周期の決め方を作る。
