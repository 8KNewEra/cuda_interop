# bench32k（3-0 計測の道具）

32K（30720×17280）の方式を決めるための計測。本体とは別にビルドする（本体のコードは触らない）。
結果は `README.md`（プロジェクト）の「32K の制約」と予定 2 に書き戻す。

## ビルド

このフォルダで `build.bat`（普通のコマンドプロンプトでよい）。CUDA 13.0 が扱えるのは VS 2019〜2022 なので、
vswhere で VS 2022（Qt Creator のキットと同じ）を探して x64 の環境を整えてから nvcc を呼ぶ。
nvcc はプロジェクト同梱の CUDA 13.0（`3rdparty/NVIDIAGPUComputingToolkit/CUDA/v13.0`）を使う。

## 使い方

```
bench32k limits             > limits.txt
bench32k store 3 20 natural > store_natural.txt   （3 = 表示用 GPU の CUDA の番号、20 = 回数）
bench32k store 3 20 noise   > store_noise.txt
dump_16k_frame.bat 16K60p_2pass_8tile.mp4 30        （実際のコマを frame\tile0〜7.nv12 に書き出す。ffmpeg が要る）
bench32k store 3 20 file frame > store_file.txt
bench32k xfer 3 frame > xfer.txt                     （転送の圧縮: 同じコマを NV12 と RGB で縮めて比べる）
```

- `limits`: GPU ごとの上限。
  - CUDA の `maxTexture2D` / `maxTexture2DLinear` / `maxSurface2D`、L2 の大きさ
  - `cudaMallocArray` で 16K・16384²・32K・32768×17280 の RGBA8 を実際に確保できるか（`SurfaceLoadStore` と `＋ColorAttachment`）
  - NVDEC（H.264・HEVC・AV1 × 8 / 10bit）の最大の大きさ・マクロブロック数・基数（`cuvidGetDecoderCaps`）
  - D3D11 のテクスチャを 16384 / 16385 で作れるか
- `store`: 全解像度の画像の置き場ごとの速さ（ms）。16K（4×2 タイル）と 32K（4×4・8×4 タイル。8×4 は比べるためだけ）、8 / 10bit。
  - 置き場: `array`（今の `CUDA_VIEWER_FRAMES=cuda`）、`d3d11`（今の既定。32K は 16384 以下の 2×2 枚に分ける）、
    `linear`（`cudaMallocPitch`）、`lin+comp`（普通のメモリを圧縮つきで確保。`cuMemCreate` の `CU_MEM_ALLOCATION_COMP_GENERIC`）。
    `cudaArrayColorAttachment` 付きの array は Windows で作れなかった（2026-12-08、`invalid argument`）ので外した。
  - 仕事: 変換（タイル → 全解像度。`decode_rows.cuh` と同じ並び）、処理（全解像度を読んで別の面へ書く）、
    縮小（5760×3240 へ。`display_view.cu` の `filtered` と同じ、最大 4×4 回の線形補間）
  - 本体の 16K の変換は `d3d11` 1.30ms・`array` 2.02ms だった。16K の行がこれに近ければ、32K の行も本体に近いとみなせる。
  - 入力の中身: `flat`（全部同じ値）・`natural`（なだらかな模様 ＋ 小さい揺れ。既定）・`noise`（乱数）・
    `file`（実際の 16K のコマ。32K は同じコマを 2×2 に並べる。10bit は 8bit の値を上位に置く）。
    D3D11 の面と `lin+comp` は GPU のメモリ圧縮が効くので、中身で速さが変わる（`flat` は効きすぎ、`noise` は効かない一番悪い場合）。
    2026-12-08 の最初の計測は `flat` 相当（`cudaMemset(0x80)`）だった。
  - 最後に `csv,` で始まる行をまとめて出す。

- `xfer`: 各 GPU で画像処理してから送る案（処理後の RGB を送る）が、今の転送（NV12）よりどれだけ量が増えるか。
  実際の 16K のコマ（`file` と同じ frame フォルダ）を、NV12 / NV12 の差（今の転送と同じ）/ RGBA / RGBA の差 / RGB の差（A を送らない）/
  G・R-G・B-G に分けた差 の 6 つの形にして、Bitcomp・ANS・Cascaded（本体の `xfer_codec.cpp` と同じ呼び方、64KB のチャンク）で縮める。
  圧縮後の大きさ、NV12 そのままに対する割合、圧縮・展開の時間（16K 1 コマ分）、16K 120p で 3 台から送るときの量（GB/s）、展開して元と一致するか、を出す。
  nvCOMP はプロジェクトの `3rdparty/nvcomp` を使い、`build.bat` が `nvcomp64_6.dll` を exe の横へコピーする。

NVENC の上限（1 本 8192 か）は ffmpeg で確かめる（8192 は通り、8208 は失敗するはず）:

```
ffmpeg -f lavfi -i color=s=8192x4320 -frames:v 1 -c:v hevc_nvenc -f null -
ffmpeg -f lavfi -i color=s=8208x4320 -frames:v 1 -c:v hevc_nvenc -f null -
```

## 32K のテスト用ファイル

16K の 8 タイルのファイル（4×2、1 本 3840×4320）から作る。32K の各タイルは、対応する 16K の範囲を 2 倍に拡大したもの。
ffmpeg（`hevc_nvenc` 入り）が PATH にあること。

```
make_32k_4x4.bat 16K60p_2pass_8tile.mp4 10   → 32K60p_4x4tile.mp4（16 本、1 本 7680×4320）
```

10 は秒数（省略で 10 秒）。CPU で 16K をデコードして拡大するので数分かかる。
本体は 3-1（2026-12-09）からタイル 16 本を開ける。
タイルは最大 4×4 = 16 本に決めた（README の「32K の制約」2）ので、8×4（32 本）の bat は外した（2026-12-09）。
今は NVDEC で 8K のタイル 1 本をデコードする速さを測る材料にする（16K の 4K のタイル 1 本と比べる）:

```
ffmpeg -benchmark -hwaccel cuda -hwaccel_output_format cuda -i 32K60p_4x4tile.mp4 -map 0:v:0 -f null -
ffmpeg -benchmark -hwaccel cuda -hwaccel_output_format cuda -i 16K60p_2pass_8tile.mp4 -map 0:v:0 -f null -
```

最後の行の `fps=` と `rtime=` を記録する。

### 継ぎ目の確認用（3-2）

```
make_32k_seam_test.bat                 → 30720x17280_seam_test_8bit.mp4（32K、8bit、2 秒）
make_32k_seam_test.bat 10 2            → 30720x17280_seam_test_10bit.mp4（32K、10bit、2 秒）
make_32k_seam_test.bat 8 2 8192 8192   → 32768x32768_seam_test_8bit.mp4（アプリが開ける最大。タイル 8192×8192）
make_32k_seam_test.bat 10 2 8192 8192  → 32768x32768_seam_test_10bit.mp4
```

画像全体の座標で決まる模様を、タイルごとに ffmpeg の `geq` で描いて可逆（`hevc_nvenc -tune lossless`）で縮め、16 本にまとめる。
同じ絵を 2 秒くり返すだけ（動かない）。模様はタイルの継ぎ目（タイルの幅・高さごと）と、本体の全解像度の画像の面の継ぎ目
（画像の真ん中。32K は x = 15360、y = 8640、最大の 32768×32768 は x = y = 16384。`cuda_kernels/split_image.h`）でつながっていなければならない:
- 背景: 右へ行くほど赤、下へ行くほど緑
- 真ん中の 800×800: 1 画素の市松模様（継ぎ目で位相が 1 画素ずれると縞の向きが変わって見える）
- 真ん中を中心に半径 2500 の同心円（外ほど細かい。縮小表示のモアレと継ぎ目の段差を見る）
- 全体に細い斜めの線（白: x − y 方向、黒: x + 2y 方向）。どの継ぎ目も斜めに横切る

確かめ方: 真ん中の十字を、等倍・2 倍・1/2・1/4 で見る（タイル境界の表示ツールは切る）。ガウシアン・ソーベルを入れても見る。
画像保存した 32K の画像の真ん中も見る。1 タイルずつ geq で描くので、作るのに数分かかる。

