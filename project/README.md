# CUDA Master VideoViewer

8K / 16K / 32K の動画と連番画像を、**デコードから表示・書き出しまで GPU の中だけで処理する** Windows 用のビューア・エンコーダです。
NVIDIA の GPU（CUDA・NVDEC・NVENC）専用で、マルチ GPU にも対応しています。

- 16K の連番画像を、縮小コピーを作らずにそのまま再生
- 1 本では再生できない大きさの動画を、タイル分割（最大 4×4 = 16 本、32768×32768 まで）で滑らかに再生・書き出し
- 補正・ぼかし・輪郭などの画像処理を、全解像度のまま再生しながら適用

## できること

**開けるもの**

| 種類 | GPU でデコード | CPU でデコード（色の変換からは GPU） |
|---|---|---|
| 動画 | H.264 / HEVC / AV1 / VP9。対応する GPU では 4:4:4・4:2:2・12bit も | ProRes・DNxHR・FFV1・Motion JPEG・無圧縮など、FFmpeg が読めるもの |
| 画像・連番 | PNG・JPEG・TIFF・EXR・DPX | BMP・TGA・WebP・JPEG 2000・JPEG XL・HDR など |

- 番号の付いた画像を 1 枚選ぶと、同じ並びを連番として開きます。
- EXR は Blender などのマルチレイヤー・マルチパートに対応し、深度や法線も切り替えて見られます。
- 透明度のある画像は、市松模様・黒・白の背景で表示します。
- スマホの縦の動画・写真は、正しい向きで開きます。
- VR の動画・写真（360° / 180°、魚眼、キューブマップ、EAC）は見回して、左右・上下に並んだ立体は片目ずつ表示します。SteamVR の HMD にも映せます（SteamVR の一覧からの起動も）。

**見る**: 拡大（1 画素が 32px まで）、回転・反転、コマ送り、逆再生、範囲の繰り返し、0.25〜4 倍速、ヒストグラム、波形モニター、性能の表示

**HDR**: PQ（HDR10）/ HLG / Dolby Vision（プロファイル 5・8）の動画を HDR モニターへ。HDR でないモニターでは SDR に変換して表示、書き出しは HDR のままか SDR。SDR の動画を HDR モニターで明るく見せる「HDR 化」も

**調べる**: 補正前後の比較、チャンネル別の表示、スポイト、白飛び・黒つぶれの警告、タイルの継ぎ目の確認

**画像処理**: 明るさ・色・トーンカーブ、ぼかし / シャープ化、輪郭 / ピーキング、平均化

**書き出す**: H.264 / HEVC / AV1（8 / 10bit、1〜16 タイル、複数 GPU で分担）、画像は PNG / TIFF（8 / 16bit、透明も）/ JPEG / BMP

対応していないもの: HEIC の写真、カメラの RAW、EXR などの画像の HDR 表示。

## 動作環境

- Windows 10 / 11（64bit）
- NVIDIA の GPU: Turing（RTX 20・GTX 16）以降
- GPU のメモリ: 4K〜8K は 8GB、16K は 16GB 以上が目安です。足りないときは、開く前か処理をかける前に知らせます。

速さの例（RTX 4080 SUPER）: 8K の EXR 連番（ZIP・float）約 90fps、8K の PNG 連番（8bit）約 90fps、16K（16384×12288）の PNG 連番 約 17fps。

## 主な操作

| キー | 動作 |
|---|---|
| `Space` | 再生 / 一時停止 |
| `←` `→` | 前 / 次の画像（1 枚の画像を開いているとき） |
| `R` / `Shift+R` | 右 / 左へ 90° 回転 |
| `H` / `V` | 左右 / 上下反転 |
| `F11` | 全画面 |
| `Ctrl+O` | ファイルを開く（ドラッグ＆ドロップも可） |
| `Ctrl+Shift+P` | 性能の表示 |

ホイールで拡大、ドラッグで移動、ダブルクリックで全体表示に戻ります。詳しくは [操作マニュアル](docs/manual.html)（ダウンロードしてブラウザーで開いてください）。

## ビルド

必要なもの: Visual Studio 2022（MSVC）、Qt 6.8 以降（MSVC 64bit。Qt Multimedia を含む）。

外部ライブラリはリポジトリに入っていません。`3rdparty/` に次の形で置いてください。

| 置き場 | 中身 |
|---|---|
| `3rdparty/NVIDIAGPUComputingToolkit/CUDA/v13.0/` | [CUDA Toolkit](https://developer.nvidia.com/cuda-toolkit) 13.0（インストールしたフォルダの中身） |
| `3rdparty/ffmpeg/` | FFmpeg 9.1 の開発用（include / lib / bin。LGPL 構成の共有ライブラリ版。DLL 名は `avcodec-63` など） |
| `3rdparty/nvcomp/` | [nvCOMP](https://developer.nvidia.com/nvcomp) 6.0 |
| `3rdparty/nvapi/` | [NVAPI](https://github.com/NVIDIA/nvapi) |
| `3rdparty/gpuimg/` | gpuimg 0.9 以降（作者の GPU 画像ライブラリ。include / lib / bin） |

1. Qt Creator で `cuda_interop.pro` を開き、MSVC 2022 64bit のキットで Release をビルドします（`qmake` → `nmake` / `jom` でも同じです）。
2. CUDA のカーネルは自動で `nvcc` に渡され、必要な DLL は exe の横へコピーされます。
3. Qt の DLL は、Qt Creator から起動するか `windeployqt --qmldir qml <exe>` でそろえます。

確認用の画像・動画は `tools/test_data/` の bat で作れます（Python が必要）。

## 仕組み

```
ファイル → NVDEC / gpuimg / FFmpeg → CUDA（RGBA へ変換 → 画像処理 → 画面に映る範囲の縮小）
        → D3D11 テクスチャ → Qt Quick → DXGI スワップチェーン
                      └→ NVENC（書き出し）
```

- 画素は GPU の外に出ません（CPU デコードと、GPU 間の転送を除く）。CUDA と D3D11 は同じテクスチャを共有し、コピーしません。
- 再生中は、コマごとに「どの垂直同期で出すか」を決めて表示するので、重い動画でも間隔が揺れにくくなっています。
- 開発者向けの説明は [docs/engineer_manual.html](docs/engineer_manual.html) と [docs/README_ALL.md](docs/README_ALL.md) にあります。

## 使っているライブラリ

Qt、FFmpeg、NVIDIA CUDA Toolkit / nvCOMP / NVAPI / Video Codec SDK（NVDEC・NVENC）、gpuimg。それぞれのライセンスに従ってください。
