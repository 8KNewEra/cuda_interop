# CPU デコードの画素形式の確認（docs/DECODE_CORE.md 4.1）

CPU デコードは、FFmpeg の画素形式の表から作った読み方（`PlaneLayout`。`src/videoprocess/cpu/pixfmt_layout.cpp`）と、
1 画素の変換（`cuda_kernels/plane_layout.h`。CUDA とホストで同じコード）で RGBA にする。
変換の式をホストでも動かせるので、GPU が無くても確かめられる（Linux / WSL で FFmpeg の開発用パッケージがあればよい）。

## 確かめるもの

| ファイル | 何を確かめるか | 2026-12-17 の結果 |
|---|---|---|
| `check_layout_vs_ffmpeg.cpp` | FFmpeg の全画素形式で、表にできる形式の読み方が FFmpeg 自身の読み方（`av_read_image_line2`）と全画素・全成分で一致するか（奇数の大きさ・下から上のコマも） | 直接 187 形式・swscale 経由 23 形式・読めない 4 形式、不一致 0 |
| `check_old_kernels.cpp` | 以前の 6 つのカーネル（yuv420p / yuv422p / uyvy422 / yuv420p10 / yuv422p10 / gbrp10）の式と全画素同じ値か（5 行列 × 2 レンジ） | 138,240 画素で違い 0 |
| `check_files_vs_swscale.cpp` | 素材をデコードし、cpudecode と同じ手順（読み方・上げ方・係数）で RGB にして、swscale の RGB 変換と比べる | 直接読む形式は 8bit 換算で最大 1 段（丸め方の違い） |
| `check_sws_paths.cpp` | swscale で並べ替える形式（pal8・ベイヤー）が元の値のままか（パレットを手で引いた色・ベイヤーのマスの値と比べる） | どちらも差 0 |
| `check_nvdec_layout.cpp` | NVDEC が出す面（4:4:4・4:2:2・12bit。`layout_from_nvdec`）を読んだ RGBA が、CPU デコードのプレーンを読んだものと同じか | 35,904 画素で違い 0（2026-12-24） |

※ `check_files_vs_swscale` は pal8・ベイヤーでは基準の swscale 側がずれる（pal8 は途中の YUV、ベイヤー → rgb48 は 8bit の値を 16bit に入れる）ので、
  この 2 つは `check_sws_paths` で見る。

## 動かし方（プロジェクトの直下で）

```
g++ -std=c++20 -O2 -I. tools/pixfmt/check_layout_vs_ffmpeg.cpp src/videoprocess/cpu/pixfmt_layout.cpp -o /tmp/c1 $(pkg-config --cflags --libs libavutil libswscale) && /tmp/c1
g++ -std=c++20 -O2 -I. tools/pixfmt/check_old_kernels.cpp      src/videoprocess/cpu/pixfmt_layout.cpp -o /tmp/c2 $(pkg-config --cflags --libs libavutil libswscale) && /tmp/c2
g++ -std=c++20 -O2 -I. tools/pixfmt/check_files_vs_swscale.cpp src/videoprocess/cpu/pixfmt_layout.cpp -o /tmp/c3 $(pkg-config --cflags --libs libavformat libavcodec libavutil libswscale) && /tmp/c3 素材/pf*
g++ -std=c++20 -O2 -I. tools/pixfmt/check_sws_paths.cpp        src/videoprocess/cpu/pixfmt_layout.cpp -o /tmp/c4 $(pkg-config --cflags --libs libavformat libavcodec libavutil libswscale) && /tmp/c4 素材/pf09_raw_pal8.avi 素材/pf16_raw_bayer_rggb8.nut
g++ -std=c++20 -O2 -I. tools/pixfmt/check_nvdec_layout.cpp     src/videoprocess/cpu/pixfmt_layout.cpp -o /tmp/c5 $(pkg-config --cflags --libs libavutil libswscale) && /tmp/c5
```

## 素材（`tools/test_data/make_pixfmt.bat` か `make_samples.sh` で `tools/test_data/video/cpu_pixfmt/` に作る）

| ファイル | 画素形式（デコード後） | 経路 |
|---|---|---|
| `pf01_mjpeg_yuvj422p.avi` | yuvj422p（フルレンジ） | 直接・RGBA8 |
| `pf02_prores4444_yuva444p10.mov` | yuva444p12le（ProRes のデコーダは 12bit で出す。アルファは読まない） | 直接・RGBA16 |
| `pf03_dnxhr444_yuv444p10.mov` | yuv444p10le | 直接・RGBA16 |
| `pf04_hevc_yuv422p10.mkv` | yuv422p10le（RTX 50 では NVDEC。アプリで CPU の経路を見るときは環境変数 `CUDA_VIEWER_NVDEC_EXT=0`） | 直接・RGBA16 |
| `pf05_hevc_yuv444p12.mkv` | yuv444p12le（RTX 20 以降は NVDEC。同上） | 直接・RGBA16 |
| `pf06_h264_yuv444p.mkv` | yuv444p | 直接・RGBA8 |
| `pf07_raw_bgr24.avi` | bgr24（無圧縮） | 直接・RGBA8 |
| `pf08_ffv1_gbrp12.mkv` | gbrp12le | 直接・RGBA16 |
| `pf09_raw_pal8.avi` | pal8 | swscale → bgra・RGBA8 |
| `pf10_ffv1_gray16.mkv` | gray16le（フルレンジ） | 直接・RGBA16 |
| `pf11_vp9_yuv444p.mkv` | yuv444p（VP9 の 4:4:4 は NVDEC に入れない） | 直接・RGBA8 |
| `pf12_raw_rgb48le.nut` | rgb48le（無圧縮） | 直接・RGBA16 |
| `pf13_utvideo_gbrap.avi` | gbrap | 直接・RGBA8 |
| `pf14_v210.mov` | yuv422p10le（v210 のデコーダが出す形） | 直接・RGBA16 |
| `pf15_ffv1_yuv420p12.mkv` | yuv420p12le | 直接・RGBA16 |
| `pf16_raw_bayer_rggb8.nut` | bayer_rggb8 | swscale → bgra・RGBA8 |

どれも `testsrc2`（カラーバー・グラデーション・動く絵）で、1920×1080・30 コマ/秒（無圧縮は 960×540・rgb48 は 640×360、pal8・ベイヤーは 10 コマ/秒）。
1 本 25 MB 以下にするため短い（0.4〜2 秒）。
