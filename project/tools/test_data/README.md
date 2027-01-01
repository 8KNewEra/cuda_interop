# テストデータ

`make_*.bat` をダブルクリックすると、同じフォルダに各形式の連番・画像・動画ができる。別の PC でも同じものを作れる。

## 使い方

1. `project` フォルダごと写す（`3rdparty\ffmpeg\bin\ffmpeg.exe` を使う。別の場所の FFmpeg を使うときは環境変数 `FFMPEG` に ffmpeg.exe の場所を入れる）。`3rdparty\ffmpeg` は LGPL 版で libx264・libx265・libvpx が無いので、動画の組などを作るときは `FFMPEG` に GPL 版を入れる（例 `3rdparty\ffmpeg_gpl_20250520\bin\ffmpeg.exe` のフルパス）
2. Python 3.11〜3.14 を入れておく（python.org のもの）
3. 作りたい組の bat を実行する。最初の 1 回だけ、必要な部品を `.venv` に入れる（インターネットが要る）

| bat | 出力 | 中身 | 大きさ（24 枚のとき） |
|---|---|---|---|
| `make_misc.bat` | `misc\` | 開き方・透明度・特殊な作りの小さい画像。**最初に試すならこれ** | 0.2 GB |
| `make_png.bat` | `png\` | 8K PNG 8 / 16bit、ノイズあり・なし | 2.6 GB |
| `make_jpg.bat` | `jpg\` | 8K JPEG 4:2:0 / 4:4:4 / progressive | 0.5 GB |
| `make_tiff.bat` | `tiff\` | 8K TIFF 15 種（非圧縮・LZW・Deflate・PackBits、帯 / タイル） | 25 GB |
| `make_exr.bat` | `exr\` | 8K EXR 8 種（NONE・ZIP・ZIPS・PIZ・DWAA・DWAB） ＋ レイヤー入りの 4K | 9 GB |
| `make_dpx.bat` | `dpx\` | 8K DPX 8 / 10 / 12 / 16bit | 15 GB |
| `make_seq16k.bat` | `seq16k\` | 16384×12288 の PNG の連番（GPU のメモリ・4 タイルの書き出し） | 1.1 GB |
| `make_big.bat` | `big\` | 30720×17280 と 32768×32768 の 1 枚 | 17 GB |
| `make_video.bat` | `video\` | 動画の全部: 下の 2 つ ＋ NVDEC ＋ タイル分割（NVENC が要る） | 1.0 GB |
| `make_pixfmt.bat` | `video\cpu_pixfmt` | CPU デコードの画素形式 16 種だけ | 0.2 GB |
| `make_broken_tail.bat` | `video\broken_tail`・`_more` | 終端・全部・途中が壊れた動画だけ | 0.2 GB |
| `make_all.bat` | 上の全部 | | 約 71 GB |

コマンドプロンプトからは、大きさと枚数を指定できる:

```
make_png.bat 3840 2160 48                    幅 高さ 枚数
make_png.bat 3840 2160                       幅 高さ（枚数は 24）
make_png.bat 48                              枚数だけ（大きさは 7680 4320）
make_png.bat --list                          一覧と大きさだけ出す
make_exr.bat --only 8k_exr_zip,8k_exr_piz    名前を選ぶ
make_png.bat --force                         あるものも作り直す
```

- 幅と高さが効くのは png・jpg・tiff・exr・dpx（と all の中のそれら）。約 2.6 億画素（16384×12288 は可）まで。ほかの組は大きさが決まっている。
- 8K 以外は別のフォルダになる（`png\3840x2160_png8` など。`8k_png8` は残る）。`--only` の名前は `8k_…` のまま。
- もうあるものは飛ばす。枚数を指定して、今あるものと枚数が違うときは作り直す。途中で止めても、作りかけは次に作り直す。空き容量が足りないときは始めない。
- 消すときは、出力のフォルダ（と `.venv`）を消すだけでよい。git には bat・py・この README だけが入る。

## 速さを測るとき

デコード設定の「連番のフレームレート」を 120 にして開き、性能 HUD（Ctrl+Shift+P）の fps を見る。24 枚の繰り返しなので、2 周目からはファイルが
メインメモリに載っている（ディスクの速さは入らない）。比べる値は `docs/DECODE_CORE.md` 4.6.8。

## 各ファイルの説明と正しい結果

### 見方

- **経路**: 動画情報の Decode Mode。画像は `Image Sequence (GPU: gpuimg)` / `Image Sequence (CPU)`（連番）、`Still Image (…)`（1 枚）。下の表では GPU / CPU と書く。
- **標準の絵**（FFmpeg の `testsrc2`。misc の一部と big 以外の全部）: 左から 赤・緑・黄・青・マゼンタ・シアン の縦の帯に、動く虹色の斜め線・灰色の横棒・
  細かいノイズの市松の四角が重なる。帯の色と、線がなめらかなことを見る。
- **左上の数字 = コマ番号（0 から）**。スライダーのコマ番号と同じになるのが正しい（画像の番号は 1 から始まるので、`_0001` の絵は 0）。
  コマ送り・シーク・逆再生・抜けの確認に使える。
- 浮動小数の画像（EXR・half / 32bit の TIFF）は、値をリニアとして明るさを直して表示する。標準の絵はリニアの値ではないので、
  虹色の線や灰色などの中間の色が、8bit の PNG より**明るく見えるのが正しい**（帯の色は同じ）。

### png・jpg・tiff・exr・dpx・seq16k（連番）

どれも: 連番として開き、経路は GPU。24 枚なら 0〜23 を繰り返す。違うのは速さだけで、絵は標準の絵（`photo` 以外）。

| フォルダ | 中身 | 正しい結果・見るところ |
|---|---|---|
| `png\8k_png8` `8k_png16` | 8 / 16bit RGB、ノイズなし | 標準の絵。帯がざらつかない |
| `png\8k_png8_noise` `8k_png16_noise` | 同じ絵に毎コマ変わる弱いノイズ | うっすらざらつく。速さの目安 約 91 / 45fps（CPU の展開が上限） |
| `jpg\8k_jpg_420` | 4:2:0 | 帯の境目の色がわずかににじむ（4:2:0 では正常） |
| `jpg\8k_jpg_444_noise` | 4:4:4・ノイズ | 境目がにじまない |
| `jpg\8k_jpg_progressive` | progressive | 絵は同じ。ほかの JPEG より遅い（nvJPEG の中で CPU を使う） |
| `tiff\8k_tif8_raw` `8k_tif16_raw` | 非圧縮 | 標準の絵。ファイルが大きいので、1 周目はディスクの速さで決まる |
| `tiff\8k_tif8_packbits` | PackBits | 標準の絵 |
| `tiff\8k_tif8_lzw_1strip` `8k_tif16_lzw_1strip` `8k_tif8_zip_1strip` `8k_tif16_zip_1strip` | 全体が 1 本の圧縮（FFmpeg の書き方） | 展開は CPU なので遅め（8bit Deflate 約 103fps、16bit Deflate 50 / LZW 33fps） |
| `tiff\8k_tif8_zipp_strips` `8k_tif8_zipp_tiles` | Deflate ＋ 予測、小さな帯 / タイル | 展開も GPU。約 136 / 145fps |
| `tiff\8k_tif8_lzwp_strips` `8k_tif16_lzwp_strips` | LZW ＋ 予測（Photoshop 風） | 展開も GPU。16bit は約 23fps（この作りは遅いのが正常） |
| `tiff\8k_tif16_zipp_strips` `8k_tif16_zipp_tiles` | 16bit Deflate ＋ 予測 | 約 74 / 70fps |
| `tiff\8k_tif16_lzw_mm` | ビッグエンディアン・予測なし | 色が正しいこと（バイトの順を間違えると砂嵐になる） |
| `tiff\8k_tif32f_zipp_tiles` | 32bit 浮動小数 | 中間の色が明るめ（上の「見方」） |
| `exr\8k_exr_none_half` `8k_exr_zips_half` `8k_exr_zip` | 非圧縮・ZIPS（half）・ZIP（float） | 中間の色が明るめ。ZIP float は約 84〜91fps |
| `exr\8k_exr_piz` `8k_exr_piz_half` | PIZ float / half | 同上。約 88 / 120fps |
| `exr\8k_exr_dwaa_half_photo` `8k_exr_dwab_half_photo` `8k_exr_dwaa_photo` | DWAA / DWAB。写真に近い絵 | 標準の絵ではなく、雲のような模様・丸と四角・白く飛んだ小さな四角が、ゆっくり左へ動く。数字は無い。8×8 のブロックの境目が見えないこと。約 100 / 97 / 94fps |
| `exr\4k_exr_layers` | レイヤー入り（Combined・Depth・Normal）。大きさは 4K 固定 | 標準の絵ではなく、市松の床の上のオレンジの球が、左から右へ動く。レイヤーを変えても同じコマのまま。Depth・Normal の再生中に明るさがちらつかない |
| `dpx\8k_dpx8` `8k_dpx10` `8k_dpx12` `8k_dpx16` | 8 / 10 / 12 / 16bit RGB | 標準の絵。10 / 12bit で色が入れ替わったり縞が出たりしない |
| `seq16k\16k_png8_rgba` `16k_png8_rgb` | 16384×12288 | 標準の絵。RGBA は全部不透明。RTX 4080 SUPER で約 17fps・GPU のメモリ 約 8GB が前の測定（MMD の実データ。この素材は軽いので、もっと速いはず） |

fps は RTX 4080 SUPER ＋ 285K の実測（`docs/DECODE_CORE.md` 4.6.8）。PC で変わる。

### big（大きい 1 枚）

絵: 256 画素の格子と横のグラデーション。**四隅の四角は 左上 = 赤、右上 = 緑、左下 = 青、右下 = 黄**。4 つとも見えて、位置が正しく、途中で横にずれないこと。
どの形式も同じ見た目になる（EXR はリニアに直して書いてあるので、明るさも同じ）。経路は GPU。1 枚の画像なので再生はしない。
非圧縮のもの（`tifraw`・`dpx8`・`dpx10`）は `…_raw` のフォルダにある。

| ファイル（`30720x17280` / `32768x32768`） | 中身 | 16GB の GPU で |
|---|---|---|
| `…_png8_.png` | PNG 8bit | どちらも開ける |
| `…_png16_.png` | PNG 16bit | 32768×32768 は VRAM 不足が正常 |
| `…_tif_.tif` `…_tif1_.tif` | TIFF 8bit Deflate（64 行ずつ / 全体で 1 本） | どちらも開ける見込み |
| `…_exr_.exr` | EXR half・ZIP | 32768×32768 は VRAM 不足が正常 |
| `…_tifraw_.tif` | TIFF 8bit 非圧縮（30720×17280 だけ） | 開ける |
| `…_dpx8_.dpx` | DPX 8bit | どちらも開ける見込み |
| `…_dpx10_.dpx` | DPX 10bit（30720×17280 だけ） | 開ける |

- 32768×32768 の 16bit と half は、画像に約 6.4GB、画面側に約 17GB 要る（合わせて約 24GB の空き）。VRAM が足りないときは、**理由を出して開かないのが正しい**（落ちない・固まらない。
  続けてほかの画像を開ける）。
- 「どちらも開ける」も、ほかのアプリや 2 つ目の窓が VRAM を使っていると足りなくなる（空きが約 14GB 要る）。

### misc\sequence（連番か 1 枚か）

| 開くもの | 正しい結果 |
|---|---|
| `gap\shot_0001.png` | 連番・40 コマ（0〜39）。知らせが出る。`0005`・`0006`・`0012`・`0025`〜`0027` が抜けていて、そこでは手前の画像が出る（左上の数字が 3・3・10・23・23・23 のまま止まる）。吹き出しは `#0005 抜け→0004` |
| `photo_times\IMG_20261223_….jpg`（12 枚） | 1 枚として開く（知らせは出ない）。＜ ＞ で前後の写真へ移れて、左上の数字が 1 ずつ変わる |
| `one_only\frame_0001.png` | 1 枚 |
| `no_number\桜.png` `図2.png` `図10.png` `a & b (final).png` | 1 枚。日本語・空白・`&` の名前でも開ける。色合いは 4 枚とも違う。＜ ＞ で 図2 の次が 図10 |

### misc\alpha（透明度）

絵: 上から 赤・緑・青 の横の帯。左端が透明で右へ行くほど不透明、真ん中の円は不透明。

| ファイル | 中身 | 正しい結果 |
|---|---|---|
| `alpha_rgba8_.png` `alpha_rgba16_.png` | PNG 8 / 16bit RGBA | 下の表のとおり |
| `alpha_rgba8_.tif` `alpha_rgba16_.tif` | TIFF（色にアルファが掛かっていない） | PNG と同じ見た目 |
| `alpha_gray8_.png` `alpha_gray16_.png` | グレー ＋ アルファ | 上の帯が白、下の 2 つが暗い灰色。透明度は同じ |
| `alpha_exr_half_.exr` | EXR half（色にアルファが掛かっている） | 帯の色は PNG とほぼ同じ。半透明の所に黒い縁や白飛びが出ない |

| 背景の設定 | 表示 | 画像の保存 |
|---|---|---|
| 市松模様 | 左へ行くほど市松が見える。円は市松が見えない | PNG / TIFF は透明のまま。JPEG / BMP は黒の背景 |
| 黒 / 白 | 左へ行くほど黒 / 白になる | その背景で保存 |
| 透明度を無視 | 帯が左端まで同じ色。円も見えない（EXR は色にアルファが掛かっているので、左が暗いまま円が見える） | 見たまま |

保存した PNG を開き直して、同じ見た目なら正しい。どれも経路は GPU。

### misc\png（特殊な PNG）

| ファイル | 中身 | 経路 | 正しい絵 |
|---|---|---|---|
| `gray8_.png` `gray16_.png` | グレー 8 / 16bit | GPU | 左が黒、右が白のグラデーション ＋ 32 画素ごとの白い縦線。2 枚は同じ見た目 |
| `rgb8_.png` | RGB 8bit | GPU | 左が濃い青、右が黄色のグラデーション ＋ 黄色の縦線 |
| `interlaced_.png` | 同じ絵のインターレース | CPU | `rgb8_.png` と同じ |
| `palette_.png` | パレット 256 色 | CPU | 左が緑、右がマゼンタ。間は色の細かい縞 ＋ マゼンタの縦線 |
| `gray4bit_.png` | 4bit | CPU | 16 段の灰色の階段 ＋ 縦線 |
| `gray1bit_.png` | 1bit | CPU | 左半分が黒（白い縦線入り）、右半分が白 |
| `broken_truncated_.png` | 途中で切れたファイル | – | 開けない知らせか、途中までの絵。落ちない・固まらない。続けて `rgb8_.png` を開ける |

### misc\exr（EXR の作り）

標準の絵（960×540、数字は 0。中間の色は明るめ）。

| ファイル | 中身 | 経路 | 正しい結果 |
|---|---|---|---|
| `comp_NONE_half_` `comp_ZIPS_half_` `comp_ZIP_half_` `comp_PIZ_half_` `comp_PIZ_float_` | 劣化の無い圧縮 | GPU | 5 つとも同じ絵 |
| `comp_DWAA_half_` `comp_DWAB_half_` | 劣化のある圧縮 | GPU | 上とほぼ同じ（拡大すると境目がわずかに変わる） |
| `comp_RLE_half_` `comp_PXR24_half_` | gpuimg が読まない圧縮 | CPU | 上と同じ絵 |
| `comp_B44_half_` `comp_B44A_half_` | 同じく。劣化が大きい | CPU | 市松の四角や線の縁が 4×4 の粒で少し崩れる（この圧縮の性質） |
| `gray_Y_` | 輝度だけ | GPU | 白黒の絵 |
| `hdr_over_1_` | 右へ行くほど明るい（最大 8.0） | GPU | 左端は暗く、右へ行くと色が最大で止まる。1.0 を超えた所が黒や別の色にならない |
| `layers_with_rgb_` | 既定の RGB ＋ `diffuse` ＋ `Z` | GPU | 開くと既定の RGB。レイヤーを `diffuse` にすると暗い同じ絵、`Z` にすると白黒（赤の成分） |
| `multipart_` | `beauty` と `depth` の 2 パート | GPU | `beauty` の絵。レイヤーを `depth` にすると白黒（赤の成分） |
| `cropped_window_` | 絵のある範囲が表示の範囲より小さい | GPU | 大きさは 1160×660。周りが黒い余白で、中に絵 |
| `layers_blender_` | 色がレイヤーの中だけ（`ViewLayer.Combined.R` など） | GPU | 標準の絵。レイヤーを Depth にすると白黒（赤の成分） |

### misc\exr_layers（EXR のレイヤーの切り替え）

1920×1080。黒い空・青と白の市松の床・オレンジの球（左上に白い光沢）。操作パネルの「レイヤー」で切り替える。

| ファイル | 中身 | 経路 | 正しい結果 |
|---|---|---|---|
| `blender_ZIP_` `blender_PIZ_` | Blender のマルチレイヤーと同じ名前のもの 12 種 | GPU | 開くと Combined。ほかは下の表。2 つのファイルで同じ絵 |
| `blender_DWAA_` | 同じく DWAA（色と、名前が Y のものに劣化がある） | GPU | 上とほぼ同じ |
| `two_view_layers_` | ビューレイヤーが 2 つ（`Main` と `Swapped`） | GPU | 開くと `Main.Combined`。`Swapped.Combined` は赤と青が入れ替わる（球が青） |
| `multipart_` | `depth`・`beauty`・`normal` のパート | GPU | 1 つ目ではなく `beauty` が出る |
| `depth_only_` | 深度だけ | GPU | 下の表の Depth。「レイヤー」のボタンは出ない（1 つだけなので） |
| `cropped_` | 絵のある範囲が表示の範囲より小さい | GPU | 2560×1440。真ん中に絵、周りは黒（Combined は透明） |
| `overscan_` | 絵が表示の範囲からはみ出す | – | **今は開けない**のが正しい（「はみ出している EXR」と知らせる。見ていた画像はそのまま） |

| レイヤー | 正しい見え方 |
|---|---|
| Combined | 上の絵。空は透明（背景の設定が見える） |
| Depth | 空は真っ白。床は手前が黒・地平線へ行くほど白。球は濃い灰色。画像情報の Layer は 約 1.0 = 黒、約 20 = 白 |
| Mist | 手前が黒、遠くが白 |
| Normal | 空は灰色、床は薄い青紫、球は向きで色が変わる（右が赤系、上が青系） |
| Vector | 空と床は灰色、球だけ青系の 1 色（−48 = 黒、48 = 白） |
| UV | 空は黒。床は市松のます目に合わせて青・水色・ピンク、球も青からピンクのなめらかな色 |
| IndexOB | 空 = 黒、床 = 灰色、球 = 白 |
| DiffCol / GlossDir / AO | 陰の無い色 / 光沢の点だけ（ほかは黒）/ 床が白・球は下ほど暗い |
| CryptoObject00 | 番号を色として出すので意味の無い色。落ちなければよい |
| Vector.W | 真っ黒（値が全部 0） |

### misc\turn（向きの付いた写真と動画）

**どれを開いても同じ絵**: 縦長（640×960）、白い矢印が上向き、四隅は左上 赤・右上 緑・左下 青・右下 黄。動画はピンクの四角が動く（向きはファイルで違う）。

| ファイル | 中身 | 画像情報の Orientation |
|---|---|---|
| `exif1_` 〜 `exif8_.jpg` | EXIF の向き 1〜8 | 1 = 出ない、2 = 左右反転、3 = 180°、4 = 上下反転、5 = 左右反転 ＋ 左へ 90°、6 = 右へ 90°、7 = 左右反転 ＋ 右へ 90°、8 = 左へ 90° |
| `exif6_.png` `exif6_.tif` `exif6_big_mm_.tif` | PNG の EXIF、TIFF、BigTIFF（ビッグエンディアン） | 右へ 90° |
| `video_right90_.mp4` `.mkv` | スマホの縦の動画と同じ印 | 右へ 90° |
| `video_left90_` `video_180_` `video_mirror_` | ほかの向き | 左へ 90° / 180° / 左右反転 |

### misc\tiff（TIFF の作り）

標準の絵（960×540）。

| ファイル | 中身 | 経路 | 正しい結果 |
|---|---|---|---|
| `rgb8_lzw_` | 8bit・LZW | GPU | 標準の絵 |
| `bigtiff_zip_` | BigTIFF（4GB を超えられる形式） | GPU | 同じ絵（FFmpeg では読めないので、CPU の経路では開けない） |
| `gray16_zip_` | 16bit グレー（赤の成分だけ） | GPU | 白黒。赤・黄・マゼンタの帯が白、緑・青・シアンが黒 |
| `half_zip_` | half | GPU | 中間の色が明るめ |
| `planar_` | R・G・B を別々に持つ | CPU | 標準の絵 |
| `cmyk_` | CMYK | CPU | 標準の絵とほぼ同じ（色の変換は簡単なもの） |
| `uint32_` | 32bit 整数 | CPU | **色は正しく出ない**（FFmpeg が浮動小数と見なす）。落ちなければよい |

### misc\other（ほかの形式）

どれも経路は CPU で、標準の絵。FFmpeg が書けない形式は作られない。

| ファイル | 正しい結果 |
|---|---|
| `still_.bmp` `.tga` `.ppm` `.sgi` `.qoi` | 劣化なし |
| `still_.jp2` `.jxl` | 見た目は同じ（圧縮でわずかに変わることがある） |
| `still_.webp` `.avif` | 4:2:0 なので帯の境目がわずかににじむ |
| `still_.hdr` | 浮動小数なので、中間の色の明るさがほかと違うことがある |
| `animated_.png` | 動く PNG。画像ではなく動画として開いて再生する（24 コマ・1 秒） |

### video\cpu_pixfmt（CPU デコードの画素形式）

経路は `CPU (FFmpeg)`（`pf04`・`pf05` は GPU の世代による）、標準の絵が動く（30 コマ/秒、`pf09`・`pf16` は 10）。短いのですぐ先頭へ戻る。`pf09`・`pf16` 以外は 440Hz の音が鳴る。

| ファイル | 中身 | 正しい結果 |
|---|---|---|
| `pf01_mjpeg_yuvj422p.avi` | Motion JPEG・フルレンジ | 黒が灰色に浮かず、白がつぶれない |
| `pf02_prores4444_yuva444p10.mov` | ProRes 4444（アルファ付き） | 不透明の絵（動画の透明度は読まない） |
| `pf03_dnxhr444_yuv444p10.mov` | DNxHR 444 | 標準の絵 |
| `pf04_hevc_yuv422p10.mkv` | HEVC 4:2:2 10bit | 標準の絵。RTX 50 は `NVDEC`、ほかは CPU |
| `pf05_hevc_yuv444p12.mkv` | HEVC 4:4:4 12bit | 標準の絵。`NVDEC`（RTX 20 以降） |
| `pf06_h264_yuv444p.mkv` | H.264 4:4:4 | 標準の絵。どの GPU でも NVDEC にならない |
| `pf07_raw_bgr24.avi` | 無圧縮 BGR | 上下が逆にならない・赤と青が入れ替わらない |
| `pf08_ffv1_gbrp12.mkv` | FFV1 RGB 12bit | 標準の絵 |
| `pf09_raw_pal8.avi` | パレット 256 色 | Decode Mode に `swscale` が付く。中間の色に点々（減色。正常） |
| `pf10_ffv1_gray16.mkv` | グレー 16bit | 白黒の絵 |
| `pf11_vp9_yuv444p.mkv` | VP9 4:4:4 | 標準の絵（圧縮で少し粗い）。NVDEC にならない |
| `pf12_raw_rgb48le.nut` | 無圧縮 RGB 16bit | 標準の絵 |
| `pf13_utvideo_gbrap.avi` | UT Video RGBA | 不透明の絵 |
| `pf14_v210.mov` | v210（4:2:2 10bit） | 標準の絵 |
| `pf15_ffv1_yuv420p12.mkv` | FFV1 4:2:0 12bit | 標準の絵 |
| `pf16_raw_bayer_rggb8.nut` | ベイヤー（カメラの生データの並び） | Decode Mode に `swscale` が付く。色は標準の絵。輪郭に色の付いたギザギザ（正常） |

### video\nvdec（GPU デコードの 1 本）

3840×2160・60 コマ/秒・5 秒（コマ 0〜299）・440Hz の音。

| ファイル | 経路 | 正しい結果 |
|---|---|---|
| `h264_4k60_8bit.mp4` `hevc_4k60_8bit.mp4` | `NVDEC` | 標準の絵。60fps で止まらず動く |
| `hevc_4k60_10bit.mp4` `av1_4k60_10bit.mp4` | `NVDEC` | 同じ。動画情報が 10bit |
| `hevc_4k60_yuv444.mp4` `hevc_4k60_yuv444_10bit.mp4` | `NVDEC`（RTX 20 以降） | 標準の絵。色の境目がにじまない。60fps |
| `hevc_4k60_yuv422_10bit.mp4` `h264_4k60_yuv422_10bit.mp4` `h264_4k60_10bit.mp4` | RTX 50 は `NVDEC`、ほかは `CPU (FFmpeg)` | 標準の絵。CPU のときは 60fps に届かないことがある |

GPU と CPU で絵が同じかは、環境変数 `CUDA_VIEWER_NVDEC_EXT=0` を付けて起動すると CPU で開くので、同じコマを画像保存して比べる。

AV1 の素材は RTX 40 以降でだけ作れる。

### video\tiles（タイル分割）

24 コマ/秒・4 秒（コマ 0〜95）・音なし。経路は `NVDEC Tiled ×N`。**1 枚の標準の絵に見えて、タイルの継ぎ目（縦の中央、2×2 は横の中央も）に線・段差・コマのずれが無い**こと。
動く斜め線が継ぎ目でつながっているかを見る。

| ファイル | 中身 | 正しい結果 |
|---|---|---|
| `tiles_2x1_7680x4320_8bit.mp4` | 8K・左右 2 枚 | 24fps |
| `tiles_2x2_15360x8640_8bit.mp4` | 16K・2×2 | 24fps |
| `tiles_2x2_15360x8640_10bit.mp4` | 同じ・10bit | 24fps。動画情報が 10bit |
| `tiles_2x2_16384x12288_8bit.mp4` | 16384×12288・2×2 | RTX 4080 SUPER で 24fps がほぼ上限（NVDEC 約 91%） |

### video\broken_tail・broken_tail_more（壊れた動画）

入れ物は正常で、中の一部のコマだけがデコードできない動画。1kHz の音（`…_hevc_1080p60…`・`broken_all_…` は音なし）。
どれも、**止まらない・固まらない・落ちない**こと。「最後に出るコマ」はスライダーのコマ番号（左上の数字も同じ）。スライダーの終わりは 599 のまま。

| ファイル | 中身 | 最後に出るコマ → その次 |
|---|---|---|
| `source_4k60_600f.mp4` | 正常（比べる元） | 599 → 0 |
| `source_tiles2x1_600f.mp4` | 正常・2×1 タイル | 599 → 0 |
| `source_hevc_1080p60_60f.mp4` | 正常・60 コマ | 59 → 0 |
| `broken_tail_4k60_600f.mp4` | 最後の 10 コマが壊れている | 589 → 0 |
| `broken_tail_tiles2x1_600f.mp4` | 同じ・2×1 タイル | 589 → 0 |
| `broken_all_hevc_1080p60_60f.mp4` | 全部のコマが壊れている | 「デコードできるフレームがありません」を出して、再生しない |
| `broken_all_hevc_4k60_600f.mp4` | 同じ・4K 600 コマ | 同上（準備中のまま止まらない） |
| `broken_tail_h264_10bit_1080p60_600f.mp4` | 終わりが壊れている・B フレームあり・CPU の経路（RTX 50 は NVDEC。終わりのコマの番号は変わってよい） | 588 → 592 → 0 |
| `broken_tail_h264_422_10bit_1080p60_600f.mp4` | 同じ・4:2:2 10bit | 588 → 592 → 0 |
| `broken_tail_h264_bf_4k60_600f.mp4` | 同じ・NVDEC | 588 → 592 → 0 |
| `broken_tail_hevc10_bf_4k60_600f.mp4` | 同じ・HEVC 10bit・NVDEC | 588 → 590 → 0 |
| `broken_tail_h264_bf_tiles2x1_600f.mp4` | 同じ・左右で残るコマが違う | 588 → 0（左右がずれた絵は出さない） |
| `tiles2x1_mixed_delay_600f.mp4` | **正常**。左右でデコーダの遅れが違う | 599 → 0。左右がずれない・飛ばない。途中で ▶\| を押すと 599 になる（元の位置へ戻らない） |
| `broken_mid_tile1_tiles2x1_600f.mp4` | 右のタイルの 300〜304 だけ壊れている | 299 → 305 と飛ぶ。305〜359 は**右半分が崩れるのが正常**（壊れたコマを元に作られるため）。360 で戻り、最後は 599 → 0 |

- 範囲の終わりへのボタン（▶|）・コマ送り・書き出しをしたときの結果と、ログの見方は `tools/broken_tail/README.md`。
- 「588 → 592」の番号は、CPU のデコーダで数えたもの。

## ファイル

- `make_data.py`: 全部の生成。組ごとの `group_*` に `Item(名前, 1 枚の MB, 説明, 作る関数)` を足せば増える
- `big_images.py`: 大きい 1 枚（メモリに全部を置かずに書く）
- `_run.bat`: Python を探して `.venv` を用意し、`make_data.py` を呼ぶ（`make_*.bat` の共通部分）
