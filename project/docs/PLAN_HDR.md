# HDR 対応の作りと現状

更新 2026-12-27。段階 1〜4 と Dolby Vision プロファイル 5 まで終わり、HDR 対応は一区切り。方針: **HDR 素材だけ RGBA16F のルートを通す。SDR（RGBA8 / RGBA16）は変えない。**
モニターへの出力（表示モード・canvas・切り替え）と検証の結果は `RENDER_CORE.md` 1.5。ここは素材の読み方・制限・今後。

## 1. 段階

| 段階 | 内容 | 状態 |
|---|---|---|
| 1 | PQ / HLG の動画を RGBA16F（リニア）で持ち、SDR に圧縮して表示・保存・書き出し | 済み（2026-12-24） |
| 2 | HDR モニターへの出力（「モニターに合わせる」「そのまま」「SDR で表示」） | 済み（2026-12-25） |
| 3 | HDR のままの書き出し（PQ は PQ、HLG は HLG。`ENCODE_CORE.md` 4.1.1） | 済み（2026-12-26） |
| 4a | HDR 素材の画像処理: 補正（画像補正・色補正・トーンカーブ）。表示・保存・書き出し・ヒストグラム・スポイト・比較表示に入る | 済み（2026-12-26） |
| 4b | 同: ガウシアン（ぼかし・シャープ化）・ソーベル・平均化 | 済み（2026-12-26。`IMG_PROCESS_CORE.md` 5.5） |
| 4c | 「モニター」タブ（素材の種類・色域・ピーク輝度・トーンマッピングなどの手動）、Dolby Vision プロファイル 5、8bit の PQ / HLG | 済み（2026-12-27） |
| 4d | Log 素材（S-Log3）と LUT（8 節） | 済み（2026-12-28） |
| 5 | EXR などの浮動小数を RGBA16F で持つ。露出調整 | 未着手 |

## 2. 作り

```
デコード（P010・NV12 / CPU のプレーン）
 → 入力  frames_.in()   RGBA16F（BT.2020 のリニア、1.0 = 203 nit）
 → 処理後 frames_.proc() RGBA16F（変換しながら補正をかけて書く。IMG_PROCESS_CORE.md 5.6）
     ├ 書き出し（元の動画に合わせる）: encode_rows_rgba16f_to_p010_kernel（PQ / HLG に戻す）→ NVENC
     ├ 表示: display_view_rgba16f_kernel（縮小 → SDR に圧縮するか HDR 用の値にする → 表示ツール）
     ├ ヒストグラム: calc_histogram_rgba16f_kernel、スポイト: 1 画素を CPU で（どちらも SDR に圧縮した値）
     └ 画像保存・書き出し（SDR にする）のコマだけ: hdr_to_sdr16_kernel → frames_.sdr() RGBA16（終わったら放す）
```

- 色の計算は `cuda_kernels/hdr_color.h` の 1 か所。カーネルとホストで共用する。
- HDR と見なす条件（`VideoEngine::wantsHdr`）: 伝達特性が PQ か HLG、浮動小数でない、透明度が無い。ビット数は問わない（8bit も RGBA8 を通さず、直接リニアにする）。
- `bool rgba16_` は HDR 素材でも true（1 画素 8 バイトの 10bit 経路）。画素の読み方が違う所は `hdr_` で分ける。
- 圧縮（`hdrFit`）: BT.2390 の EETF（既定）か Spline を RGB の最大値にかけ、3 色に同じ倍率（色相を保つ）。縮める先は、SDR なら 203 nit、
  「モニターに合わせる」ならモニターの最大。その後 BT.709 の色へ直す（SDR でははみ出しを収めるか切り、HDR では負の値のまま残す。`RENDER_CORE.md` 1.9）。
- **素材の種類を手で選ぶ**（`SourceKind`。「モニター」タブ）: 自動 / SDR / PQ / HLG / Log（8 節）。印が無い・間違っている動画用で、今のファイルだけ（別のファイルを開くと自動に戻る。
  デコード設定などで同じファイルを開き直したときは残す）。8bit でも選べる（浮動小数・透明度つきの画像だけ選べない: `VideoEngine::canBeHdr`）。
  - 開くときに書いてあったままの値を `DecodeInfo::tag`（`SourceTag`）に控え、`decode_thread::apply_source_kind` が `SourceColor::resolve` で変換・表示・書き出しの使う値（`DecodeInfo::color`）を作る。どちらも `source_color.h`。
    変換のカーネルは毎コマその値を見るので、開き直さずに切り替わる（止まっていれば `VideoEngine::rerender` が変換からやり直す）。
  - 印が HDR でないものを PQ / HLG として読むときは、行列は BT.2020、原色は P3 と書いてなければ BT.2020 とみなす。
- **色の範囲を手で選ぶ**（`SourcePrim`。同じタブ）: 自動 / BT.709 / P3 / BT.2020。扱いは素材の種類と同じ（今のファイルだけ、開き直さずに切り替わる）。8bit でも選べる。
  - 選んだ値は `SourceColor::primaries` に入り、HDR の読み込み（`hdrPrim`）・SDR の表示（`sdrPrim`）・SDR のエンコードの印が使う。
  - YUV の行列は別のもの。行列の印が無い素材で BT.2020 を選んだときだけ、行列も BT.2020 とみなす。
- 圧縮の基準は、既定では毎コマ測った最大（`RENDER_CORE.md` 1.6）。「動画全体」にすると次の値。
- 素材の最大の明るさ: MaxCLL → 作ったモニターの最大 → 1000 nit の順。どちらも入れ物（mp4 / mkv）のものを先に、無ければ映像の中のもの
  （HEVC / H.264 の SEI、AV1 の metadata OBU）を使う。`*_cuvid` はこの情報をコマに付けないので、開くときに最初の映像のパケットから
  自分で読む（`src/videoprocess/common/hdr_light.h`、`decode_thread::read_hdr_light`）。HLG は 1000 nit。
  どこから取ったかはログの `[decode] HDR 素材` に出る。
- 原色: 素材の印に従い、P3・BT.709 なら読み込むときにリニアで BT.2020 へ直す（`hdrPrimTo2020`）。印が無ければ BT.2020 とみなす。
- VRAM は 10bit の SDR と同じ（1 画素 8 バイト × 2 枚）。画像保存と SDR での書き出しの間だけ 1 枚増える。

| コード | 役割 |
|---|---|
| `cuda_kernels/hdr_color.h` | 色の式（リニア化・圧縮・SDR / HDR の値） |
| `cuda_kernels/half4.cuh` | RGBA16F の 1 画素の詰め方・開き方 |
| `cuda_kernels/hdr_grade.h`・`proc_hdr.cu`、`ProcParams::hdrGrade` | 補正の式とカーネル |
| `cuda_kernels/hdr_sdr.cu`、`histogram_10bit.cu`、`decode_10bit.cu`・`decode_cpu.cu`・`display_view.cu` の `*_rgba16f_*` | 上の図のカーネル |
| `src/videoprocess/common/source_color.h`、`decode_thread::set_hdr_info`・`apply_source_kind` | 素材が HDR か・原色（書いてあったままの値と、使う値） |
| `src/videoprocess/common/hdr_light.h` | 映像の中の明るさの情報・伝達特性 |
| `src/videoprocess/common/nal_units.h` | HEVC / H.264 のパケットを NAL に分ける（`hdr_light.h` と `dovi_rpu.h` で共用）。MV-HEVC の層を抜く（`DECODE_CORE.md` 4.2） |
| `src/videoprocess/encode/save_encode.cpp`（`set_color_tags`・`copy_light_info`） | 書き出す動画の印と明るさの情報 |
| `src/qmlui/engine/videoengine*`（`wantsHdr`・`ensureSdr`・`setHdrOut`） | どの道を通すか・出し方 |
| `src/qmlui/present/`（`dxgiswapchain`・`hdrdisplay`・`presenthost`） | モニターへの出力（`RENDER_CORE.md` 1.5） |

## 3. 開ける HDR 動画と制限

実機で確かめたのは `tools/test_hdr` の素材（PQ・HLG、HEVC / AV1、4:2:0 / 4:2:2、タイル、16K）。ほかは作りからの見込み。

| 動画 | 見え方 |
|---|---|
| HDR10・HLG | 正しく出る |
| HDR10+、HDR10 / HLG と互換の Dolby Vision（8.1・8.4。iPhone は 8.4） | HDR10 / HLG として出る。コマごとの明るさの情報は使わない |
| ProRes などの PQ / HLG | 出る（CPU デコード） |
| Dolby Vision プロファイル 5（HEVC 10bit、NVDEC） | コマごとの補正を読んで、普通の HDR として出す（6 節） |
| 互換の無い Dolby Vision の、ほかの形（AV1 のプロファイル 10、CPU デコードなど） | **色が崩れる**（専用の色形式）。開いたときと「モニター」タブで知らせる（入れ物の設定を見る: `SourceTag::dvOnly`。設定の無い生のストリームは見分けられない） |
| 放送の HLG（映像の印は SDR の BT.2020 で、SEI 147 に HLG と書くもの） | HLG として出る（`hdr_light.h` の `preferredTrc`。HEVC / H.264） |
| Dolby Vision 8.x で、映像に色の印が無いもの | 互換の番号から HDR10 / HLG と分かる（`set_hdr_info`） |
| 8bit の PQ / HLG（一部のカメラの HLG） | HDR として出る。階調が少ないので、なだらかな所に縞が見えることがある（素材の限界） |
| 信号が 100% を超える HLG（カメラの撮影のまま） | 100%（1000 nit）で頭打ち |
| PQ / HLG の印が無いファイル | SDR と見なすので眠い絵になる |
| Log 素材（S-Log3） | 「素材の種類」を Log にすると出る（8 節。ファイルに印が無いので、自動では見分けられない） |
| 透明度つきの PQ / HLG | HDR として扱わない |

- 画像処理をかけて HDR のまま書き出すと、MaxCLL / MaxFALL は書かない（素材の値は正しくなくなる）。作ったモニターの情報は残す。
- 書き出しは HDR のまま（既定）か SDR。HDR のままは HEVC / AV1 の 10bit だけ（`ENCODE_CORE.md` 4.1.1）。
- スポイト・ヒストグラム・ゼブラは圧縮した後の SDR の値。
- 扱う原色は BT.2020・P3・BT.709。劇場用の P3（SMPTE 431。白が違う）は普通の P3 として扱い、ほかの原色は BT.2020 とみなす。
- P3 や BT.2020 の **SDR** 素材は、モニターの HDR がオンなら広い色のまま、オフなら BT.709 に直して出す（`RENDER_CORE.md` 1.8・1.9）。書き出しには素材と同じ原色の印を付ける。

## 4. 切るとき

環境変数 `CUDA_VIEWER_HDR=0` で以前の動作（PQ / HLG の値を SDR として出す）に戻る。HDR モニターへの出力だけを止めるなら、表示モードを「SDR で表示」に。

## 5. 確かめたこと

- 画像保存した値（SDR）: `tools/test_hdr` の 9 本が期待値と一致（差の最大 1.2 / 255、許容 3）。「ピーク輝度」は「動画全体」で（「シーンごと」だと期待値と変わる。その後に足した「色域外の色」は「クリップ」、「トーンマッピング」は「BT.2390」で比べる）。SDR の 8bit・10bit の 2 本を含む（2026-12-25）。
- 素材の最大の明るさの読み取り: HEVC の mp4 / mkv / ts、H.264 の mp4、AV1 の mp4 / mkv。壊れたデータ 20 万通りで範囲の外を読まない。
- SDR 用のカーネルは、HDR 対応の前と同じ PTX。
- モニターへの出力・切り替え・16K の速さ: `RENDER_CORE.md` 1.5。
- 書き出し（HDR のまま・SDR にする）: `ENCODE_CORE.md` 4.1.1。
- 補正（計算だけ、2026-12-26）: 何もしない補正を目盛りに通した往復のずれは 10bit PQ の 0.02 段（ログは 0.1 段）。
  スライダーを ±20〜50 動かしたとき、43 nit の動きは SDR とほぼ同じ。灰色の明暗は逆転しない。
- 補正（実機、2026-12-26）: `pq_chart_4000` を補正して AV1 で書き出し、期待値と比べた差は、初期値のままで 0.34、
  明るさ 20・コントラスト 20・彩度 120 で 0.52（1023 段）。3 つの表示モードの見え方も正常。
  16K 60fps の再生と、16K の書き出しも 60fps 以上（`IMG_PROCESS_CORE.md` 5.5、`ENCODE_CORE.md` 10）。
- 読みながらかける形にした後の書き出しも、期待値との差は同じ 0.52。SDR 10bit の補正は、画面の画素が期待値と 0.7 / 255 以内（2026-12-26）。
- 書き出し（2026-12-26、補正を変換とまとめた後）: HDR のまま 0.49、SDR にする 0.53、ガウシアンを入れた HDR 0.34（どれも 1023 段）。
- ぼかし・シャープ・輪郭・平均化の見た目（PQ）と、再生中の速さ重視（HLG・16K PQ）: `IMG_PROCESS_CORE.md` 5.5・5.7。
- 変換しながら全画素に補正する形（品質）で、16K 60fps を保つ。比較表示も ON で同じ（2026-12-26。`IMG_PROCESS_CORE.md` 5.6）。
- Dolby Vision の見分け（実機、2026-12-27）: 作ったサンプル（`make_hdr.py` の `dv5_chart`・`dv81_chart`・`dv84_chart`）で、知らせは当時未対応だったプロファイル 5 だけに出た。
- Dolby Vision プロファイル 5（実機、2026-12-27）: `dv5_rpu` の 3 つの区間が `pq_chart_1000` と同じ見え方。再生・逆再生・シークで、色が崩れるコマが無い。
- 素材の種類・色の範囲・モニターの最大の明るさの手動（実機、2026-12-27）: 再生中も一時停止中もすぐ切り替わり、別のファイルを開くと自動に戻る。
- 8bit の PQ / HLG（実機、2026-12-27）: `hlg_chart_8bit`・`pq_chart_8bit` が 10bit 版と同じ見え方。SDR 8bit の素材の種類を再生中に PQ → 自動と切り替えて、元に戻る。
  計算では、全部の色が 10bit 版と 1.2 段以内（PQ の 255 段で）。NVDEC と CPU デコードの式の差は 0.005 段以下。SDR と 10bit のカーネルの命令は変更前と同じ。

まだ: 8bit の PQ / HLG の速さ（16K）、トーンカーブの実機確認、HDR の書き出しのマルチ GPU・大きい解像度、P3 の原色の素材、市販のカメラ・スマートフォン・配信の HDR 動画、32K の HDR の速さ。

## 6. Dolby Vision プロファイル 5

色が専用の形式（IPT-PQ-c2）で、元の色に戻す補正（RPU）がコマごとに映像の中に入っている。読んで、普通の HDR と同じ BT.2020 のリニア（RGBA16F）にする。
その後（補正・圧縮・保存・書き出し）は PQ の素材と同じ。

| 所 | 役目 |
|---|---|
| `src/videoprocess/common/dovi_rpu.h` | パケットから RPU（HEVC の NAL 62）を読む。区間ごとの補正・行列・素材の最大の明るさ |
| `cuda_kernels/dovi_color.h` | 色の式（補正 → 行列 → PQ → 行列 → BT.2020）。カーネルとホストで共用 |
| `nvgpudecode::read_dovi` / `attach_dovi` | デコーダへ送る前に読み、出てきたコマに pts で付ける（`VideoFrame::dovi`） |
| `decode_rows_p010_dovi_to_rgba16f_kernel` | 変換。読み方は `decode_rows.cuh` のまま、色の計算だけ違う |
| `SourceColor::dovi` | この読み方をするか（`SourceTag::dvReadable` で、素材の種類が自動か PQ のとき） |

- 対応: HEVC 10bit の 1 本の映像を NVDEC で読むとき。RPU の読めないコマは前のコマの補正、最初から無ければ標準の行列だけで出す。
- 使わない: 場面ごとの明るさの指示（L1・L2・L8）。モニターへの圧縮は、ほかの HDR と同じ方法。Dolby の認証を受けた機器とは、明るさの出方が同じにならない。
- 画像補正は変換の後にかける（変換しながらの形は無い）。
- 計算の確認（2026-12-27、ホスト）: `dv5_rpu` の 3 つの区間の 28 色ずつを、`pq_chart_1000` の値と libplacebo の結果と比べ、どちらとも 84 のうち 74 が 4 / 1023 段以内。
  残りは BT.2020 の純色など（ほぼ 0 nit の成分がずれる）。RPU の読み取りは、壊れたデータ 330 万通りで範囲の外を読まない。
- 実機の表示: 5 節。まだ: 本物の配信素材、速さ。

## 7. 候補

| 候補 | 要る場面 | 手間 |
|---|---|---|
| UI の白を手で決める | Windows の値が合わないモニター | 小 |
| 「そのまま」のときだけパネルを濃くする | 明るい映像の上の文字 | 小 |
| 段階 5（EXR など） | CG・HDR 画像 | 中 |
| 100% を超える HLG を切らない | カメラの撮影データをそのまま見る | 小 |
| 色域の広い SDR 素材の画像保存に、色域の情報を付ける | P3 / BT.2020 の SDR 動画 | 小〜中 |

## 8. Log 素材と LUT

カメラの Log 撮影（今は S-Log3 だけ）を、普通の見え方にして出す。「素材の種類」で Log を選んだときだけ働き、ほかの素材の道とカーネルは変えない。

```
LUT なし: Log の信号 → 反射率 × 露出 → BT.2020 → 見た目の明るさ（リニア、1.0 = 203 nit）→ RGBA16F（以降は PQ の素材と同じ。hdr_ の道）
LUT あり: Log の信号（露出があれば反射率に戻して掛ける）→ .cube の表 → SDR なら RGBA16（以降は 10bit の SDR と同じ）、PQ / HLG ならリニア → RGBA16F
```

- **明るさ**: 反射率 100% = 203 nit。間は HLG と同じ OOTF（γ 1.2）で、18% グレーが 26 nit（BT.2408 の値）。掛けないとコントラストの低い絵になる。
- **素材の最大**（「ピーク輝度」が「動画全体」のとき）: 4000 nit × 露出（18% グレーの約 6 段上。カメラが飽和するあたり）。「シーンごと」は、ほかの HDR と同じく測る。
- **行列とレンジ**はファイルの印のまま（カメラは普通 BT.709 と書く）。10bit の 940 を超える信号（109% まで）も切らずに使う。
- **LUT のレンジ**: `.cube` には、0..1 が 64..940（ビデオ）か 0..1023（フル）かが書かれていない。既定はビデオで、合わないときに切り替える。フルのときは入力も出力も 0..1023。
- **LUT の範囲**: 3D だけ（一辺 129 まで）。1D と 1D ＋ 3D は断る。補間は四面体（FFmpeg の `lut3d` の tetrahedral と同じ値）。
- **色域**は LUT なしのときだけ使う（LUT は、自分が受け取る色域を前提に作られている）。
- **設定の持ち方**: 種類・露出は今のファイルだけ。「次のファイルにも使う」の間は次のファイルにも残す（アプリを閉じると戻る）。形式・LUT・LUT の出力とレンジは ini に残す。
- **書き出し**: 「色」が HDR（PQ）/ SDR / S-Log3 のまま、になる。「のまま」は、露出と画像処理を入れた後に元の曲線・色域・行列へ戻した 10bit で、伝達特性の印は付けない（決まった番号が無い）。
  LUT の結果が SDR なら普通の SDR 素材、PQ / HLG ならその HDR 素材として書き出す。
- 画像補正は変換の後にかける（変換しながらの形は無い）。LUT が SDR のときは SDR の補正、ほかは HDR の補正。

| 所 | 役目 |
|---|---|
| `cuda_kernels/log_color.h` | 曲線・色域の行列・表の引き方・1 画素の変換と逆変換。選べる形式の表 `kLogFormats` |
| `decode_rows_p010_log_kernel`・`decode_rows_nv12_log_kernel`・`cpu_log_kernel` | 変換（NVDEC の 10bit / 8bit、CPU デコード） |
| `encode_rows_rgba16f_to_log_p010_kernel` | Log のままの書き出し（`encode_keep_log`） |
| `src/imageprocess/cube_lut.*`、`CUDA_ImageProcess::log_lut_table` | `.cube` を読む、GPU に置く |
| `SourceColor::log`・`logOut`、`VideoEngine::wantsLog`・`logArgs` | どの道を通すか・カーネルへ渡す値 |

- **形式を足すとき**（V-Log・C-Log3・Apple Log など）: `log_color.h` の `LogCurve`・`logToScene`・`logFromScene`、`LogGamut`・`logGamutXy`、`kLogFormats` に足すだけ。画面と ini は表から作る。
- 計算の確認（2026-12-27、ホスト）: S-Log3 の公表値（10bit の 95 / 420 / 598 = 0 / 18 / 90%）と一致。作ったサンプル（`slog3_chart` の 10bit・8bit・4:2:2）の 28 色が期待値と 0.1 / 255 以内、灰色は
  `pq_chart_4000` と 0.3 / 255 以内。Log に戻す式の往復は 10bit の 1 段の 100 分の 1 以下。LUT は FFmpeg の `lut3d` と 1 / 65535 以内。壊れた `.cube` 30 万通りで範囲の外を読まない。既存のカーネルの命令は変更前と同じ。
- 実機（2026-12-28、RTX 5000 Ada × 2）:
  - 画像保存した値: `slog3_chart` の 10bit・8bit・4:2:2 が期待値と 1.0 / 255 以内（`check_shot`）。LUT（SDR・ビデオ）＋ 露出 −1 段の画面は 0.5 / 255 以内。
  - 書き出し: LUT 入りの SDR は書き出し前の画面と 1 / 255 以内、HDR（PQ）は計算した値と 1.3 / 255 以内、「S-Log3 のまま」は元の素材と画面の値が同じ。
  - 実写（8bit の S-Log3）: 露出 −1.5 段と LUT で自然な見え方。空に色の段差が出る（8bit の刻みがコントラストで広がるため。素材の限界）。
  - 速さ: 16K 60fps（AV1 10bit、2 × 2）で Log ＋ LUT が 60fps。Decompress 1.12 ＋ Convert 5.59 ＋ Display 3.43 = 約 10.1ms で、余裕は小さい。
    測り始めは、「自動」でも Log でも 30fps になる区間があった。そのときメモリのクロックは 5001 MHz（公称は約 9000 MHz）で、原因は決めきれていない
    （60fps に戻った後は Compress が 2.45 → 1.43ms、デコードの上限が 76 → 95fps になり、Convert は変わらなかった）。
- 見直し（2026-12-28）: 入力の範囲が極端に狭い `.cube` は断る（表の位置の計算があふれる）。露出の値は `SourceColor::logGain`、元の Log に戻せるかは `logRestorable()` の 1 か所で決める。
- まだ: 市販の LUT、LUT の PQ / HLG 出力とフルのレンジの実機、16K での LUT なしの Log。
