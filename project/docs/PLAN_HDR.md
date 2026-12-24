# HDR 対応の計画と現状

更新 2026-12-25。方針: **HDR 素材だけ RGBA16F のルートを通す。SDR（RGBA8 / RGBA16）は変えない。**
モニターへの出力（表示モード・canvas・切り替え）と検証の結果は `RENDER_CORE.md` 1.5。ここは素材の読み方・制限・今後。

## 1. 段階

| 段階 | 内容 | 状態 |
|---|---|---|
| 1 | PQ / HLG の動画を RGBA16F（リニア）で持ち、SDR に圧縮して表示・保存・書き出し | 済み（2026-12-24） |
| 2 | HDR モニターへの出力（「モニターに合わせる」「そのまま」「SDR で表示」） | 済み（2026-12-25） |
| 3 | EXR などの浮動小数を RGBA16F で持つ。露出調整 | 未着手 |
| 4 | HDR のままの書き出し（BT.2020 / PQ）、HDR 素材の画像処理 | 未着手 |

## 2. 作り

```
デコード（P010 / CPU のプレーン）
 → 入力  frames_.in()   RGBA16F（BT.2020 のリニア、1.0 = 203 nit）
     ├ 表示: display_view_rgba16f_kernel（縮小 → SDR に圧縮するか HDR 用の値にする → 表示ツール）
     └ 要るコマだけ: hdr_to_sdr16_kernel → 処理後 frames_.proc()  RGBA16（SDR）
          → 画像保存・書き出し・ヒストグラム・スポイト（SDR の 10bit 経路のカーネルをそのまま使う）
```

- 色の計算は `cuda_kernels/hdr_color.h` の 1 か所。カーネルとホストで共用する。
- HDR と見なす条件（`VideoEngine::wantsHdr`）: 伝達特性が PQ か HLG、9bit 以上、浮動小数でない、透明度が無い。
- 処理後を RGBA16 のまま残すので、`bool rgba16_` は HDR 素材でも true（後段から見れば 10bit 経路）。違うのは入力の形式だけ（`hdr_`）。
- 圧縮（`hdrFit`）: BT.2390 の EETF を RGB の最大値にかけ、3 色に同じ倍率（色相を保つ）。縮める先は、SDR なら 203 nit、
  「モニターに合わせる」ならモニターの最大。その後 BT.709 の色へ直す（SDR でははみ出しを切り、HDR では負の値のまま残す）。
- 素材の最大の明るさ: MaxCLL → 作ったモニターの最大 → 1000 nit の順。どちらも入れ物（mp4 / mkv）のものを先に、無ければ映像の中のもの
  （HEVC / H.264 の SEI、AV1 の metadata OBU）を使う。`*_cuvid` はこの情報をコマに付けないので、開くときに最初の映像のパケットから
  自分で読む（`src/videoprocess/common/hdr_light.h`、`decode_thread::read_hdr_light`）。HLG は 1000 nit。
  どこから取ったかはログの `[decode] HDR 素材` に出る。
- VRAM は 10bit の SDR と同じ（1 画素 8 バイト × 2 枚）。

| コード | 役割 |
|---|---|
| `cuda_kernels/hdr_color.h` | 色の式（リニア化・圧縮・SDR / HDR の値） |
| `cuda_kernels/hdr_sdr.cu`、`decode_10bit.cu`・`decode_cpu.cu`・`display_view.cu` の `*_rgba16f_*` | 上の図のカーネル |
| `src/videoprocess/common/hdr_light.h`、`decode_thread::set_color_info` | 素材が HDR か・最大の明るさ |
| `src/qmlui/engine/videoengine*`（`wantsHdr`・`ensureSdr`・`setHdrOut`） | どの道を通すか・出し方 |
| `src/qmlui/present/`（`dxgiswapchain`・`hdrdisplay`・`presenthost`） | モニターへの出力（`RENDER_CORE.md` 1.5） |

## 3. 開ける HDR 動画と制限

実機で確かめたのは `tools/test_hdr` の素材（PQ・HLG、HEVC / AV1、4:2:0 / 4:2:2、タイル、16K）。ほかは作りからの見込み。

| 動画 | 見え方 |
|---|---|
| HDR10・HLG | 正しく出る |
| HDR10+、HDR10 / HLG と互換の Dolby Vision（8.1・8.4。iPhone は 8.4） | HDR10 / HLG として出る。コマごとの明るさの情報は使わない |
| ProRes などの PQ / HLG | 出る（CPU デコード） |
| Dolby Vision プロファイル 5 | **色が崩れる**（専用の色形式。見分けていない） |
| PQ / HLG の印が無いファイル | SDR と見なすので眠い絵になる |
| Log 素材（S-Log3 など）、透明度つきの PQ / HLG | HDR として扱わない |

- 画像処理（補正・ぼかし・ソーベル）は HDR 素材にはかからない。情報欄の画素形式に「画像処理なし」と出る。
- 書き出しは SDR（BT.709）。
- スポイト・ヒストグラム・ゼブラは圧縮した後の SDR の値。
- BT.2020 以外の原色（P3 など）の PQ 素材も BT.2020 として扱う（色が少し濃く出る）。

## 4. 切るとき

環境変数 `CUDA_VIEWER_HDR=0` で以前の動作（PQ / HLG の値を SDR として出す）に戻る。HDR モニターへの出力だけを止めるなら、表示モードを「SDR で表示」に。

## 5. 確かめたこと

- 画像保存した値（SDR）: `tools/test_hdr` の 9 本が期待値と一致（差の最大 1.2 / 255、許容 3）。SDR の 8bit・10bit の 2 本を含む（2026-12-25）。
- 素材の最大の明るさの読み取り: HEVC の mp4 / mkv / ts、H.264 の mp4、AV1 の mp4 / mkv。壊れたデータ 20 万通りで範囲の外を読まない。
- SDR 用のカーネルは、HDR 対応の前と同じ PTX。
- モニターへの出力・切り替え・16K の速さ: `RENDER_CORE.md` 1.5。

まだ: 書き出し（SDR に圧縮）の実機確認、市販のカメラ・スマートフォン・配信の HDR 動画、32K の HDR の速さ。

## 6. 候補

| 候補 | 要る場面 | 手間 |
|---|---|---|
| PQ / HLG として開く（手動の切り替え） | 印が落ちたファイル | 小 |
| Dolby Vision プロファイル 5 を見分けて知らせる | 崩れた色を黙って出さない | 小 |
| UI の白・モニターの最大を手で決める | Windows の値が合わないモニター | 小 |
| 「そのまま」のときだけパネルを濃くする | 明るい映像の上の文字 | 小 |
| 段階 4（HDR のままの書き出し） | タイル動画を HDR のまま作る | 中〜大 |
| 段階 3（EXR など） | CG・HDR 画像 | 中 |
