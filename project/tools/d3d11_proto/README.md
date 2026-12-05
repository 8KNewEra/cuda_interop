# d3d11_proto — 移行の 0 段階の試作

本体（cuda_interop）は変えずに、NVDEC → CUDA → D3D11 の表示の形を確かめる小さなプログラム。

確かめること

1. Qt Quick を D3D11 の RHI（QQuickRenderControl ＋ QQuickGraphicsDevice::fromDeviceAndContext）で、本体と同じ自前のフリップ型スワップチェーン（バッファ 2 枚・待ち行列 1 枚・待機ハンドル）へ描けるか
2. CUDA で全解像度（既定 15360×8640）の元画像を画面の大きさへ縮小して D3D11 のテクスチャへ書き、QML の中の映像として出すまでの時間。毎 vblank（240Hz なら 4.17 ms）に収まるか
3. CUDA と D3D11 の順番の取り方
   - `--mode map`: `cudaGraphicsD3D11RegisterResource` で登録して毎コマ map → 書く → unmap（順番はドライバが守る）
   - `--mode fence`: テクスチャを NT ハンドルで共有して `cudaImportExternalMemory`。順番は D3D11 の共有フェンス 2 本（`cudaImportExternalSemaphore`）で GPU の上で取る

## 1 コマの流れ

```
待機ハンドルで起きる（前の絵が画面に出た）
 → CUDA: 元画像に模様を描く（デコードの書き込みの代わり）→ 面積平均で縮小 → 画面用テクスチャ（3 枚の輪の slot = frame % 3）
 → D3D11: （fence なら CUDA の書き終わりを待つ）→ Qt Quick が canvas へ描く（映像 ＋ 動く目印 ＋ 数値）
 → canvas をバックバッファへ写す →（fence なら読み終わりを合図）→ Present(1, 0)
```

画面用テクスチャの大きさは、窓の大きさ（ピクセル）に元画像の縦横比を保って収まる大きさ。映像は 1:1 で真ん中に出る。

## ビルド

1. Qt Creator で `tools/d3d11_proto/d3d11_proto.pro` を開く（本体と同じ Qt 6.9 MSVC2022 64bit のキット）
2. Release でビルド。CUDA は本体の `3rdparty/` を使い、`cudart64_13.dll` は exe の横へコピーされる

ファイル

| ファイル | 中身 |
|---|---|
| `src/main.cpp` | 起動（D3D11 の RHI を選ぶ・引数・窓） |
| `src/protooptions.*` | 起動の引数 |
| `src/protowindow.*` | 窓と 1 コマの流れ・計測 |
| `src/d3dswapchain.*` | D3D11 のデバイスとフリップ型スワップチェーン（本体の dxgiswapchain と同じ作り） |
| `src/cudadisplay.*` | CUDA の元画像と画面用テクスチャ 3 枚、map / fence の順番の取り方 |
| `src/proto_kernels.*` | 模様と縮小のカーネル |
| `src/quickscene.*` | QQuickRenderControl（D3D11）と QML |
| `src/videotex.*` | QML の映像（D3D11 のテクスチャを QRhiTexture で包んで描く。RGBA16F もそのまま） |
| `src/gputimer.*` | D3D11 の GPU 時間（timestamp クエリ） |
| `src/framelog.*` | CSV とまとめ |
| `qml/main.qml` | 画面 |

## 起動の引数

| 引数 | 既定 | 意味 |
|---|---|---|
| `--src WxH` | 15360x8640 | 元画像の大きさ |
| `--fmt rgba8\|rgba16` | rgba8 | 元画像の形式（16bit は 8 バイト/画素） |
| `--disp rgba8\|rgba16f` | 元画像に合わせる | 画面用テクスチャの形式 |
| `--mode map\|fence` | map | CUDA と D3D11 の順番の取り方 |
| `--static` | （毎コマ描く） | 元画像を最初の 1 回だけ描く（縮小だけの時間を見る） |
| `--secs N` | 20 | N 秒で終わる（0 なら Esc まで） |
| `--warmup MS` | 2000 | まとめから除く起動直後の時間 |
| `--win WxH` | 1920x1080 | 最初の窓の大きさ（論理ピクセル） |
| `--fullscreen` | | 枠なし全画面で始める（F11 で切り替え） |
| `--bits 8\|10` | 10 | スワップチェーンの形式 |
| `--csv PATH` | proto_frames.csv | 1 コマ 1 行の記録。まとめは `*_summary.txt` |

Qt Creator では「プロジェクト → 実行 → コマンドライン引数」に書く。CSV とまとめは作業フォルダ（既定はビルドフォルダ）にできる。終わるとまとめが出力にも出る。

## 測る順番（例）

240Hz のモニターで、全画面（`--fullscreen`）と窓の両方。1 つずつ `--csv` の名前を変える。

```
d3d11_proto --fullscreen --mode map   --csv map8.csv
d3d11_proto --fullscreen --mode fence --csv fence8.csv
d3d11_proto --fullscreen --mode map   --fmt rgba16 --csv map16.csv
d3d11_proto --fullscreen --mode fence --fmt rgba16 --csv fence16.csv
d3d11_proto --fullscreen --mode fence --static --csv fence8_static.csv
```

見るところ

- `missed vblanks` が 0、`interval_ms` の p99 が 1 周期（240Hz で 4.17 ms）に近いこと
- `down_gpu_ms` ＋ `render_gpu_ms` が 1 周期より十分小さいこと（全解像度の処理をこの先 CUDA へ載せる余裕）
- `gen_gpu_ms` は 16K を毎コマ書き直す時間（本番のデコードの書き込みの重さの目安）
- map と fence の `cuda_cpu_ms` の差（map は map / unmap で CPU が待たされることがある）
- 目で見て: 真ん中の市松が一様な灰色（面積平均が効いている）、赤い縦帯・白い棒・回る四角がなめらか、窓の大きさを変えても乱れない

## CSV の列（1 コマ 1 行）

時刻は本体の CSV と同じ時計（steady_clock の ms）。

| 列 | 意味 |
|---|---|
| `t_ms` | コマを始めた時刻（待機ハンドルで起きた時刻） |
| `frame` / `slot` | コマの番号 / 書いた画面用テクスチャ（0〜2） |
| `cuda_cpu_ms` | CUDA の仕事を出す CPU 時間（map は map / unmap の待ちを含む） |
| `gen_gpu_ms` | 元画像を描く GPU 時間（`--static` では約 0） |
| `down_gpu_ms` | 縮小して書く GPU 時間 |
| `render_cpu_ms` | Qt Quick の 1 コマの CPU 時間（polish 〜 endFrame） |
| `render_gpu_ms` | D3D11 の GPU 時間（Qt Quick の描画 ＋ バックバッファへの写し。fence の待ちの後から） |
| `present_cpu_ms` | 写しと Present の CPU 時間 |
| `frame_cpu_ms` | 起きてから Present を返すまで |
| `interval_ms` | 前のコマを始めてからの間隔 |
| `shown_dv` / `shown_dp` | 表示の統計（GetFrameStatistics）で前の記録から進んだ vblank / present の数 |
| `missed` | `shown_dv - shown_dp`（> 0 = 同じ絵が続いた vblank がある = コマ落ち）。統計の読みが vblank の境目に重なると 0 → 2 と揺れるので、少なく読めた分は 8 コマ以内の多く読めた分と相殺する |

G-SYNC などの可変リフレッシュが効いているとき（全画面で GPU が 1 周期に間に合わないとき）は、画面の更新が present に合わせて遅れるので `missed` は 0 のまま。そのときは `interval_ms` で見る。

## わかっていること・試作だけの割り切り

- 縮小の平均はガンマのかかった値のまま取っている（本体へ入れるときに線形で平均するか決める）
- fence の `cudaImportExternalMemory` に渡す大きさは「幅 × 高さ × 1 画素のバイト数」。ドライバによっては実際の割り当てと違うと失敗することがある（失敗はそのまま表示して止まる）
- 1 スレッドで描く（GUI スレッドで CUDA → Qt Quick → Present）。本体の SlotMaker のような先回りはしていない
