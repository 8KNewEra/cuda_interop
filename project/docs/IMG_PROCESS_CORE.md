# 画像処理のコア（VideoEngine）

デコード結果が全解像度の入力に書かれてから、処理パス・表示ツール・ヒストグラム・スポイト・画像保存・エンコードへの受け渡しまで。
`VideoEngine` を中心に書く。
全解像度の入力に書くまで（デコードと YUV → RGBA）は `DECODE_CORE.md`、エンコードは `ENCODE_CORE.md`、
いつ・どのコマを画面に出すか（表示の窓・拍・表示のペース・組の輪・計測）は `RENDER_CORE.md`、画面（パネル・操作・設定の UI）は `QML_UI_CORE.md`。

画像処理はすべて CUDA で、GL は使わない（経緯は 15 節）。全解像度の画像は D3D11 のテクスチャを CUDA に取り込んだ array、
画面に出す絵は表示の大きさの D3D11 のテクスチャ（組）で、どちらも CUDA が直接読み書きする（コピーは無い）。

## 1. 全体像

```mermaid
flowchart LR
    IN[全解像度の入力<br/>RGBA8 / RGBA16<br/>変換のカーネルが書く]
    subgraph P[処理パス（CUDA。ON のものだけ。間は線形バッファを交互に）]
        CC[color<br/>画像補正・色補正・トーンカーブ] --> GA[gaussian<br/>ぼかし / シャープ化] --> SO[sobel<br/>エッジ / ピーキング] --> AV[averaging<br/>平均化]
    end
    PROC[全解像度の処理後<br/>全部 OFF なら入力をそのまま使う]
    D[表示用の縮小と表示ツール display_view.cu<br/>比較 → チャンネル → ゼブラ → タイル境界]
    SLOT[組のテクスチャ<br/>表示の大きさ・RGBA16F]
    VI[VideoItem（画面）]
    IN --> CC
    AV --> PROC
    PROC --> D --> SLOT --> VI
    PROC --> H[ヒストグラム・波形モニター（CUDA で集計）]
    PROC --> S[画像保存（gpuimg）]
    PROC --> E[エンコード（save_encode）]
    PROC --> K[スポイト 補正後]
    IN --> K2[スポイト 補正前 / 比較表示・タイル境界の補正前]
    IN -.-> D
```

- **処理パス**（画像処理タブ）は映像そのものを変える。結果の全解像度の処理後をヒストグラム・画像保存・エンコード・スポイトが読む。
  ON のパスが 1 つも無ければ処理後は作らず、入力をそのまま使う（`procIsInput_`）。
- **表示ツール**（表示ツールタブ）は、表示用の縮小と同じカーネルで、画面に映す範囲を表示の大きさにしながらかける。
  処理後は変えないので、ヒストグラム・画像保存・エンコードには入らない。
- 表示は「表」の組のテクスチャを `VideoItem` がそのまま貼る（コピーしない）。組は 2〜4 組の輪で、engine が書くのは「裏」（`RENDER_CORE.md` 6）。

## 2. ファイル

| ファイル | 役割 |
|---|---|
| `src/qmlui/engine/videoengine.cpp` | `upload`（変換）、`renderToBack`（1 コマの処理の流れ）、処理パスの呼び出し、スポイト、エンコードへの受け渡し |
| `src/qmlui/engine/videoengine_screenshot.cpp` | 画像保存（11 節） |
| `cuda_kernels/orientation.h` | 向き（回転・反転。8.1） |
| `src/qmlui/engine/videoengine_display.cpp` | 映す範囲（`setView`）、表示用の縮小と表示ツール（`renderDisplay`）、一時停止中の描き直し（`redisplay`） |
| `src/qmlui/engine/videoengine_scope.cpp` | ヒストグラムと波形モニター: 集計を積む、読み出しの輪、表のコマの結果（9 節） |
| `src/qmlui/engine/videoengine_ring.cpp` | 組の輪（`RENDER_CORE.md` 6） |
| `src/imageprocess/framestore.*` | 全解像度の入力・処理後（CUDA の array・surface・texture object） |
| `src/imageprocess/d3d11planes.*` | その array を D3D11 のテクスチャとして作り CUDA に取り込む（既定の置き場。3.2） |
| `src/qmlui/engine/displaytexture.*` | 組のテクスチャ（D3D11 の RGBA16F を CUDA に取り込み、surface で書く） |
| `src/imageprocess/cuda_imageprocess.*` | CUDA カーネルの起動口（変換・ヒストグラム・画像保存・処理パス `proc_*`・表示 `display_view`）。CUDA のカーネルはすべてここから起動する |
| `src/imageprocess/cuda_imageprocess_filters.cpp` | 処理パスの並び・パスの間のバッファ・トーンカーブの表（5 節） |
| `src/imageprocess/procparams.*` | 処理パスの値（設定・係数 → カーネルの引数。6 節） |
| `cuda_kernels/proc_filters.*` | 処理パスのカーネル（color / 畳み込み / sobel / 素通し。rgba8 / rgba16 の extern "C" カーネル）と引数の構造体 |
| `cuda_kernels/display_view.*` | 表示用の縮小と表示ツールのカーネルと引数（`dispgpu::ViewArgs`） |
| `cuda_kernels/vr_view.h`、`src/qmlui/player/vrsource.*` | VR・立体の式と、形式の決め方（8.2） |
| `cuda_kernels/waveform.cu` / `waveform.h`、`src/qmlui/engine/waveformitem.*` | 波形モニターの集計と、線の画像を貼る item（9.2） |
| `cuda_kernels/histogram_8bit.cu` / `histogram_10bit.cu` | ヒストグラムの集計（256 段 / 1024 段） |
| `cuda_kernels/encode_10bit.cu` | `rgba16_to_rgba8_tex`（10bit 経路の画像保存を 8bit にする） |
| `src/qmlui/settings/filterkernel.*` | ガウシアン / 平均化の係数（サイズ・σ・正規化・直接編集） |
| `src/qmlui/settings/tonecurve.*` | トーンカーブの点 ⇔ 文字列 ⇔ 256 段の表（単調 3 次補間） |
| `src/qmlui/player/playercontroller_settings.cpp` | QML からの設定変更（`setFilterParam` ほか）→ `g_AppSettings` → `filter_change_flag` |
| `src/qmlui/engine/videoitem.*` | `VideoItem`（表の組を貼る）/ `HistogramItem`（表のコマの度数から線を描く） |
| `src/qmlui/diag/perfmeter.*` | 段ごとの時間（性能 HUD。13 節） |
| `src/main/__global__.h` | `AppSettings`（画像処理・表示ツールの設定はすべてここ。ini の `[Filter]`） |
| `src/info/logfile_control.cpp` | ini の読み書き |

## 3. 資源

### 3.1 ストリームとスレッド

- engine の仕事はすべて GUI スレッドから、変換のストリーム `interop_stream` に順に積む（変換 → 処理パス → ヒストグラム・波形 → 表示 →
  スポイト・画像保存のコピー）。CPU は待たない。
- `interop_stream` は最高の優先度で作る（`displayStreamPriority`。`CUDA_VIEWER_DISPLAY_PRIO=0` で既定）。
  デコーダが「読み終えた」印（`VideoFrame::consumed`）を付けたコマでは non-blocking、付いていなければ blocking
  （`setInteropNonBlocking`。理由と枠の使い回しは `DECODE_CORE.md` 5.3、`RENDER_CORE.md` 7.1）。変換の後に `consumed` を記録する。
- 表示（D3D11）との順番は共有フェンス（`D3D11FrameSync`。`RENDER_CORE.md` 1.4）: 次のコマの仕事は前の描画の後、組に書くのは
  描画がその組を読み終えた後、描画は engine が組を書き終えた後。
- GPU 上で同時に処理中のフレームは 2 まで（`kMaxFramesInFlight`。`frameDone` イベント）。
- 画像保存は保存する GPU のストリーム（保存のたびに作る）とスレッドプール（11 節）。

### 3.2 資源の一覧

| 資源 | 形式・大きさ | 用途 |
|---|---|---|
| 全解像度の入力 `frames_.in()` | RGBA8 / RGBA16、素材の大きさ | 変換のカーネルが surface で書く。処理パスの入力、比較表示・タイル境界・スポイトの「補正前」 |
| 全解像度の処理後 `frames_.proc()` | 同じ | 処理パスの出力。ヒストグラム・画像保存・エンコード・スポイト「補正後」・表示（全部 OFF なら入力を使う: `procPlane()`） |
| パスの間のバッファ（`CUDA_ImageProcess::procBuf_`） | `cudaMallocPitch`、最大 2 枚 | 処理パスが 3 つ以上続くときの受け渡し（16K RGBA8 で 1 枚 約 530MB） |
| トーンカーブの表（`procCurve_`） | デバイス、256 段 × RGB の float | color のパスが引く（5.1） |
| 組のテクスチャ（`Slot::tex`） | D3D11 の R16G16B16A16_FLOAT、表示の大きさ | 表示用の縮小と表示ツールの出力。VideoItem が貼る（`RENDER_CORE.md` 6.1） |
| 波形モニターの線の画像 `d_wave_` と読み出しの輪 `waveReads_` | デバイス 1.5 MB ＋ ピン留め 8 枠 | 9.2 節 |
| ヒストグラムの集計先 `d_hist_` と読み出しの輪 `histReads_` | デバイス 1 つ ＋ ピン留め 8 枠 | 9 節 |
| `h_pick_` | ピン留め 16 バイト | スポイトの読み出し先 |

- **全解像度の画像の置き場**（`CUDA_VIEWER_FRAMES`）: 既定（`d3d`）は D3D11 のテクスチャ（BindFlags に RENDER_TARGET）を
  CUDA に取り込んだもの（`D3D11Planes`。external memory。D3D11 からは触らないのでフェンスは要らない）。
  16K 8bit・フィルタ OFF の変換が d3d 1.30 / d3duav（UNORDERED_ACCESS）1.76 / cuda（`cudaMallocArray`）2.02 ms
  （以前の GL のテクスチャは 1.36 ms）。描画先にできるテクスチャはドライバがメモリを圧縮して持つため速いと見ている。
  `d3duav` / `cuda` は測り比べる用に残している。起動ログ `[VideoEngine] 全解像度の画像: …`。
- **1 辺が 16384 を超える画像は面に分ける**（`cuda_kernels/split_image.h`。D3D11 のテクスチャは 1 辺 16384 まで）。
  分け方は大きさだけで決まり、置き場の種類（`d3d` / `d3duav` / `cuda`）によらない（`splitGrid`）: 1 辺を半分（偶数に切り上げ）にして
  左・上の面をその大きさ、右・下の面を残りにする。32K（30720×17280）は 15360×8640 の 2×2。入力・処理後の 1 枚ずつがそれぞれ
  この面の数だけの array になる（`FrameStore::Plane::array[]`。並びは左上から行ごと）。
  カーネルへは面を束ねた `SplitSurf`（書く・読む）/ `SplitTex`（点・線形補間で読む）で渡し、画像全体の座標から面と面の中の位置を
  カーネルの側で引く。点の読みは画像の外を端の画素にする（面の端ではなく画像の端）。線形補間は 2×2 の 4 点が 1 枚の面に収まれば
  その面のハードの補間 1 回、継ぎ目をまたぐときだけ 4 点を読んで自分で補間する（ハードの補間は重みが 8bit なので、継ぎ目の 1 画素の幅
  だけ値がわずかに違う）。2×2 の色差が面をまたがないよう、左・上の面の幅・高さは偶数。
  使う所: 変換（`decode_rows` と予備の画素ごとのカーネル・CPU デコードのプレーン）、処理パス（`procgpu::Image::surf`）、表示（`display_view`）、
  ヒストグラム、エンコードの変換（`encode_rows`）、画像保存（10bit → 8bit のカーネル、そのまま写すときは面ごとに写して 1 枚にする）、
  スポイト（その画素がある面から読む）。分けない大きさ（16K 以下）は 1 枚のままで、読み書きは面を引く分岐が増えるだけ。
  起動ログ `[VideoEngine] 全解像度の画像: …` に分け方を出す。
- texture object は作ったまま持つ（コマごとに作り直さない）: `tex`（要素のまま点で読む。ヒストグラム・エンコード・画像保存・
  表示の最近傍とツール）と `texLinear`（0..1 の float で線形補間。表示の縮小）。端はどちらも伸ばす。
- 形式は経路で決まる（8bit 経路 RGBA8、10bit 経路 RGBA16。4.1）。大きさか経路が変わると `upload` が作り直す
  （`initFrameStore` / `initCudaScreenshot`）。ファイルを閉じると放す（`releaseFileResources`。`RENDER_CORE.md` 6.3）。
- 全解像度の画像は上の行が 0 行目。処理パス・表示・保存・スポイトのどこでも上下を反転しない。

## 4. 1 フレームの流れ

```mermaid
sequenceDiagram
    participant PC as PlayerController
    participant VE as VideoEngine（GUI スレッド）
    participant CU as CUDA（interop_stream）
    participant SG as 描画（PresentHost・D3D11）
    PC->>VE: upload(Frame)
    VE->>VE: 大きさ・経路が変わったら作り直す
    VE->>CU: decode_ready を待つ・前の描画（drawn）を待つ → 解凍 → 変換（YUV → RGBA）→ 全解像度の入力
    VE->>VE: renderToBack: 書く組を用意（acquireBack）
    VE->>CU: 処理パス → 全解像度の処理後
    opt 画像保存の要求
        VE->>CU: 処理後をコピー → 別スレッドで圧縮・保存
    end
    alt エンコード中
        VE->>CU: 処理後を save_encode へ（表示はしない）
    else 通常
        VE->>CU: ヒストグラム・波形（ON のとき）→ ピン留めメモリへ
        VE->>CU: 組が描画に読み終えられるのを待つ → 表示用の縮小と表示ツール → 裏の組
        VE->>CU: スポイトのコピー（ON のとき。待たない）
        VE->>VE: commitBack（wrote の合図）→ 処理済みへ（出してよい sync 付き）
    end
    SG->>SG: sync: syncFront（出してよい処理済みを表へ）→ wrote を GPU で待って表を貼る
    SG->>SG: 描く → drawn → Present → vblankDrawIssued → 次のコマの upload
```

- 一時停止中に設定を変えたときは `rerender`（全解像度の入力はそのままで `renderToBack` だけ）。デコーダは止まっている間も同じコマを
  再生の刻みごとに送り直してくる（ハンドシェイクを回すため）ので、描き直すのは前に描いたコマから変わったときだけ
  （`rerenderNeeded`: 別のコマ・処理の設定や係数・画像保存の要求・ヒストグラムと波形の ON/OFF・波形の種類・飛ばして読んだ波形）。スポイトは描き直さずに読む。
  以前は送り直しのたびに描き直していて、一時停止中も表示用 GPU の使用率が再生中と変わらなかった（2026-12。CSV で 60 枚/秒の描き直しを確認）。映す範囲（ズーム・パン）だけが
  変わったときは `redisplay`（処理後もそのまま、表示だけ描き直す。8 節）。
- 設定の反映: QML → `PlayerController::setFilterParam` などが `g_AppSettings` を書き換え、`engine_->filter_change_flag = true`。
  次の `renderToBack` の先頭で `ProcParams::update` が値を作り直す（係数は `kernel_change_flag`）。ON/OFF は毎コマ読む（`readSwitches`）。

### 4.1 8bit / 10bit の経路

| | 8bit 経路 | 10bit 経路 |
|---|---|---|
| 選ばれる素材 | 8bit の SDR 素材 | HDR（PQ / HLG。8bit も）と、9bit 以上（NVDEC の P010、CPU デコードの 10bit プレーン。`wantsRgba16`） |
| 全解像度の画像 | RGBA8 | RGBA16 |
| 処理パス | `*_rgba8_kernel`（値は 0..1 の float で計算し、RGBA8 へ丸めて書く） | `*_rgba16_kernel`（RGBA16 へ丸めて書く） |
| 表示 | 組のテクスチャは RGBA16F（半精度。どちらの経路も同じ） | 同じ |
| ヒストグラム | 256 段（`histogram_8bit.cu`） | 1024 段（`histogram_10bit.cu`、`HistData10`） |
| スポイト | 0..255 | 0..1023（RGBA16 を四捨五入） |
| 画像保存 | 8bit | PNG / TIFF は設定で 16bit（10bit の値を 16bit に広げる）か 8bit。JPEG / BMP は 8bit |
| エンコード | NV12 | NV12（ディザ）/ P010（`ENCODE_CORE.md` 4.1） |

- 経路は素材ごとに自動で切り替わる（`VideoEngine::rgba16_`）。処理の深さは動画情報の Process/Render Depth の前側（16bit / 8bit）。
- 10bit → 8bit に落とす所（画像保存の 8bit、エンコードの NV12）は、座標とチャンネルのハッシュで ±0.5 段階のディザを足せる
  （フレーム間で同じノイズ。設定 `screenshot_dither` / `EncodeSettings::dither`、既定あり）。

## 5. 処理パス（CUDA_ImageProcess::proc_run）

- 補正だけのときは、NVDEC の再生と書き出しではこのパスを通らず、YUV → RGB の変換と一緒にかける（5.6）。
- 順番は固定: color → gaussian → sobel → averaging（ON のものだけ）。色の補正を先にするのは、補正後の画でエッジ・ぼかしを見るため。
  全部 OFF なら処理後を作らず入力を使う（`VideoEngine::process`。`proc_run` に渡せば素通しのコピーになる）。
- パスの間は `CUDA_ImageProcess` の線形バッファ（最大 2 枚）を交互に使い、最後のパスが全解像度の処理後へ書く。
- **値は 0..1 の float で計算し、パスごとに同じ形式（RGBA8 / RGBA16）へ四捨五入して書く**（以前の GL のシェーダが FBO に書いていたのと同じ丸め）。
- **画像の端の外は端の画素を伸ばす**（GL の `CLAMP_TO_EDGE` と同じ）。
- 式・足す順番は以前の GL のシェーダと同じにしてある（差は `pow` などの精度だけ。15 節）。
- カーネルは画素の型のテンプレート（`proc_filters.cu` の `*Body`）で、ファイルの最後で 8bit 経路・10bit 経路ごとに extern "C" のカーネルを並べる。
- **畳み込み（ガウシアン・平均化）の速さ**: ブロック（32×8 スレッド、出力 32×32 画素）ごとに周り R 画素を足した範囲を 1 回だけ読み、
  float にして共有メモリへ置いてから畳み込む（係数の大きさ R = 1..4 ごとにカーネルを分けて展開）。1 画素ごとに周りを
  読み直す作りでは、16K 8bit の 9×9 で 15 ms（GL 9.5 ms）かかっていた。今は 3.3 ms。
  ソーベルも同じ窓（周り 1 画素）を使い、輝度は窓に置くときに 1 回だけ求める。
- **補正のパスをまとめる**: 補正（color）は 1 画素ごとの計算なので、後に畳み込み・ソーベルが続くときは、そのパスが窓へ読むときに
  補正をかけ、パスの間と同じ形式へ丸めてから使う（パスごとに書いて読み直すのと同じ値）。
  補正だけのパスで全解像度を 1 回読んで書く分（16K 8bit で約 2.3 ms）と、一時バッファ 1 枚の受け渡しが要らない。
- 失敗したコマ（カーネルの起動・バッファの確保）は処理前を出す（警告は最初の 5 回まで）。
- **パスの間のバッファは確保の前に空きを測る**（`proc_check_vram`）。表示用 GPU の空きから全体の 1 割を残せなければ確保せず、
  処理前を出して `VideoEngine::procVramShortage(説明, かけられる畳み込み・ソーベルのパスの数)` を出す。
  - バッファを使うのは畳み込み・ソーベルのパス（ガウシアン・ソーベル・平均化）が 2 つ以上のときだけ（補正は次のパスにまとめる）。
    持てるバッファが k 枚なら、この 3 つは k ＋ 1 個まで ON にできる。
  - 受けた `PlayerController::onProcVramShortage` は、その数になるまで後から入れたものから切り（開いたときから ON のものは
    平均化 → ソーベル → ガウシアンの順）、「VRAM 不足（… をオフにしました）」の警告を出す。補正の項目は切らない。
  - 設定が変わったら知らせ直すので、切った後もまだ足りなければ次のコマでもう一度来て、さらに切る。書き出し中に足りなければ書き出しを中断する（処理あり・なしを混ぜない）（2026-12-12）。
  - Windows（WDDM）は VRAM が足りなくても確保を失敗させず、メインメモリへ追い出して続けるので、確保してからでは遅い。
    実測: 32K 10bit・1-5-5-5 で再生中（表示用 GPU の空き 6.4 GB / 34.4 GB）に処理を入れると、1 枚 4.25 GB × 2 で溢れ、
    GUI スレッドが 1 回 3 秒止まるまで遅くなった。
  - 書き出しの処理あり・なしの混ざりは以前からあった（確保・起動の失敗でもそのコマは処理前を書いていた）。今はどちらも中断する。

### 5.1 color（画像補正・色補正・トーンカーブ。式は colorcorrect.frag と同じ）

| 段 | 計算（c は RGB、y は Rec.709 の輝度） | 有効条件 |
|---|---|---|
| 明るさ | c + brightness（±0.5） | 画像補正（`colorEnabled`） |
| コントラスト | (c − 0.5) × contrast + 0.5（0..2 倍） | 同 |
| シャドウ / ハイライト | c + (shadows × ws + highlights × wh) × 0.35。ws = 1 − smoothstep(0, 0.5, y)、wh = smoothstep(0.5, 1, y) | 同 |
| ガンマ | c^(1 / gamma) | 同 |
| 色温度・ティント・ゲイン・オフセット | c × wb × gain + offset。wb は色温度・ティントから作った R/G/B の倍率を輝度で割ったもの（明るさを保つ） | 色補正（`rgbEnabled`） |
| R/G/B ガンマ | c^(1 / rgbGamma) | 同 |
| 彩度 | mix(y, c, saturation)（0 = 白黒、2 = 2 倍） | 同 |
| トーンカーブ | 表（256 段）の c × 255 の位置を線形補間してチャンネルごとに引く（1D テクスチャのテクセル中心 (c × 255 + 0.5) / 256 で読むのと同じ） | `curveEnabled` |

- トーンカーブの表は `ProcParams::update` が作る（文字列が変わったときだけ）: RGB 全体のカーブ（master）を先に引き、その値で各チャンネルの
  カーブを線形補間して引いた合成済みの 256 × RGB。デバイスへは変わったときだけ送る（`curveSerial`）。

### 5.2 gaussian（ぼかし / シャープ化。gaussian.frag と同じ）

- 係数（行優先 (2r+1)²、正規化済み、最大 9×9）と半径。常に係数を渡す（係数が無いときは固定の 7×7）。
- シャープ化: アンシャープマスク `orig + amount × (orig − blur)`（amount = `sharpen_amount` / 100、0..5）。

### 5.3 sobel（エッジ / ピーキング。sobel.frag と同じ）

- 3×3 の Sobel。明るさは `dot(rgb, (0.299, 0.587, 0.114))`（互換モードは R だけ）。強さ = √(gx² + gy²)。
- mode: 1 = エッジのみ（白黒）、2 = ピーキング（元の画素に、しきい値を超えた輪郭だけ色を重ねる。
  濃さ t = clamp((強さ − しきい値) × 4 + 0.35, 0, 1)）。QML の `sobel_mode`（0 / 1）を 1 / 2 にして渡す。

### 5.4 averaging（平均化。averaging.frag と同じ）

- gaussian と同じ係数の仕組み（`FilterKernel` の Box）。

### 5.5 HDR 素材（PQ / HLG）の処理

HDR 素材の入力・処理後は RGBA16F（BT.2020 のリニア、1.0 = 203 nit）。流れは SDR と同じ（5・5.6）。
違うのは、補正の式（`hdr_grade.h`）と、ガウシアン・ソーベル・平均化の画素の読み書き（`proc_filters.cu` の `HdrPx`）だけ。

- 式は `cuda_kernels/hdr_grade.h` の `hdrGrade`（カーネルとホストで共用）。値は `ProcParams::hdrGrade()` が SDR と同じ設定から作る。
- 計算ごとに合う目盛りを使う: 光を増やす・減らすもの（明るさ・色温度・ゲイン）はリニア、見た目を整えるもの（残り）は**補正の目盛り**。
- **補正の目盛り**: 目の感じ方に近い並び。0 = 黒、1.0 = 203 nit（SDR の白）。1.0 より上も負の値も切らない（上限は 10000 nit）。
  - PQ（ビューワーの既定）とログ（ACEScct の曲線）。完成した動画の軽い調整には PQ、カメラの素材を大きく作り変えるならログが向く。
  - 動画編集ソフトに派生させるときは `kHdrGradeDefault` をログにする。設定（ini の `Filter/hdr_scale`）が残っていればそれを優先する
    （同じスライダーの値でも目盛りが違うと違う絵になるため、補正の設定と一緒に残す）。
  - 環境変数 `CUDA_VIEWER_HDR_GRADE=pq / log` は比べるときだけ使う（設定は変えない）。

| 項目 | 計算（順番どおり） |
|---|---|
| 明るさ・色温度・ティント・ゲイン | リニアで掛ける。明るさは ±2 段、色温度・ティント・ゲインは SDR の倍率の 2.2 乗（色温度・ティントは BT.2020 の輝度で割る） |
| コントラスト | 目盛りの上で、43 nit（SDR の 0.5）を中心に |
| シャドウ / ハイライト | 輝度が 43 nit より暗い所 / 明るい所（約 460 nit で全部効く）に足す |
| ガンマ・R/G/B ガンマ | 黒と 203 nit は動かない。203 nit より上は傾きをそろえた直線（べき乗だと明部が跳ね上がる） |
| オフセット | 足す |
| 彩度 | BT.2020 の輝度から離す・近づける |
| トーンカーブ | 0〜255 = 0〜10000 nit |

- 足す量には 0.67 を掛けてある。SDR と同じスライダーの値で、43 nit のあたりの動く量がほぼ同じになる（明るい所・暗い所は同じにならない）。
- トーンカーブは SDR 用と別に持つ（`curve_pts_hdr`。横軸の意味が違う）。欄の格子は 1・10・203・1000・4000 nit。
- 補正で最大の明るさが変わるので、表示・SDR への圧縮は補正した後の最大を使う（`VideoEngine::hdrProcPeak`。黒〜素材の最大の灰色を通した最大値）。
- かけ方（変換しながら）は SDR と共通（5.6）。
- **ガウシアン（ぼかし・シャープ化）・ソーベル・平均化**は SDR と同じ本体（`convolveBody` / `sobelBody`）を、補正の目盛りの値で計算する
  （`CUDA_ImageProcess::proc_run` の `hdr`、`proc_convolve_r*_rgba16f_kernel`・`proc_sobel_rgba16f_kernel`）。リニアのまま平均すると、
  明るい点が大きくにじみ、シャープ化の縁が明るくなりすぎる。目盛りは補正と同じ設定（ビューワーは PQ）。
  - リニア → 目盛りは最初のパスが読むとき（補正も一緒）、目盛り → リニアは最後のパスが書くときだけ。間のバッファは目盛りの値の RGBA16F。
  - 出力は 0〜10000 nit で切る。ソーベルの明るさは BT.2020 の輝度。輪郭の強さは 0.67（`kHdrGradeStep`）で割って SDR のしきい値に合わせ、
    「エッジのみ」の白とピーキングの色は、SDR と同じ見え方（白 = 203 nit）にする（`hdrPeakColor`）。
  - 確かめ（2026-12-26）: カーネルのコードを CPU で動かし、別に書いた倍精度の計算と比べた差は 10bit PQ の 0.15 段以下。実機では
    `pq_chart_4000` の見た目と、ぼかしを入れた HDR の書き出し（色見本の差 0.34 / 1023）を確認。
  - 実測（`perf_pq_16k_2x2`、ガウシアン 9×9、全画素）: Filters 5.37ms、31fps。16K は間に合わないので、再生は 5.7 の速さ重視で。
- 掛け算だけのときは目盛りへ直さない。補正が全部 OFF なら何もかけない。
- 画像保存と SDR での書き出しは、処理後を SDR に圧縮した RGBA16 の画像（`FrameStore::sdr`）から。その間だけ持つので、1 枚ぶんの VRAM が要る
  （16K で約 1.1 GB、32K（30720×17280）で約 4.2 GB。空きを測り、足りなければ中止する）。ヒストグラムとスポイトは処理後から直接。

### 5.6 補正のかけ方（変換とまとめる。SDR / HDR 共通）

**規則: 補正だけのパスは作らず、処理後の画像を作る最初の処理に相乗りさせる**（色補正だけなら YUV → RGB の変換、フィルタもあれば最初のフィルタ）。
補正は 1 画素ごとの計算なので、別のパスにせず、YUV → RGB の変換のカーネルと一緒にかける。画面・保存・書き出しは同じ処理後を読む。補正前の画像を書いてから読み直して補正する形は、
16K で画像の読み書きが 1〜2 GB 増え、HDR では 1 コマ 8.5ms・60fps → 30fps だった（2026-12-26、RTX 5000 Ada、`perf_pq_16k_2x2`）。

| 場面 | かけ方 | カーネル |
|---|---|---|
| 再生・一時停止・書き出し（NVDEC） | YUV → RGB の変換が、変換しながら補正して処理後へ書く（`gradesOnUpload`） | `decode_rows_*_color_kernel`（SDR）、`decode_rows_p010_to_rgba16f_graded_kernel`（HDR） |
| CPU デコード、一時停止中の 2 回目からの描き直し | 入力 → 処理後の処理パス | `proc_filters.cu`（SDR）、`proc_hdr.cu`（HDR） |
| ぼかし・ソーベル・平均化と一緒 | 変換は入力（補正前）だけを書き、入力を読む最初のパスが補正もかける（5 の「補正のパスをまとめる」） | `proc_filters.cu` |

- 式は 1 か所ずつ: SDR は `cuda_kernels/proc_color.cuh`、HDR は `hdr_grade.h`。SDR はどこでかけても、補正の前と後に同じ形式（RGBA8 / RGBA16）へ
  丸めるので、処理パスでかけたのと同じ値になる（`correctPx`）。
- **補正前（入力）**は、画面に出すのに要る所だけ一緒に書く（`VideoEngine::writeArea`、`write_area.h`）: 比較表示は境目の片側ずつ
  （補正前の側は補正後を書かない）、タイル境界の段差は境目の前後 4 画素、スポイトは 1 画素。両方を全画素に書くと、HDR の 16K では
  Convert が 7.8〜8.4ms になり 60fps → 30fps に落ちた。比較表示とヒストグラム・波形・スポイトを一緒に使うときは、補正後は全部書く。
- **一時停止中の描き直し**（スライダーなど）は、補正前も全部書く形で変換からやり直す（`rerender` → `upload`）。2 回目からは補正前から。
  止まっている間、デコーダはリングを進めずに同じコマを送り直すので、YUV は残っている。圧縮転送で詰めたタイルも、解凍前のデータが
  リングの段に残っていて解凍し直せる。
- HDR で、PQ の素材を PQ の目盛りで補正し、掛け算（明るさ・色温度・ゲイン）が無ければ、信号がそのまま目盛りの値になるので、
  リニアとの往復を省く（`hdrGradeFromSignal`）。
  掛け算があるときは「信号 → 掛けた後の目盛り」の表（`hdrGainTable`、2049 段 × RGB）を引き、往復の計算を省く。表は掛ける値が
  変わったときだけ作る。計算との差は 10bit の約 0.1 段以下。一時停止中の 2 回目からの描き直しと、HLG・ログの目盛り・BT.2020 でない素材は計算する。
- **書き出し**は補正前を書かず、補正後だけ。以前は書き出しの変換のカーネルが読みながら補正していたが、読み書きの量も計算も同じなので、
  再生と同じカーネルにまとめた（2026-12-26）。
- 性能 HUD では Convert に入る（処理パスでかけたときだけ Filters）。
- 実測（HDR、16K 60fps、補正 3 つを ON）: 60fps を保つ。Convert は 5.34ms、比較表示も ON で 5.25ms（補正 OFF は 3.72ms）。
  表示用 GPU の使用率は 90% 台〜100% で、余裕は少ない。書き出しの速さは `ENCODE_CORE.md` 10。
  SDR（`perf_sdr_16k_2x2`）も 60fps: Convert は補正 OFF 3.73ms、ON 5.49ms、比較表示も ON で 5.14ms。
- SDR の値の確かめ: `sdr_chart_8bit` / `_10bit` の画像保存（明るさ 20・コントラスト 20・彩度 120）を、素材から前と同じ式で計算した値と
  全画素で比べた。違いは計算の結果がちょうど .5 の画素だけで、最大 1 段（8bit は 255 段、10bit は 65535 段で）。
- `CUDA_VIEWER_PROC=fast`（HDR だけ。比べる用）: 処理後を作らず、表示・ヒストグラム・スポイトが読んだ分だけかける。縮めて表示するときは
  2×2 画素を補間した 1 読みごとなので、明暗の境目だけわずかに違う。Display 2.73ms（補正 OFF は 2.71ms）。

### 5.7 再生中のフィルタ: 品質重視 / 速さ重視

画像処理パネルの「再生中のフィルタ」（ini `Filter/filter_fast`、既定は品質重視）。SDR / HDR 共通。変わるのはガウシアン・ソーベル・平均化の
再生中のかけ方だけで、補正はどちらも全画素。**一時停止・コマ送り・画像保存・書き出しは、いつも全画素**（`VideoEngine::fastFilters`）。

| | 流れ |
|---|---|
| 品質重視 | 5 のとおり（全解像度の処理後にフィルタまで入る） |
| 速さ重視（再生中） | （変換＋補正）→ 処理後 → 映す範囲だけの小さい画像 → フィルタ → 表示（`CUDA_ImageProcess::proc_view`） |

- **等倍・拡大**: 見えている所を、フィルタが使う周りの分も足して元の画素のまま切り出してかける。品質重視と同じ値になる。
- **縮小**: 表示の大きさに縮めてからかける。係数は縮めた分だけ狭める（`shrinkTaps`。広がり = 分散と合計が変わらない）。狭めないと、
  16K を 4K で見たときに約 4 倍強くぼける。HDR のぼかし・平均化は、縮める平均も補正の目盛りの上で取る。ソーベルは、縮めた画像では
  線が太く・なだらかな変化が強く出るので、強さを 1 / √倍率、線の濃さを 1 / 倍率にする。**近い見え方**で、同じ値にはならない。
- 止まったとき: 速さ重視で描いたコマなら、全画素で描き直す（`rerenderNeeded`）。
- 速さ重視の再生中、ヒストグラム・波形・スポイトの値はフィルタの前（補正までは入る）。比較表示・ゼブラなどは画面のとおり。
- 小さい画像のバッファは表示の大きさ × 2 枚（4K の画面で約 300MB まで）。性能 HUD では Display に入る（Filters は「–」）。
- 品質重視のフィルタで、再生が 3 秒続けて目標の 9 割に届かないと知らせる（`PlayerController::checkFilterSpeed`）。勝手には切り替えない。
- 確かめ（計算だけ、2026-12-26）: カーネルのコードを CPU で動かし、細かい線・雑音の入った絵で品質重視と比べた。等倍・拡大は差 0
  （HDR のぼかしは最大 0.2 / 255）。1/4 の縮小では、ぼかし・平均化の平均の差は SDR で約 1 / 255、HDR で約 5 / 255。
  シャープ化と輪郭は差が大きい（線の太さが違う）。
- 実測（2026-12-26、RTX 5000 Ada ×4、16K の PQ を 60fps で再生。表示用 GPU の 1 コマ）:

  | 条件 | Decompress | Convert | Filters | Display | 再生 |
  |---|---|---|---|---|---|
  | 品質重視、ガウシアンだけ | 1.67ms | 3.53ms | 5.46ms | 1.57ms | 28fps |
  | 速さ重視、ガウシアンだけ | 1.06ms | 3.78ms | – | 3.03ms | 60fps |
  | 速さ重視、補正 3 つ＋フィルタ 3 つ | 1.08ms | 5.32ms | – | 3.44ms | 60fps |

  これまでの実測では、合計が 10ms くらいまでなら 60fps を保ち、12ms 前後では 30fps に落ちる。
- 見え方（実機、`hlg_chart` の 4K を約半分に縮めて表示、シャープ化 9×9・100%）: 画面の画素の差は、速さ重視と品質重視で平均 0.41 / 255
  （文字と枠のふちだけ）、速さ重視で一時停止した絵と品質重視で 0.008 / 255。拡大・移動と比較表示でも崩れない。

## 6. 設定とカーネルの値の対応

QML の書き込み口は 3 種類: ON/OFF は `player.<名前>`（`gaussian` / `sobel` …）、値は `player.setFilterParam(key, v)`、
トーンカーブは `player.setCurvePoints(ch, pts)`、係数は `player.gaussianKernel` / `averagingKernel`（`FilterKernel`）。
処理パスの値は `ProcParams`（`procparams.cpp`）、表示ツールの値は `renderDisplay` が `dispgpu::ViewArgs` に作る。

| 機能 | ON/OFF（`g_AppSettings`） | 値（setFilterParam のキー → `g_AppSettings`） | カーネルへ渡す値（変換） |
|---|---|---|---|
| 画像補正 | `colorEnabled` | brightness / contrast / shadows / highlights（-100..100）、gamma100（10..300） | brightness = /200、contrast = 1 + /100、shadows / highlights = /100、gamma = /100 |
| 色補正 | `rgbEnabled` | temperature / tint（-100..100）、saturation（0..200）、gainR/G/B（0..200）、offsetR/G/B（-100..100）、gammaR/G/B（10..300） | wb（色温度 t・ティント m から (1+0.25t, 1−0.25m, 1−0.25t) を輝度で割る）、gain = /100、offset = /200、rgbGamma = /100、saturation = /100 |
| トーンカーブ | `curveEnabled` | `curve_pts[0..3]`（"入力:出力,..."。0 = RGB、1..3 = R/G/B） | 合成済みの表（5.1） |
| ガウシアン | `gaussianfilterEnabled` | gaussianMode（0 / 1）、sharpenAmount（0..500）。係数は `FilterKernel` | gaussianMode、sharpenAmount = /100、係数 |
| ソーベル | `sobelfilterEnabled` | sobelMode（0 / 1）、peakingThreshold（0..100）、peakingColor（0..4） | sobelMode = 1 / 2、peakThreshold = /100、peakColor（赤・緑・青・黄・白） |
| 平均化 | `averagingfilterEnabled` | 係数は `FilterKernel` | 係数 |
| 比較表示 | `compareEnabled` | compareDir（0 左右 / 1 上下）、comparePos（0..1000） | compareOn / compareDir / comparePos = /1000 |
| チャンネル | `channelEnabled` | channelMode（0 R / 1 G / 2 B / 3 輝度） | channel（OFF は -1） |
| ゼブラ | `zebraEnabled` | zebraHighOn / zebraHighLevel、zebraLowOn / zebraLowLevel（輝度 %） | zebraHighOn / zebraHigh = /100、zebraLowOn / zebraLow = /100 |
| タイル境界 | `seamEnabled` | seamGrid、seamHighlight、seamThreshold（1..64、8bit 階調）、seamGridColor、seamHighlightColor | seamOn、seamThr = /255、seamColor（線は QML 側） |
| スポイト | `eyedropperEnabled` | eyedropperMode（0 補正後 / 1 補正前 / 2 両方） | —（10 節） |

- ini は `[Filter]` セクション（`logfile_control.cpp`。キーは `g_AppSettings` の名前とほぼ同じ。R/G/B は `rgb_gain_0..2` など、
  トーンカーブは `curve_master` / `curve_r` / `curve_g` / `curve_b`）。終了時に保存。係数の直接編集だけは保存しない（サイズ・σ・正規化は残る）。
- 映像の大きさに比例させる値（ゼブラの縞の幅、比較の線の太さ、タイル境界の帯の幅）は `renderDisplay` が毎コマ決める（元画像の画素で）。

## 7. 係数とトーンカーブ

### 7.1 FilterKernel（`filterkernel.*`）

- ガウシアン（`Kind::Gaussian`）と平均化（`Kind::Box`）で 1 つずつ（`player.gaussianKernel` / `averagingKernel`）。
- サイズ 3 / 5 / 7 / 9 と σ（ガウシアンのみ）から係数を作る。セルを直接書き換えると `custom = true`（ini には保存しない）。
  正規化 ON ならカーネルには合計で割った値を渡す。サイズ・σ の変更とリセットで作り直す。
- `changed()` → `PlayerController` が `VideoEngine::setFilterKernel` → `kernel_change_flag` → 次の描画で `ProcParams::update`。

### 7.2 ToneCurve（`tonecurve.*`）

- 点は 0..255 の整数（x = 入力、y = 出力）、両端を必ず持つ、最大 16 点。点の間は単調 3 次補間（Fritsch–Carlson）で波打たない。
- 文字列 "0:0,64:52,255:255" ⇔ 点（壊れていれば直線、範囲外は収め、x で並べ替え、同じ x はまとめる）⇔ 256 段の表。
- UI の描画（`curveLut`）と処理パスの表（5.1）で同じ関数を使う。

## 8. 表示用の縮小と表示ツール（display_view.cu）

`renderDisplay`（`videoengine_display.cpp`）が、全解像度の処理後から VideoItem が映す範囲だけを表示の大きさにして、裏の組のテクスチャ
（RGBA16F。半精度で書く）へ書く。出力 1 画素 1 スレッド。

- **HDR 素材**は全解像度の処理後（リニアの RGBA16F）から直接作り、縮小の後で 1 回だけ SDR に圧縮するか HDR 用の値にする（`RENDER_CORE.md` 1.5）。
- **映す範囲**: VideoItem が `setView`（元画像の範囲と画面の画素数）で渡し、次に描くコマから使う。新しいコマが来ない（一時停止など）
  ときは今のコマを描き直す（`redisplay`。再生中は 40ms 以内に次のコマが来るのでそれに任せる）。それまでの間は、VideoItem が
  表のコマが映している範囲から読み替えて貼る。拡大表示では上下左右に表示の大きさの 1/4 ずつ余分に描いておく（パンした直後に端が
  黒く抜けない）。組のテクスチャの大きさは窓がある画面 × 余白の分（`displayCap_`。`RENDER_CORE.md` 6.1）。
- **縮小**: 出力 1 画素が覆う元画像の範囲を縦横 n 等分（n = 範囲の幅 / 2 の切り上げ、最大 4。`kViewMaxTaps`）し、各区画の中心で
  線形補間を読んで平均する（4 倍までの縮小なら範囲を全部覆う）。`CUDA_VIEWER_VIEW_TAPS=1〜4` で上限を変えられる（測り比べる用）。
  全画素の面積平均は 16K で 3ms 余り。**拡大**は元の 1 画素が画面の 1.5px 以上なら最近傍、それ未満は線形補間。
  - 読みを 1 回にしていたころ（2026-12 まで。以前の GL の画面描画と同じ）は、4K を WQHD（125%）のウィンドウに出すような 2〜4 倍の
    縮小で、木の葉など細かい模様が動くとチラついた（MPC-BE ではほぼ出ない）。1 回の読みは、読む位置が元の画素の中心に乗る所では
    1 画素をそのまま拾う（間引きと同じ）ので、拾い方が場所とコマで変わる。`TAPS=2`・`4` でかなり収まったので、既定を上限いっぱいにした。
  - 代わりに重い動画では表示用 GPU の時間が増える。16K60p 8 タイル 8bit・4 倍速 = 240fps・vsync オフ・マルチ GPU デコードの実測:
    表示用 GPU は sm 98%・mem 81%（`nvidia-smi dmon -s u`。読み 1 回でも 4 回でも同じ）で時間に余裕が無く、足した時間がそのまま fps に出る。
    読み 4 回は 1 回に比べ Display 0.47 → 0.74ms・Decode (wait) も伸びて 238 → 232fps 前後。
  - これを取り戻す案（32K で要る。`PLAN_32K.md` の 3-2）: 全解像度を最後に書くカーネル（処理パスが全部 OFF なら変換のカーネル）で
    縮小版を一緒に書き、表示はそれを読む。8 タイル 8bit の変換（`decode_rows`）だけで横 4 × 縦 2 の平均を試作した結果は、範囲いっぱい読んで
    Convert +0.21ms・Display −0.24ms で、読み 1 回と差し引き同じ（読み 4 回より約 0.3ms 安い）。Convert の増分は 8 画素の YUV → RGB の
    計算のやり直しで、全解像度を書くループで 4 画素ずつ受け持って値を足せば減らせる。4 倍未満の縮小には 1/2 の段も要る（試作は git の 020906c）。
- **表示ツール**（順番と式は旧 `zebra.frag` と同じ。長さは元画像の画素）:
  1. **比較表示**: 境目の片側に補正前（全解像度の入力）を出し、境目に白線（縮小表示では出力 1 画素より細くしない）。
     境目の位置は画面上のドラッグで変える（QML 側。0.1% 単位）。
  2. **チャンネル表示**: R / G / B / 輝度のどれかを白黒で。
  3. **ゼブラ**: 輝度（Rec.709、チャンネル表示の前の色）が上限以上 → 黒の斜め縞、下限以下 → 青の斜め縞。縞の幅は映像の高さに比例（8K で約 40px）。
  4. **タイル境界の段差**: 境界をまたぐ差が、両側の内側の差より不自然に大きい所を色で強調（補正前で判定するのでフィルタの影響を受けない。
     境界に沿って前後 2 画素の平均でノイズを抑える）。タイル分割の動画（`width_scale × height_scale > 1`）で、大きさがタイル数で割り切れるときだけ。
- **画面上の重ね表示（QML。映像には描かない）**: タイルの境界線とタイル番号（`MainView.qml` の `tileGrid`）、拡大時の画素グリッド（`pixGrid`）、
  スポイトの枠と値（`eye`）、比較の「補正前 / 補正後」のラベルとドラッグ（`cmpLabels`）。

### 8.1 向き（回転・反転。`cuda_kernels/orientation.h`）

- 全解像度の画像・画像処理・ヒストグラム・書き出しは、デコードしたままの向き。**画面に描くとき・画像を保存するとき・スポイト**だけが向きを直して読む。
- 向きは 3 ビット（`TurnBits`）: 表示の位置の x と y を入れ替え（`kTurnSwap`）、元画像の幅 / 高さから引く（`kTurnFlipX` / `kTurnFlipY`）と元画像の位置になる。
  90° ごとの回転と反転の 8 通りが表せる。
- **画面側の座標（映す範囲・ズーム・比較の境目・スポイト・`VideoEngine::displaySize`）はすべて向きを直した後**。display_view.cu は出力の画素の範囲を
  この座標で決め、画素を読む所だけ `turnToSource` で元画像の位置にする。比較の左右・縞・市松模様は見えている向き、タイル境界の段差は元画像の位置で調べる。
- 最初の向きはファイルから: 動画の表示行列（`turnFromMatrix`）、JPEG・PNG の EXIF と TIFF の Orientation（`imageOrientation`）。連番は最初の 1 枚のもの。
  `PlayerController::turnView` で変える。前後の画像へ移るとその画像の指定に戻り、同じファイルを開き直すとき（レイヤー・デコード設定・連番と 1 枚の切り替え）は保つ（`turnWanted_`）。
- 変えた直後の描画は、まだ前の向きの絵（`Slot::turn`）を前の形のまま出す（新しい絵が来るまでの 1 回だけ。`VideoItem::updatePaintNode`）。
- 画像保存は `turn_copy_kernel` で直した写しを作ってから圧縮する（その分のメモリが 1 枚増える）。

### 8.2 VR と立体（`cuda_kernels/vr_view.h`）

- 変えるのは表示だけ。全解像度の画像・画像処理・ヒストグラム・波形・書き出しは元の並びのまま。書き出した動画に VR の記載は付けない（ファイル名の目印で見分ける）。
- **形式を決める**（`src/qmlui/player/vrsource.*`、`PlayerController::applyVr`。大きさが分かった後・最初のコマの前）:
  - 投影: 手で選んだもの → ファイルの記載（`AV_PKT_DATA_SPHERICAL`。範囲の書かれた正距円筒も）→ ファイル名（`180`・`360`・`vr180` など。番号と間違えないように縦横比も見る）。
  - 立体の並び: 手で選んだもの → ファイルの記載（`AV_PKT_DATA_STEREO3D`。MV-HEVC は並んでいないので「なし」）→ ファイル名（`sbs`・`lr`・`tb`・`ou` など。短いものは VR か `3d` の語があるときだけ）
    → 縦横比（VR のときだけ。片目は 360° が 2:1、180° と魚眼が 1:1、キューブマップが 3:2。`stereoFromRatio`）。`rl`・`bt` と記載の反転は右目が先。
    手で別の並びを選んだら、読み取った「右目が先」「半分に縮めた」は使わない。
  - 「オフ」は展開も切り出しもしない元の画像。選んだものは別のファイルを開くと自動に戻る。連番のファイル名は見ない。
  - 魚眼の角度: ファイル名（`_fisheye190`・`_mkx_200`・`vrca220`・`rf52`。数字が無ければレンズごとの値）か、ファイルの記載（Apple。`horizontal_field_of_view`）。
  - EAC は FFmpeg が記載を読めない（YouTube の並びの番号を知らず、何も渡さない）ので、ファイル名（`360` と `eac`）か手で選ぶ。
  - MV-HEVC（空間ビデオ）は `AV_DISPOSITION_MULTILAYER` で見分け、基本の映像だけを映す（`DECODE_CORE.md` 4.2）。
- **式**: 向きを直した画像から片目の範囲（`VrSource::eyeRect`）を取り、見回す形式は出力の画素ごとに視線の向き → 片目の絵の位置を求める。
  カーネルと CPU（スポイトの `screenToSource`、見回しのかけ直し）で同じ関数を使う:
  1. `vrArgs(素材の形式, 画像の大きさ)`: 片目の範囲と、形式ごとの決まった値
  2. `vrAim(…, VrAxes, 正面が来る位置, 焦点距離)`: 見る向き。`VrAxes` は絵の右・下・奥の 3 本の軸で、画面では角度から作る（`vrAxes(VrLook)`）
  3. `vrUnproject(…, 画素)`: 視線の向き → 片目の絵の位置。形式を足すときはここに式を足す

  | 形式 | 式 | 並び・片目の縦横比 |
  |---|---|---|
  | `VR_EQUIRECT` 正距円筒 | 経度・緯度に比例 | 360° は 2:1、180° は 1:1、一部だけのものは記載の範囲 |
  | `VR_FISHEYE` 魚眼 | 中心からの距離が正面からの角度に比例（等距離射影） | 片目いっぱいの円。直径の角度 180・190・200・220° と記載の値 |
  | `VR_CUBE` キューブマップ | 面の上の位置（tan） | 3×2（右 左 上 / 下 前 後）。縦横比で 6×1・1×6 |
  | `VR_EAC` | 面の中が角度に比例（atan） | 左 前 右 / 下 後 上（下の段は横倒し）、まわり 2 画素は余白。左右の立体は片目ずつ左へ 90° 倒してある |

  - キューブマップの上下の面は、FFmpeg の `v360`・Facebook の並びと、ファイルに記載する Google の並びで 180° 違う（`poleTurn`）。
    記載があれば後者、ファイル名や手で選んだときは前者。面の外の画素は拾わない（隣の面とつながっていないため）。
  - 魚眼は、レンズごとの細かい曲がり（MKX200 など）は直さない。ずれが見える素材があれば式を足す。
- **読み方**（`display_view.cu` の `vrFiltered`）: 隣の画素までの動きから覆う範囲を見積もり、縦横 1〜`maxTaps` 個を線形補間で読んで平均（位置は 1 つずつ式で出す）。
  360° は左右の端をまたいで補間し、それ以外の端は隣の目を拾わない。180°・魚眼の端は 4×4 で読んで境目をなめらかにし、外は黒。
  カーネルは別（`display_view_vr_*`）なので、普通の動画の表示は変わらない。
- **画面**: 見回す形式は表示枠いっぱいに映す。見ている向き・画角（`VrLook`）は VideoItem が持ち、`setView` で渡す（ドラッグ・ホイール・ダブルクリック）。
  再生中は、頼まれた範囲の外側に上下左右 1/4 ずつ余分に描いておき（`kOverscan`）、次のコマが来るまで VideoItem が見る向きの変わった分をかけ直して出す
  （`paintSphere`・`vrReproject`。64×36 の格子に貼る）。コマの間の vblank でも、次のコマに障らないときは描く（`RENDER_CORE.md` 1.2）ので、fps の低い動画でも滑らかに動く。余白を使い切るほど急に振ったときは、収まる所まで追う（`vrWarpLook`）。
  比較表示のときは境目の線が画面に固定なので、かけ直さない（動画の fps で動く）。比較の境目・ゼブラの縞は画面の上の長さ。タイルの線・画素グリッド・回転と反転は使わない。
- **立体だけ**（3D 映画。`VR_FLAT`）: 片目の範囲を普通の動画と同じように映す（ズームも同じ）。縮めて並べたものは元の縦横比に伸ばす（縦横比で判定）。
- 速さ重視のフィルタ（5.7）は使わず、いつも全画素。比較・スポイト・タイル境界のときは、補正前を全部書く（`writeArea`）。
- **画像保存**: 見えている画面（SDR。表示ツールと画面のガンマなし、画面の画素数）か元の画像かを設定で選ぶ（`screenshot_vr_view`、`drawShotView`）。
  全解像度の画像と同じ形式（RGBA8 / RGBA16）に描いてから先は、普通の保存と同じ道を通る（11 節。8bit で保存するときのディザも同じ）。
- **HMD で使い回す所**（まだ。次の段階）: `vr_view.h` の式とカーネルはそのまま使える。足すのは次の 3 つ。
  - 見る向き: 頭の姿勢から `VrAxes` を作る（首をかしげた向きも表せる）。`VrLook` と角度の画角は画面用。
  - 絵の出し先: 目ごとに `VrSource::eye` を変えて 2 枚描く。HMD の絵は正面が真ん中に無いので `vrAim` の位置をずらす（縦横で画角が違うなら、焦点距離も縦横で分ける）。
  - 見回しのかけ直し（`paintSphere`・`requestLookDraw`）は画面用。HMD では OpenXR のランタイムがする。
- 計算の確認（2026-12-28、カーネルの中身を CPU で実行。首をかしげた向き・ずれた正面も）: 向き 7 通り・画角 30〜120° で式との差 1/255 以内、FFmpeg の `v360` との差 最大 2/255、
  左右・上下・右目が先・縮めた並び・180° の外側・つなぎ目・真上と真下も一致。確認用の動画は `tools/test_vr`。
  魚眼（180〜220°）・キューブマップ（3 通りの並び・Google の向き・余白つき）・EAC（片目・左右の立体）は、FFmpeg の `v360` で作った絵を展開して式と比べ、差 最大 2/255
  （向き 9 通り。真上・真下・真後ろ・面の角を含む）。
- 実機（2026-12-28、360° / 180° と立体）: 形式の自動判定・展開・目の切り替え・画像保存（計算した絵と差 1/255）が期待どおり。24fps の素材の見回しは録画（30fps）の全コマで動く。
  16K60 10bit（2×2 タイル）を 360° で映して 60fps、Display 0.71 ms。
- 実機（2026-12-28、魚眼・キューブマップ・EAC）: `tools/test_vr` の 4 本とも自動判定・展開・上下の面の向きが正しく、面の境目にずれなし。
  16K60 10bit（2×2 タイル。AV1 と HEVC）を各形式で映して 60fps、Display 0.4〜0.6 ms（ヒストグラム・波形・性能パネルを出したまま）。
- まだ: 本物の MV-HEVC、HDR の VR 素材。両目を出すのは HMD の段階（MV-HEVC のもう一方の目は、Ada では NVDEC で出せない）。

## 9. ヒストグラム

- `histgram_flag` が ON のとき、表示モードの毎コマ（エンコード中は動かない）。
- 集計: 全解像度の処理後（texture object `tex`）から CUDA で数える（`calc_histgram` 256 段 / `calc_histgram_rgba16` 1024 段）。
  変換のストリームの上で、処理パスの後・表示の前。
- 読み出し: 度数を読み出しの輪（`histReads_`。ピン留め 8 枠）の次の枠へ非同期でコピーし、終わりの印を付ける。裏の組には通し番号だけ付ける
  （`histogramToBack`）。輪を組と別に持つのは、vsync オフでは表のコマの読み出しが終わる前に次のコマが表に入るため
  （表を外れたコマの結果も「読み出しが終わった一番新しいもの」として使う）。輪の仕組み（`HostRead`・`prepareRead`・`newestRead`）は波形と共通。
  ファイルを閉じると前の結果を捨てる（`resetScopes`）。
- 表示: 描画の sync で、表のコマまでのうち読み出しが終わった一番新しいものを写し（待たない）、統計（最小・最大・平均・縦軸の最大と目盛り）を
  作る（`frontHistogram` / `updateHistStats`）。`HistogramItem` がその度数から線を描く（シーングラフの頂点。背景・目盛りの数字は QML の
  `HistogramPanel`）。線・統計とも画面に出ているコマのもの。
- 値は `player.histogram`（`histStats()`。統計は 8bit 経路 0..255 / 10bit 経路 0..1023、`bins` = 256 / 1024）。
- 経緯: GL の頃は CUDA で集計すると GL ⇔ CUDA の受け渡し（map の GL 待ち 中央値 19.6ms）がフレームの途中に入り、GL のコンピュートシェーダに
  移していた。今は全解像度の画像が CUDA の array なので受け渡しが無く、CUDA に戻した。

### 9.2 波形モニター

- `wave_flag` が ON のとき、ヒストグラムと同じ所（処理パスの後・表示の前）で毎コマ。画面だけで、保存・書き出しには入らない。
- 横 = 画面の左右の位置（回転・反転した後の向き。ズームには関係なく画像全体）、縦 = 値。種類（`WaveMode`）は 輝度 / RGB を重ねる / パレード。
  - SDR（LUT の結果が SDR の Log も）: 処理後の R'G'B' と Y' の 0〜100%。
  - HDR 素材（PQ・HLG・LUT なしの Log）: 圧縮する前の明るさ。PQ の目盛りで 0〜10000 nit（ヒストグラムは SDR に圧縮した値なので、値の意味が違う）。
- 集計（`waveform.cu`・`waveform.h`、`CUDA_ImageProcess::waveform`）: 1 ブロック（1024 スレッド）が線の画像の 1 列を受け持ち、その範囲の全画素を shared メモリの 512 段に数えて、
  そのまま色にして書く。768 × 512 の RGBA8。書く列がブロックごとに別なので、全体への atomicAdd が無い。パレードは 256 列を 3 か所へ書く。
  - 値は素材の 1 段の幅に散らす（画素の位置で決まる乱数。毎コマ同じ。`pixel_noise.h`）。散らさないと、段の間の隙間が横縞に見える。段が飛んでいる映像（8bit の Log を LUT で広げたものなど）の縞は残る。
  - 線の明るさは列の中の割合の平方根（`waveGlow`）。1 画素だけの明るい点も薄く見える。
  - 高さが 4320 を超える動画の再生中は、8 行ずつの帯を飛ばして読む（16K で 2 本に 1 本。コマごとに読む帯を替える）。止まると全部読み直す（`rerenderNeeded`）。
    2 本に 1 本なら、高さ 16 画素以上のものは 1 コマでも必ず拾う。4 本に 1 本にすると、同じ 16 画素で 28% 見落とし、線の点の約 1 割が消える（CPU で計算）ので、これ以上は飛ばさない。
  - 同じ条件でヒストグラムも出しているときは、1 コマごとに片方ずつ集計する（`scopesToBack`）。更新はそれぞれ 2 コマに 1 回で、1 回の集計の中身は変えない。
    毎コマ両方だと、16K60 の Log ＋ LUT で 48fps に落ちた。HUD の Histogram / Waveform は、集計した 1 回の時間。
- 読み出しと表示（`videoengine_scope.cpp`・`WaveformItem`）: 読み出しの輪はヒストグラムと共通の仕組み（8 枠、組には通し番号）。画像を貼るだけで、CPU では計算しない。
- 目盛りは `player.waveTicks`、パネルは `WaveformPanel`。時間は性能 HUD の Waveform。
- 計算の確認（2026-12-28、カーネルの中身を CPU で実行）: 階調の列の中心が期待値と 0.8 段（512 段中）以内、平らな色の R / G / B が 0.1% 以内、向き 7 通りが先に回した画像の結果と同じ。
- 実機（2026-12-28、RTX 5000 Ada）: SDR と PQ のチャートの段が目盛りどおり。一時停止中の設定変更にも追従。
  16K60 10bit は、SDR ＋ ヒストグラムで 60fps（Waveform は輝度・RGB 1.0〜1.1ms、パレード 1.6ms）、Log ＋ LUT（ヒストグラムなし）で 60fps（パレード 1.7ms）。
  Log ＋ LUT ＋ ヒストグラム（交互に集計）は 60fps（パレードでも。表示間隔 16.7ms、σ 0.06ms）だが余裕は少なく、ときどき短く 30fps に落ちる。

## 10. スポイト

- `eyedropperEnabled` のとき、QML がマウス位置を `player.pickPixel(nx, ny)`（映像に対する 0..1）で渡す → `setPickRequest`。
- 描画したコマごとに、その位置の 1 画素を **補正後**（処理後）と **補正前**（入力）から（どちらも上から数える）
  ピン留めしたホストメモリへ `cudaMemcpy2DFromArrayAsync` で積み、イベントで完了を確かめる（`pickIssue` / `pickCollect`。CPU は待たない）。
  画面の位置から元画像の画素へは `screenToSource`（回転・反転と VR の展開を戻す）。VR・立体では、表示する X・Y も元画像の位置。
- 結果には「どのフレームの値か」を付けて `pickUpdated` → `player.pick`。10bit 経路は RGBA16 を 0..1023 に四捨五入して返す（`bits: 10`）。

## 11. 画像保存

- `player.screenshot()` → `screenshot_flag` → 次の `renderToBack` の処理パスの後で `doScreenshot`（表示ツールは入らない）。
- VR・立体の素材は、展開した画面を保存することもできる（8.2）。このときだけ、写しの代わりに表示用 GPU で描く。
- `src/qmlui/engine/videoengine_screenshot.cpp`。写し先・作業領域は常駐させず、保存のたびに作って終わったら放す
  （32K 10bit で写し先だけ 4.25 GB。表示用 GPU に常駐させると再生の余裕を食い、保存の作業領域が取れずに OOM になった）。
- 保存する GPU: VRAM の空き（NVML）がいちばん多い GPU。候補は表示用 GPU と primary context がもう動いている GPU
  （動いていない GPU に作ると、後でその GPU をデコードに使うときに FFmpeg の primary_ctx が失敗する）。
  必要な量（写し先 ＋ 8bit の写し先 ＋ `gpuimg::Encoder` の作業 256MB × 7 ＋ 残し 0.5GB）が入らなければ保存しない。
- 全解像度の処理後を面ごとにその GPU の写し先へ `cudaMemcpy3DPeerAsync`（変換のストリーム。次のコマが処理後を書き換える前。
  圧縮はしない）→ 保存のストリームが写しの終わりを待つ → 10bit で 8bit 保存なら写し先を texture にして `rgba16_to_rgba8_tex`
  → スレッドプールでその GPU の `gpuimg::Encoder(dev, 256MB)` で `save`（上の行から並ぶので反転しない）→ 全部放す。
  保存中に次の要求が来たら見送る（`screenshotSaving`）。終わったら `screenshot_finished`。
- 保存できなかったとき（VRAM 不足・確保やコピーの失敗・書き出しの失敗）は `screenshotFailed(level, title, text)` を出し、
  `PlayerController` が AlertDialog で知らせる（以前はログだけで、保存できたように見えていた。2026-12-12）。
- 保存中は操作パネルの「保存」と「保存先・形式」のボタンを無効にする（`controlsEnabled`）。
- 形式: PNG / TIFF / JPEG / BMP（`ScreenshotSettings`、ini `[Screenshot]`）。
  - 10bit 経路の PNG / TIFF は `screenshot_depth = "16"` なら RGBA16 のまま 16bit で保存（`gpuimg::Image::rgba16`）。
  - それ以外（JPEG / BMP、8bit を選んだ PNG / TIFF）は `rgba16_to_rgba8_tex` で 8bit に四捨五入（`screenshot_dither` でディザ）。
- **透明度のある画像（2026-12-23）**: 背景が市松模様で PNG / TIFF なら透明のまま保存する。黒・白は重ねた見た目どおり、
  「透明度を無視」と JPEG / BMP は不透明（JPEG / BMP の市松模様は黒）。
  - 表示用の入力は黒と重ねてあり、半透明の所の元の色が残っていない（割り戻すと 8bit では A の小さい所ほど色がずれる）。
    そこで `upload` の中で `shotWithAlpha` が、元の色のまま変換（`ALPHA_BG_KEEP`）→ 処理パス → 入力の A を処理後へ戻す
    （`alpha_copy_kernel`）→ 写し、の後でいつもの変換をやり直す。止まっているときは `rerender` が `upload` へ回す。追加の VRAM は要らない。
  - 処理が無ければ、8bit / 16bit の PNG は RGB も A も元の値のまま。浮動小数（EXR。アルファが掛かっている）は割って戻してから sRGB にする。
  - 処理パスは透明な所に隠れている色も使うので、ぼかしなどでは縁に隠れた色が混ざることがある。
- 保存先は `saveScreenshot_folder`（無ければホーム）。名前は `screenshot_<動画の名前>_No.<コマ番号>`。同じ名前があれば上書きせず、後ろに
  `_2`、`_3` … を付ける（2026-12-26。以前は上書きしていて、設定を変えて比べるときに前の 1 枚が消えた）。

## 12. エンコードへの受け渡し

- エンコード中は `renderToBack` が処理パスの後で `encodeFrame` を呼んで戻る（ヒストグラム・波形・表示・スポイトは動かない）。
- 処理の終わりの印（`encode_ready_event`）と全解像度の処理後の texture object を `save_encode::encode` へ渡す。エンコーダの変換が
  読み終える印（`convertDone`）を変換のストリームに待たせてから、次のコマの変換・処理を積む（同じ全解像度の画像に書くため）。
  続きは `ENCODE_CORE.md`。

## 13. 性能計測のフック（PerfMeter）

| 段 | 測る場所 | 方法 |
|---|---|---|
| Convert | `upload` の変換カーネルの前後 | `interop_stream` の CUDA イベント |
| Filters | 処理パスの前後（`filterCudaBegin` / `filterCudaEnd`） | 同上 |
| Display | 表示用の縮小と表示ツールの前後（`displayCudaBegin` / `displayCudaEnd`） | 同上 |
| Histogram | ヒストグラムの集計の前後（`histCudaBegin` / `histCudaEnd`） | 同上 |
| Waveform | 波形モニターの集計の前後（`waveCudaBegin` / `waveCudaEnd`） | 同上 |
| Upload (CPU) | `upload` 全体 | CPU の実時間 |
| Upload interval | `upload` の先頭どうし（`PerfMeter::frameBegin`） | CPU の実時間 |
| Present interval・Upload→present・Skipped frames | 画面に出たコマ（`RENDER_CORE.md` 8） | CPU の実時間（画面に入った合図の時刻） |

- GPU の結果は後から届くので、4 コマ分のイベントの輪で受け、届いたものだけ集計する（待たない。輪が全部結果待ちならそのコマは GPU 側を測らない）。
- HUD が OFF の間は各フックが即 return する（イベントも記録しない）。値の意味は `QML_UI_CORE.md` の 4.4。
- 画面に出たコマの測り方・CSV の列・実測は `RENDER_CORE.md` 8・9 章。

## 14. 画像処理を 1 つ足す手順

1. **設定**: `AppSettings`（`__global__.h`）に ON/OFF と値を足す。`logfile_control.cpp` の `[Filter]` に読み書きを足す。
2. **処理パスなら**: `ProcParams`（`procparams.*`）に値と ON/OFF を足し、`update` / `readSwitches` で設定から作る。
   カーネルは `proc_filters.cu` に `*Body` のテンプレートを足して `PROC_FILTER_KERNELS` に並べ、起動口を `cuda_imageprocess.cpp`
   （extern "C" の宣言と `proc_*`）に、並びを `cuda_imageprocess_filters.cpp` の `proc_into` と `proc_is_identity` に足す。
   **表示ツールなら**: `dispgpu::ViewArgs`（`display_view.h`）に値を足し、`display_view.cu` の表示ツールの並びに足して、
   `renderDisplay` で設定から値を作る（全解像度の処理後は変えないこと）。
3. **QML との窓口**: `PlayerController` に ON/OFF の `Q_PROPERTY`（`filterChanged`）を足し、値は `setFilterParam` / `filterParams` のキーに足す。
   変更したら `engine_->filter_change_flag = true`。
4. **UI**: `qml/params/` に `XxxParams.qml` を作り（`import ".."` を書く）`FilterPanel` のタブに置く。`qml.qrc` と `qml/qmldir` に登録して qmake（`QML_UI_CORE.md` の 1 節）。
5. **確認**: 8bit / 10bit の両方の素材、ヒストグラム・画像保存・エンコードに入るか（表示ツールなら入らないか）、
   拡大・縮小・パンの表示。
6. **資料**: この資料の 5 / 6 / 8 節と `manual.html` の「画像処理」。

## 15. 経緯（GL の経路を外すまで）

- 以前の QML 版は engine の GL の文脈で、入力テクスチャ → シェーダの処理パス（fbo / tempfbo を交互に）→ 表示専用パス（`zebra.frag`）
  → GL のコンピュートシェーダのヒストグラム、とすべて GL で描き、Qt Quick と GL の文脈を共有して表示していた。
- 移行の 1 段階で処理パスを CUDA にし（`CUDA_VIEWER_PROC=gl / compare` で GL 版と比べられるようにした）、D3D11 化の 2-1 で全解像度の
  画像を CUDA の array（`FrameStore`）にして、表示用の縮小と表示ツール・ヒストグラムを CUDA に、2-2 で表示を D3D11 にした。
  2-3（2026-12）で比べる用の GL 版の処理パス（`GlReferenceProc`）・差の集計（`[proc-compare]`）・`CUDA_VIEWER_FRAMES=gl`・engine の GL の文脈を削除した。
  2026-12-10 に Widgets 版（GLWidget・MainWindow・`shaders/`）も削除し、GL はアプリから無くなった。
- **GL 版と CUDA 版を比べた結果**（16K、8bit / 10bit。`CUDA_VIEWER_PROC=compare`）: パス単体の差は 1 段以内（素通しは 0）。差は `pow` の精度・丸めの違い。
  例外は 2 つで、どちらも CUDA 版の誤りではない: ピーキングはしきい値ぎりぎりの画素で「超える / 超えない」が入れ替わって
  1 コマ数画素が数十段跳ぶ。10bit のトーンカーブは GL の 1D テクスチャの線形補間が端数を 1/256 に丸めるため、急なカーブで
  GL 側が数十段（1/65535 単位）ずれる（CUDA は float のまま補間）。
- 端の扱い: GL の頃は既定の REPEAT で、畳み込みのパスが端の数画素に反対側の端の画素を混ぜていた（CUDA 版を入れるときに CLAMP_TO_EDGE に直した）。
  上下反転: GL の頃は CUDA が書いた入力が上下逆で、1 パス目だけ反転していた。今はどこでも反転しない。
