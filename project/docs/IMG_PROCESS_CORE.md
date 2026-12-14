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
    PROC --> H[ヒストグラム（CUDA で集計）]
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
| `src/qmlui/videoengine.cpp` | `upload`（変換）、`FBO_Rendering`（1 コマの処理の流れ。名前は GL の頃のまま）、処理パスの呼び出し、スポイト、画像保存、エンコードへの受け渡し |
| `src/qmlui/videoengine_display.cpp` | 映す範囲（`setView`）、表示用の縮小と表示ツール（`renderDisplay`）、一時停止中の描き直し（`redisplay`）、ヒストグラム |
| `src/qmlui/videoengine_ring.cpp` | 組の輪（`RENDER_CORE.md` 6） |
| `src/imageprocess/framestore.*` | 全解像度の入力・処理後（CUDA の array・surface・texture object） |
| `src/imageprocess/d3d11planes.*` | その array を D3D11 のテクスチャとして作り CUDA に取り込む（既定の置き場。3.2） |
| `src/qmlui/displaytexture.*` | 組のテクスチャ（D3D11 の RGBA16F を CUDA に取り込み、surface で書く） |
| `src/imageprocess/cuda_imageprocess.*` | CUDA カーネルの起動口（変換・ヒストグラム・画像保存・処理パス `proc_*`・表示 `display_view`）。CUDA のカーネルはすべてここから起動する |
| `src/imageprocess/cuda_imageprocess_filters.cpp` | 処理パスの並び・パスの間のバッファ・トーンカーブの表（5 節） |
| `src/imageprocess/procparams.*` | 処理パスの値（設定・係数 → カーネルの引数。6 節） |
| `cuda_kernels/proc_filters.*` | 処理パスのカーネル（color / 畳み込み / sobel / 素通し。rgba8 / rgba16 の extern "C" カーネル）と引数の構造体 |
| `cuda_kernels/display_view.*` | 表示用の縮小と表示ツールのカーネルと引数（`dispgpu::ViewArgs`） |
| `cuda_kernels/histogram_8bit.cu` / `histogram_10bit.cu` | ヒストグラムの集計（256 段 / 1024 段） |
| `cuda_kernels/encode_10bit.cu` | `rgba16_to_rgba8_tex`（10bit 経路の画像保存を 8bit にする） |
| `src/qmlui/filterkernel.*` | ガウシアン / 平均化の係数（サイズ・σ・正規化・直接編集） |
| `src/qmlui/tonecurve.*` | トーンカーブの点 ⇔ 文字列 ⇔ 256 段の表（単調 3 次補間） |
| `src/qmlui/playercontroller.*` | QML からの設定変更（`setFilterParam` ほか）→ `g_AppSettings` → `filter_change_flag` |
| `src/qmlui/videoitem.*` | `VideoItem`（表の組を貼る）/ `HistogramItem`（表のコマの度数から線を描く） |
| `src/qmlui/perfmeter.*` | 段ごとの時間（性能 HUD。13 節） |
| `src/main/__global__.h` | `AppSettings`（画像処理・表示ツールの設定はすべてここ。ini の `[Filter]`） |
| `src/info/logfile_control.cpp` | ini の読み書き |

## 3. 資源

### 3.1 ストリームとスレッド

- engine の仕事はすべて GUI スレッドから、変換のストリーム `interop_stream` に順に積む（変換 → 処理パス → ヒストグラム → 表示 →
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
    VE->>VE: FBO_Rendering: 書く組を用意（acquireBack）
    VE->>CU: 処理パス → 全解像度の処理後
    opt 画像保存の要求
        VE->>CU: 処理後をコピー → 別スレッドで圧縮・保存
    end
    alt エンコード中
        VE->>CU: 処理後を save_encode へ（表示はしない）
    else 通常
        VE->>CU: ヒストグラム（ON のとき）→ ピン留めメモリへ
        VE->>CU: 組が描画に読み終えられるのを待つ → 表示用の縮小と表示ツール → 裏の組
        VE->>CU: スポイトのコピー（ON のとき。待たない）
        VE->>VE: commitBack（wrote の合図）→ 処理済みへ（出してよい sync 付き）
    end
    SG->>SG: sync: syncFront（出してよい処理済みを表へ）→ wrote を GPU で待って表を貼る
    SG->>SG: 描く → drawn → Present → vblankDrawIssued → 次のコマの upload
```

- 一時停止中に設定を変えたときは `rerender`（全解像度の入力はそのままで `FBO_Rendering` だけ）。デコーダは止まっている間も同じコマを
  再生の刻みごとに送り直してくる（ハンドシェイクを回すため）ので、描き直すのは前に描いたコマから変わったときだけ
  （`rerenderNeeded`: 別のコマ・処理の設定や係数・画像保存の要求・ヒストグラムの ON/OFF）。スポイトは描き直さずに読む。
  以前は送り直しのたびに描き直していて、一時停止中も表示用 GPU の使用率が再生中と変わらなかった（2026-12。CSV で 60 枚/秒の描き直しを確認）。映す範囲（ズーム・パン）だけが
  変わったときは `redisplay`（処理後もそのまま、表示だけ描き直す。8 節）。
- 設定の反映: QML → `PlayerController::setFilterParam` などが `g_AppSettings` を書き換え、`engine_->filter_change_flag = true`。
  次の `FBO_Rendering` の先頭で `ProcParams::update` が値を作り直す（係数は `kernel_change_flag`）。ON/OFF は毎コマ読む（`readSwitches`）。

### 4.1 8bit / 10bit の経路

| | 8bit 経路 | 10bit 経路 |
|---|---|---|
| 選ばれる素材 | 8bit 素材 | 9bit 以上（NVDEC の P010、CPU デコードの 10bit プレーン。`wantsRgba16`） |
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

### 5.6 処理パスの値の版と GPU ごとの作業場所（3-3a。2026-12-13）

3-3 で各 GPU が自分のタイルを処理するための土台。3-3a では表示用 GPU の処理をこの形に載せ替えただけで、結果は変わらない。

- **版（`procsnapshot.h`）**: 設定・係数が変わったら、`VideoEngine::publishProc` が `ProcParams` を丸ごと写した版
  （`ProcSnapshot`。番号つき・作った後は変えない）を `ProcParamsHub` に置く。どのスレッドからでも `current()` で今の版を取れる。
  - 作り直すのは描画のとき（`FBO_Rendering`）: `filter_change_flag` / `kernel_change_flag` が立っているか、ON/OFF が設定と違うとき。
  - デコーダ（`nvgpudecode::publish_decode_frame`）は送り出すコマに今の版を付ける（`VideoFrame::proc`）。
    3-3b で別の GPU がタイルを処理するときはこの版を使う（スライダーを動かしている間も、1 コマの中で設定が混ざらない）。
  - 表示用 GPU は今の版でかける（今までどおり）。デコーダが付けた版と違うコマは数えて RENDER_DEBUG に出す
    （`[proc] デコード時と表示時で処理の設定の版が違うコマ`）。3-3b でこの食い違いをどう扱うかを決める材料。
- **GPU ごとの作業場所（`gpuprocpool.h`）**: パスの間のバッファ・トーンカーブの表は確保した GPU のものなので、
  `GpuProcPool` が GPU ごとに `CUDA_ImageProcess` を 1 つ持つ（バッファは初めてかけたときに作る）。1 つのスレッドから使う。
  表示用 GPU の分は `VideoEngine::procPool_`。
- **ファイルを閉じたら放す**: 以前はパスの間のバッファを次に大きさが変わるまで持ち続けていて、32K 10bit で処理を入れた後は
  閉じても表示用 GPU に 8.5 GB 残っていた。今は `releaseFileResources` で放す（`[VideoEngine] 前のファイルの画像と組を片付けた` の
  消した量に入る）。

### 5.7 各 GPU で自分のタイルを処理する（3-3b。確かめる経路。2026-12-13）

`CUDA_VIEWER_PROC_SPLIT=1` のとき、デコーダ（`nvgpudecode::run_split` → `TileSplitProc`。`src/videoprocess/tilesplitproc.*`）が
コマごとに各 GPU で自分のタイルを変換・処理し、結果を表示用 GPU へ送る。ふだん（未設定）は今までどおり表示用 GPU がまとめて処理する。

- **1 コマの流れ**（GPU ごとのストリーム。どれも積むだけで待たない）
  1. 変換: 各 GPU が自分のタイル（cuvid の出力）を、周りに縁を足した作業画像の内側へ変換する
     （`decode_rows_to_linear`。全解像度の画像へ書く変換と同じ式・同じ値）。cuvid の出力コピーの後から読む
     （表示用 GPU は `dec_stream`、別の GPU は既定ストリーム。XferCodec と同じ）。
  2. 縁: 作業画像の範囲に入る隣のタイル（8 方向）の内側を写す。同じ GPU のタイルからは直接 2D コピー。
     別の GPU のタイルからは、送る側が変換の後に片を自分の GPU の中で 1 つの領域に詰め、ページ固定のメインメモリへ 1 回で送る
     （`haloSent` を記録）。受ける側はそれを待ってから片ごとに取り込み、作業画像の縁へ写す（`tilesplithalo.cpp`）。
     - 前は `cudaMemcpy3DPeerAsync` で直接写していたが、P2P が無い環境（RTX の複数枚。開くときのログで全組「不可」）では
       ドライバが細かく分けてメインメモリを通し、積むスレッドも止まって 1 コマ 60 ms を超えた（3-4b の計測）。
       P2P の有無で経路を分けず、どの環境でもメインメモリ経由の 1 本にする。
     - メインメモリの領域は 1 組（縁が最大 9 のときの大きさ。数 MB）。次のコマの変換は前のコマの全 GPU の終わりを待つので、
       取り込み終える前に上書きされない。
     - 試して効かなかったもの（3-4b。消した）: 変換と縁送りを最高の優先度の別ストリームにして engine を 1 段下げる
       （WDDM では順番が変わらなかった）、全 GPU の待ち合わせをやめて縁の組を 3 組で回す（速さが変わらなかった）。
     - `CUDA_VIEWER_PROC_BURN=回数`（診断）: 処理パスの最後に、画像を変えない計算だけの重い処理（画素ごとに回数分の積和。
       縁は要らない）を足す。表示用 GPU だけで処理する場合と各 GPU で処理する場合を、重い処理で比べる。
  3. 処理: 作業画像に処理パスをかけ（その GPU の `CUDA_ImageProcess`。`GpuProcPool`）、内側だけを表示用 GPU の結果へ写す。
  - 縁の幅は `CUDA_ImageProcess::proc_halo`（ON のガウシアン・平均化の半径 ＋ ソーベル 1。最大 9）。作業画像は画像の外へは
    はみ出さない（画像の端は今の処理と同じく端の画素を伸ばす）。パスを重ねても、外側から 1 パスで半径の分ずつしか
    違いが入ってこないので、内側は画像全体を 1 枚で処理したのと同じ値になる。作業画像は縁 9 画素ぶんで確保しておく。
  - 処理パスの値はデコーダがコマに付けた版（`VideoFrame::proc`。5.6）。全部 OFF なら何もしない。
- **結果の受け渡し**（3-3b の形。3-4b で 5.9 に置き換えた）: 表示用 GPU に全解像度の線形バッファをリングの段数ぶん持ち、`VideoFrame::split_*` で渡していた。
  engine（`VideoEngine::process`）は、そのコマの版が今の版と同じときだけ `split_done` を待って全解像度の処理後へ写す
  （`copySplitResult`。面ごと）。版が違う（デコードしてから設定が変わった・一時停止中の描き直し）ときは今までどおり
  表示用 GPU で処理する。使っても使わなくても、終わったら `split_consumed` を記録し、デコーダはこの段に書く前にそれを待つ。
- **確かめる**: `CUDA_VIEWER_PROC_SPLIT=2` は、表示用 GPU でもいつもどおり処理して（表示はこちら）、各 GPU の結果と
  1 画素ずつ比べる（`verifySplit`・`proc_compare`。コマごとに結果を待つので遅い）。ログ:
  `[split] 比べたコマ N・違ったコマ M・差の最大 D（全部同じ）`（120 コマごと）、違ったコマは最初の 10 回を
  `[split] 違う: FrameNo …・… 画素・差の最大 …・例 (x, y)・縁 … 画素` で出す。
- **VRAM**: 各 GPU に作業画像（タイルごと）＋ 出力 1 ＋ 処理パスの間 2、表示用 GPU にはさらに結果をリングの段数（8）ぶん。
  16K 8bit で表示用 GPU に約 4.2 GB 足りる必要がある（32K は結果だけで 17〜34 GB なので、この経路では確かめられない）。
  開いて最初のコマで見積もり、足りなければ使わない（`[split] 各 GPU で処理しない…`）。3-4 で結果を圧縮して今の転送の
  リングに載せ、この大きな受け取り先は無くす。
- 比較表示・スポイト（補正前）は、今までどおり表示用 GPU に届く NV12 を変換した入力を使う（3-4 で決める）。

### 5.8 処理後の RGB の縮み方を測る（3-4a。2026-12-13）

3-4 で各 GPU の処理結果を圧縮して送るために、どれくらい縮むか・圧縮にどれくらいかかるかを測る。
`CUDA_VIEWER_PROC_SPLIT=1`（か 2）と `CUDA_VIEWER_XFER_PROBE=1` を一緒に付ける（`XferProbe`。`src/videoprocess/xferprobe.*`）。

- `TileSplitProc` が処理したタイルの内側を、1 コマに 1 本ずつ（タイルを順に回す）、その GPU で次の 4 通りに圧縮する（送らない）:
  - 並び（`xfer_rgb_pack`。`xfer_compress.cu`）: R・G・B の 3 面そのまま / G・R−G・B−G（巡回）にして行の中で 1 つ左との差をジグザグ
  - 圧縮: Bitcomp（全体を 1 本。8bit / 16bit の型）/ ANS（64KB のチャンク・バイト列）。どちらも可逆
  - 10bit 経路は RGBA16 の 16bit をそのまま（1 画素も変えずに送るには全部要る）
- 測るたびに結果を待つ（デコードが遅くなる）。120 本ごとに `[probe]` の行で、1 本あたりの圧縮後の大きさ（元の 3 面に対する割合・
  今送っている NV12 / P010 に対する倍率）と圧縮の時間を出す。

### 5.9 処理後を圧縮して送る（3-4b。2026-12-13）

5.7 の 3 のあと、各 GPU は処理後の内側を送る並びにして圧縮し、表示用 GPU へ送る（`TileSplitProc::run`）。
5.8 の測定から、並びは「G・R−G・B−G ＋ 左との差」（`xfer_rgb_pack` の mode 1）、圧縮は ANS（64KB チャンク）に決めた
（いちばん重いシャープ化＋ピーキングで小さい。Bitcomp が小さいのはぼかしで滑らかなときだけ）。10bit も 16bit をそのまま（可逆）。

- 受け渡しは GPU ごとに `XferCodec`（`initRgb`: タイル t の面 = 並べた 3 面）。送る側は `nextTight` に並べて `compressPacked`、
  表示用 GPU は `fetch` でリングの段 slot の取り込み先へ（メインメモリの枠 3 つ。表示用 GPU のタイルも同じ形で、
  データの枠をその GPU のメモリに置くのでメインメモリは通さない: `localStage_`）。
- engine は upload の `process` で、版が今と同じなら `split_done` を待って `SplitResult::unpack`（GPU ごとに `expand` →
  タイルごとに `xfer_rgb_unpack` で全解像度の処理後の位置へ。1 ブロック 1 行で差の累積和を戻す）。戻し終えたら `split_consumed`。
- 補正前（NV12 / P010）の転送は、比較表示・スポイト・1 画素ずつ比べる（`=2`）を使っていないときは止める（3-4b の 2 回目）。
  - engine が `ProcParamsHub::setNeedInput` で知らせ（`VideoEngine::syncNeedInput`。FBO_Rendering とスポイトの切り替え）、
    デコーダは各 GPU で処理した結果があって要らないコマに `VideoFrame::no_input` を付けて、別の GPU のタイルを送らない
    （`nvgpudecode::stage_slot`）。engine は入力への変換をせず（`inputValid_ = false`）、split を版が違っても使う。
  - 処理が全部 OFF のコマは各 GPU で処理しないので、補正前を送る（engine が補正前を出す）。
  - 一時停止中: デコーダは送り直しの前に、版が変わった・補正前が要るようになったら最後のコマの段を今の版で処理し直す
    （`refresh_paused_frame`）。engine は新しい split・補正前の付いたコマを取り込みからやり直す（`newFrameData` → upload）。
  - 再生中に比較表示・スポイトを ON にした直後の数コマは、補正前が古いまま（次にデコードしたコマから届く）。
  - 計測（3-4b、16K 8bit・全部 ON・4 倍速、`render_gpu.csv`）: 補正前を送っていると、表示用 GPU は毎コマ NV12 の取り込みと
    変換を終えてから各 GPU の結果を戻し、engine も NV12 を待つので、各 GPU で処理する経路が 1 コマずつしか流れなかった
    （約 47 fps。表示用 GPU だけで処理すると約 58 fps）。
- ログ: `[split] 送った量: 1 コマ 平均 … MB（元の 1/…）・圧縮 最大 … ms・取り込み 平均 … ms`（240 コマごと）、
  開くときに縁の受け渡しの大きさ。性能 HUD のデコード（待ち）の内訳に `Per-GPU proc`（積む時間）。
  時間の並びは `RENDER_DEBUG=1` の `render_gpu.csv`（`GpuSpan`。RENDER_CORE.md 9.1）。
- **3-4b の見積もり**（16K 8bit・全部 ON・4 倍速、GPU 4 台。2026-12-14）
  - 表示用 GPU だけで処理: 約 3 ms ＋ P（P = 全画面を 1 台で処理する時間）。各 GPU で処理: 約 18 ms ＋ P/4。
    重い計算を足して（`CUDA_VIEWER_PROC_BURN`）測った値:

    | BURN | 表示用 GPU だけ | 各 GPU で処理 |
    |---|---|---|
    | 0（今の全部 ON） | 58 fps | 50 fps |
    | 200 | 42 | 48 |
    | 1000 | 25 | 41 |
    | 4000 | 10 | 25 |
  - 固定の約 18 ms の中身: 表示用 GPU の取り込み（PCIe）と戻し（約 6 ms）、別の GPU が表示用 GPU の縁を待つ時間、
    タイルを多く持つ GPU の NVDEC 待ちと処理が重ならないこと。
  - 試した見積もり（診断のスイッチで。今は消した）: 縁を受け渡さない（エンコードで端を含めてタイル分けする案）で約 2 割速い
    （50 → 60 fps）。さらに表示用 GPU のタイルを 1 本にすると 68 fps、デコードの先行と in-flight を 4 にすると 73 fps。
  - 効かなかったもの（消した）: ストリームの優先度（WDDM では順番が変わらない）、全 GPU の待ち合わせをやめる、
    出力コピーの待ちを段を手放すときだけにする（`waitSlotConverted`）、in-flight だけを深くする。
  - **縁つきのタイル（検証して見送り。2026-12-14。`tile-overlap` ブランチ）**: 上の「縁を受け渡さない」案を実際に作って測った。
    書き出すときに各タイルを内側 ＋ 周り m 画素で符号化し（端の列・行は窓を内へずらす）、mp4 の `comment` に
    `cmv-tile-margin=m` を書く。読むときは内側だけを使う。設計と比べ方（`tools/tile_margin_psnr.bat`）はそのブランチの
    ENCODE_CORE.md 4.3。
    - 画質: 元の動画をいったん 1 タイルで書き出し（`reference.mp4`）、それを開いて縁 0 / 16 / 64 の 16 分割で書き出して、
      `reference.mp4` と比べた Y の PSNR（エンコーダに入れた絵と比べるので、16 分割で増えた劣化だけが出る）。
      継ぎ目の帯は継ぎ目の左右 32 画素ずつ。括弧内は縁 0 との差。

      | 動画・設定 | 縁 | 全体 | 縦の継ぎ目 | 横の継ぎ目 | ビットレート |
      |---|---|---|---|---|---|
      | 3DCG アニメ 8K 120p → 16 分割（1920x1080）・CQP 低め | 0 | 52.29 | 51.33 | 51.46 | 379 Mbps |
      | 〃 | 16 | 52.26 | 51.42（+0.09） | 51.77（+0.31） | 402（+6%） |
      | 〃 | 64 | 52.33 | 51.60（+0.27） | 51.82（+0.36） | 459（+21%） |
      | 3DCG アニメ 〃・CQP 32 | 0 | 45.70 | 44.48 | 44.97 | 84.6 Mbps |
      | 〃 | 16 | 45.70 | 44.58（+0.09） | 45.17（+0.19） | 89.2（+5%） |
      | 〃 | 64 | 45.72 | 44.65（+0.17） | 45.19（+0.22） | 102.2（+21%） |
      | 実写 4K 30p → 16 分割（960x540）・CQP 32 | 0 | 38.41 | 37.61 | 38.04 | 13.8 Mbps |
      | 〃 | 16 | 38.42 | 38.03（+0.41） | 38.42（+0.38） | 15.1（+9%） |
      | 〃 | 64 | 38.50 | 38.19（+0.58） | 38.55（+0.51） | 18.8（+36%） |
    - 読み取り: 継ぎ目の改善は帯の中だけで、3DCG は 0.1〜0.3 dB、実写は 0.4〜0.6 dB（細かい絵柄・低い画質ほど効く）。
      全体の PSNR は変わらず、ビットレートは画素の増え方（縁 16 で 1920x1080 は +4.7%、960x540 は +9.5%）と
      ほぼ同じだけ増えるので、同じビットレートなら縁なしのほうが得。改善の大半は縁 16 で取れ（横の継ぎ目は縁 64 と
      0.1 dB 以内）、縁 64 は割に合わない。3DCG で縁 64 でも帯が全体より低いぶん（0.5〜1.1 dB）はその位置の絵柄の
      難しさで、継ぎ目のせいではない（実写は縁 64 で帯と全体がほぼ同じになる）。
    - 速さ: 16K 60p 4 倍速（16 分割・縁 16）で再生が 2〜3 fps 落ちた（約 240 → 238 fps）。NVDEC で頭打ちのため、
      デコードする画素の増え（3840x2160 → 3872x2192 で +2.3%）がそのまま効く。
    - 決めたこと: main には入れない。いちばんの用途（巨大な動画を速く再生する）で毎回少し損をし、得るのは継ぎ目の
      わずかな改善と、各 GPU で処理するときの縁の受け渡し（上の見積もりで 50 → 60 fps 相当）だけのため。
      重い画像処理を各 GPU で分けて実装するときに縁の受け渡しの費用を測り直し、大きければ縁 16 に固定して取り込む。
  - **GPU が遅い場合（RTX 4000 Ada より少し遅い状態にして測った。2026-12-14）**
    - 測り方: 管理者で `nvidia-smi -lgc 990`・`nvidia-smi -lmc 5001`（4 台とも。戻すのは `-rgc`・`-rmc`）。
      RTX 5000 Ada（最大 2550 MHz・メモリ 9001 MHz = 576 GB/s・65 TFLOPS）を、計算 約 0.39 倍（約 25 TFLOPS）・
      帯域 約 0.56 倍（約 320 GB/s）にした。4000 Ada は 26.7 TFLOPS・360 GB/s。メモリのクロックは
      9001 / 8551 / 5001 / 810 / 405 MHz の段しかないので、4000 Ada より少し下の 5001 にした。
      `16K60p_2pass_8tile.mp4`（16K 8bit・8 分割）・全部 ON・4 倍速。
    - 結果（括弧内は 1 コマの時間。まとめての P は HUD の Filters）:

      | BURN | 表示用 GPU だけ | P | 各 GPU で処理 | 差 |
      |---|---|---|---|---|
      | 0（今の全部 ON） | 29.4 fps（34.1 ms） | 29.5 ms | 35.9 fps（27.9 ms） | +22% |
      | 200 | 22.5（44.3） | 40.0 | 31.5（31.7） | +40% |
      | 1000 | 12.6（78.6） | 74.6 | 25.3（39.5） | 約 2 倍 |
    - 式に当てはめると、表示用 GPU だけ ≈ 4.6 ms ＋ P、各 GPU で処理 ≈ 21 ms ＋ P/4（3 点ともほぼ合う）。
      **分かれ目は P ≈ 20〜22 ms**（全画面を 1 台で処理する時間）。GPU が遅くても処理が重くても同じで、
      5000 Ada の全部 ON（P ≈ 14 ms）は表示用 GPU だけが速く、4000 Ada 相当（P ≈ 29.5 ms）は各 GPU で処理が速い。
    - GPU を遅くすると P は約 2.1 倍（14 → 29.5 ms）。帯域の比（1.8 倍）と計算の比（2.6 倍）の間で、
      今のフィルタは両方の影響を受ける。
    - NVDEC の数（A4000 は 1、A5000・Ada は 2 以上）は処理 OFF の最大の速さに効くが、処理 ON では
      1 コマ 17〜80 ms で NVDEC が詰まらないので、どちらの方式を選ぶかにはほとんど効かない
      （NVDEC が 1 つだと、各 GPU で処理するときの固定費の「NVDEC 待ちと処理が重ならない」分は伸びうる）。
    - 決めたこと: ビューワー（main）は表示用 GPU だけで処理するまま。全部 ON で +20%（約 6 fps）はどちらも 60 fps に届かず、
      経路を 2 本持ち続ける（処理を足すたびに両方を確かめる・版合わせ・一時停止中の処理し直し・VRAM）理由として弱い。
      重い処理・AI の処理（BURN 1000 で約 2 倍）を入れる動画編集ソフトで、各 GPU で処理する形を前提に取り込み、
      そのとき表示用 GPU だけの経路を消して 1 本にできないかも考える。
- VRAM（見積もりは `TileSplitProc::init`）: 各 GPU に作業画像・出力・処理パスの間に加えて送る側 2 組（並べた面 ＋ 圧縮後の最大）、
  表示用 GPU に受け取り（GPU ごとに 取り込み先 段数 × 圧縮後の最大 ＋ 展開先 1 面）。圧縮後の最大は元の大きさで取るので、
  16K 8bit で表示用 GPU の受け取りは約 3.6 GB、10bit は約 7.2 GB。32K 10bit は入らない（足りなければ使わず、表示用 GPU で処理する）。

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

- **映す範囲**: VideoItem が `setView`（元画像の範囲と画面の画素数）で渡し、次に描くコマから使う。新しいコマが来ない（一時停止など）
  ときは今のコマを描き直す（`redisplay`。再生中は 40ms 以内に次のコマが来るのでそれに任せる）。それまでの間は、VideoItem が
  表のコマが映している範囲から読み替えて貼る。拡大表示では上下左右に表示の大きさの 1/4 ずつ余分に描いておく（パンした直後に端が
  黒く抜けない）。組のテクスチャの大きさは全部の画面のうち一番大きい幅・高さ × 余白の分（`displayCap_`。広げるだけで縮めない）。
- **縮小**: 出力 1 画素が覆う元画像の範囲を縦横 n 等分（n = 範囲の幅 / 2 の切り上げ、最大 4。`kViewMaxTaps`）し、各区画の中心で
  線形補間を読んで平均する（4 倍までの縮小なら範囲を全部覆う）。`CUDA_VIEWER_VIEW_TAPS=1〜4` で上限を変えられる（測り比べる用）。
  全画素の面積平均は 16K で 3ms 余り。**拡大**は元の 1 画素が画面の 1.5px 以上なら最近傍、それ未満は線形補間。
  - 読みを 1 回にしていたころ（2026-12 まで。以前の GL の画面描画と同じ）は、4K を WQHD（125%）のウィンドウに出すような 2〜4 倍の
    縮小で、木の葉など細かい模様が動くとチラついた（MPC-BE ではほぼ出ない）。1 回の読みは、読む位置が元の画素の中心に乗る所では
    1 画素をそのまま拾う（間引きと同じ）ので、拾い方が場所とコマで変わる。`TAPS=2`・`4` でかなり収まったので、既定を上限いっぱいにした。
  - 代わりに重い動画では表示用 GPU の時間が増える。16K60p 8 タイル 8bit・4 倍速 = 240fps・vsync オフ・マルチ GPU デコードの実測:
    表示用 GPU は sm 98%・mem 81%（`nvidia-smi dmon -s u`。読み 1 回でも 4 回でも同じ）で時間に余裕が無く、足した時間がそのまま fps に出る。
    読み 4 回は 1 回に比べ Display 0.47 → 0.74ms・Decode (wait) も伸びて 238 → 232fps 前後。
  - これを取り戻す案（32K で要る。`README.md` の 3-2）: 全解像度を最後に書くカーネル（処理パスが全部 OFF なら変換のカーネル）で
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

## 9. ヒストグラム

- `histgram_flag` が ON のとき、表示モードの毎コマ（エンコード中は動かない）。
- 集計: 全解像度の処理後（texture object `tex`）から CUDA で数える（`calc_histgram` 256 段 / `calc_histgram_rgba16` 1024 段）。
  変換のストリームの上で、処理パスの後・表示の前。
- 読み出し: 度数を読み出しの輪（`histReads_`。ピン留め 8 枠）の次の枠へ非同期でコピーし、終わりの印を付ける。裏の組には通し番号だけ付ける
  （`histogramToBack`）。輪を組と別に持つのは、vsync オフでは表のコマの読み出しが終わる前に次のコマが表に入るため
  （表を外れたコマの結果も「読み出しが終わった一番新しいもの」として使う）。
- 表示: 描画の sync で、表のコマまでのうち読み出しが終わった一番新しいものを写し（待たない）、統計（最小・最大・平均・縦軸の最大と目盛り）を
  作る（`frontHistogram` / `updateHistStats`）。`HistogramItem` がその度数から線を描く（シーングラフの頂点。背景・目盛りの数字は QML の
  `HistogramPanel`）。線・統計とも画面に出ているコマのもの。
- 値は `player.histogram`（`histStats()`。統計は 8bit 経路 0..255 / 10bit 経路 0..1023、`bins` = 256 / 1024）。
- 経緯: GL の頃は CUDA で集計すると GL ⇔ CUDA の受け渡し（map の GL 待ち 中央値 19.6ms）がフレームの途中に入り、GL のコンピュートシェーダに
  移していた。今は全解像度の画像が CUDA の array なので受け渡しが無く、CUDA に戻した。

## 10. スポイト

- `eyedropperEnabled` のとき、QML がマウス位置を `player.pickPixel(nx, ny)`（映像に対する 0..1）で渡す → `setPickRequest`。
- 描画したコマごとに、その位置の 1 画素を **補正後**（処理後）と **補正前**（入力）から（どちらも上から数える）
  ピン留めしたホストメモリへ `cudaMemcpy2DFromArrayAsync` で積み、イベントで完了を確かめる（`pickIssue` / `pickCollect`。CPU は待たない）。
- 結果には「どのフレームの値か」を付けて `pickUpdated` → `player.pick`。10bit 経路は RGBA16 を 0..1023 に四捨五入して返す（`bits: 10`）。

## 11. 画像保存

- `player.screenshot()` → `screenshot_flag` → 次の `FBO_Rendering` の処理パスの後で `doScreenshot`（表示ツールは入らない）。
- `src/qmlui/videoengine_screenshot.cpp`。写し先・作業領域は常駐させず、保存のたびに作って終わったら放す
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
- 保存先は `saveScreenshot_folder`（無ければホーム）。

## 12. エンコードへの受け渡し

- エンコード中は `FBO_Rendering` が処理パスの後で `encodeFrame` を呼んで戻る（ヒストグラム・表示・スポイトは動かない）。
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
4. **UI**: `qml/` に `XxxParams.qml` を作り `FilterPanel` のタブに置く。`qml.qrc` と `qml/qmldir` に登録して qmake（`QML_UI_CORE.md` の 1 節）。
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
