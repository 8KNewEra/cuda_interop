# 描画（表示）のコア

デコーダから届いたコマを処理して画面に出すまで（VideoEngine・PlayerController の表示のペース・PresentHost）の詳細。
デコードの側は DECODE_CORE.md、画像処理は IMG_PROCESS_CORE.md。

## 診断（RENDER_DEBUG）

環境変数 `RENDER_DEBUG=1` のときだけ、描画まわりのログと CSV を出す（`src/main/renderdebug.h`）。
エラー・警告（qWarning）は常に出す。

| 出力 | 中身 |
|---|---|
| ログ `[present]`（5 秒ごと） | Present の枚数・待ち行列・描画の時間・遅れたコマの分類、GUI スレッドの主な処理の回数と時間 |
| ログ `[pacing]`（10 秒ごと・変化のたび） | 表示のペースの方式・表示の間隔・1 コマに要る時間・デコードの上限 |
| ログ `[open]`・`[mem]` | ファイルの後始末と準備にかかった時間、GPU のメモリ |
| ログ `[mark]` | Ctrl+Shift+M を押した時刻（CSV と突き合わせる印） |
| `render_frames.csv` | 画面に出たコマごとの 1 行（受け渡しの時刻・vblank・処理の GPU の時間） |
| `render_present.csv` | Present ごとの 1 行（描き始め・GPU の描画・画面に出た時刻・遅れの分類・GUI スレッドを塞いでいた処理） |
| `render_gpu.csv` | 表示用 GPU の仕事（expand / convert / process）が走った時間 |

- CSV は `CUDA_VIEWER_LOG_FILE` と同じフォルダ（無ければカレント）に書く。時刻はどれも `mono_now_ns` の ms で、ログの行頭と同じ時計。
- 診断のための記録（GuiActivity の印、描画の GL タイムスタンプ）も RENDER_DEBUG=1 のときだけ取る。
- 動作を変える環境変数（診断用）: `CUDA_VIEWER_DRAW_ORDER=cpu`（描画の順番を CPU で待つ予備の経路）、`CUDA_VIEWER_PACING=0`（表示のペースを使わない）、
  `CUDA_VIEWER_DECODE_CAP=0`（デコードの上限を使わない）、`CUDA_VIEWER_DECODE_SKIP=0`（画面に出ないコマを捨てない）、`CUDA_VIEWER_DECODE_AHEAD=0`（デコードを先行させない）、
  `CUDA_VIEWER_DISPLAY_PRIO=0`（表示のストリームを既定の優先度に）、`CUDA_VIEWER_DISPLAY_BITS=8`（表示を 8bit に）。
- 削除した診断: `CUDA_VIEWER_PRESENT_LOG`・`CUDA_VIEWER_PRESENT_TRACE`（→ RENDER_DEBUG の CSV）、`QT_LOGGING_RULES=cuda.pacing=true`、`CUDA_VIEWER_PROC_BANDS`。
