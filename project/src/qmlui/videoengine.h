#ifndef VIDEOENGINE_H
#define VIDEOENGINE_H

// ==============================================================
// VideoEngine（Qt Quick 版 UI（--qml）専用の描画・処理部）
//
//   Widgets 版 GLWidget の処理部を QOpenGLWindow から切り離したもの。
//   ・自前の QOpenGLContext + QOffscreenSurface を GUI スレッドで持つ。
//     Qt Quick とは AA_ShareOpenGLContexts で共有しているので、ここで描いた
//     テクスチャを VideoItem がそのまま表示できる。
//   ・CUDA interop / GLSL フィルタ / NVENC への受け渡し / 画像保存 /
//     ヒストグラム集計の手順は GLWidget と同じ。
//   ・画面への描画は持たない（表示は VideoItem / HistogramItem、文字は QML）。
//
//   1 フレームの流れ（FBO_Rendering）:
//     入力テクスチャ（CUDA が書く、上下逆）
//       → 処理パス: colorcorrect（画像補正・色補正・トーンカーブ）→ gaussian → sobel → averaging
//         （ON のものだけ。fbo / tempfbo を交互に使い、最終結果が fbo に来るよう開始側を決める）
//       → fbo = 処理結果。ヒストグラム・画像保存・エンコードはここを読む
//       → 表示専用パス（zebra.frag: 比較・チャンネル・ゼブラ・タイル境界）: fbo → tempfbo
//       → 表示するテクスチャ（表示ツールがあれば tempTexture、なければ fbo）を VideoItem が表示
//
//   画面への描画と Present は PresentHost（自前の DXGI スワップチェーン）が GUI スレッドでする（engine とは別の GL の文脈。
//   テクスチャは共有）。Present は待機ハンドルで待つので、GUI スレッド（コマの受け取り・upload・UI）は vblank まで止まらない。
//
//   表示に使う組（Slot: fbo・tempfbo・ヒストグラムのプロット先・その CUDA の登録）は 2〜4 組の輪（videoengine_ring.cpp）:
//     裏（メンバの fbo / fboTextureID / cudaResource2 / histFbo ... がそのまま指す）: engine が今書いている組。
//       ヒストグラムの集計・画像保存・エンコード・スポイトも、書いた直後にここを読む
//     処理済み（ready_）: 書き終えて、まだ表に入っていないコマ（出す順）。書き終えたら裏から移す（commitBack）
//     表（front_）: 描画が貼って表示する。engine は書かない
//     空き（spare_）: 表から外れた組・出さずに捨てたコマの組。engine は次に書くときここから取る（acquireBack）
//   組の数はファイルを開いたとき（解像度・形式が決まったとき）に表示用 GPU の空きメモリで決める（最大 4）。
//   組が 2 つなら以前と同じ「表と裏」。3 つ以上あると、前のコマが表に入る前に次のコマを処理しておけるので、
//   「表に入れる sync を待ってから次を処理する」順番待ちが 1 周期に収まらなくても毎 vblank 出せる
//   （16K の 240Hz: GPU の仕事は 1 コマ約 2.7ms なのに、順番待ちを含めると 5ms かかり 120fps だった）
//   表へ入れるのは描画の sync（VideoItem::updatePaintNode → syncFront）だけ。すべて GUI スレッドなので CPU 側の排他は要らない。
//   GPU 上の順序はフェンスで渡す:
//     engine → 描画 : コマを書き終えたら、そのコマのフェンス（ReadyFrame::fence）。表に入れたら frameFence_ になり、
//                            描画は sync で glWaitSync
//     描画 → engine : 描くたびに displayDoneFence（Present の前）。表から外した組の空きのフェンス（SpareSlot::freeFence）になり、
//                            engine はその組に書く前に glWaitSync（CPU は待たない。backFreeFence_）
//   表示のペース（PlayerController）は出してよい sync の回数（releaseGen）を付けて先に処理しておく。
//   syncFront はその sync より前には表に入れない（docs/DECODE_CORE.md 3.6）
// ==============================================================

#include "src/qmlui/slotmaker.h"
#include "src/videoprocess/save_encode.h"
#include "src/imageprocess/cuda_imageprocess.h"
#include "src/main/__global__.h"
#include "src/main/glwidget.h"          // CudaObjRetireRing を共用する
#include "src/qmlui/perfmeter.h"       // 性能 HUD の計測
#include "src/qmlui/recentsamples.h"   // 直近の測り値の百分位

#include <QObject>
#include <QOpenGLContext>
#include <QOffscreenSurface>
#include <QOpenGLFunctions_4_5_Core>
#include <QOpenGLShaderProgram>
#include <QElapsedTimer>
#include <QMutex>
#include <QTimer>
#include <QVariantMap>
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>
#include <atomic>
#include <memory>
#include <vector>
#include <deque>

namespace gpuimg { class Encoder; }
class QFile;
class QTextStream;
class QQuickWindow;
class PresentTimeline;
class DrawDoneWaiter;
class DrawOrderFence;

class VideoEngine : public QObject, protected QOpenGLFunctions_4_5_Core
{
    Q_OBJECT

public:
    explicit VideoEngine(QObject* parent = nullptr);
    ~VideoEngine() override;

    // QML 側（VideoItem / HistogramItem）が参照する唯一のインスタンス
    static VideoEngine* instance() { return s_instance; }

    // GL コンテキスト作成・シェーダ・CUDA ストリーム。GPU 情報の確定もここ。
    bool initialize();
    bool isInitialized() const { return initialize_completed_flag; }

    // ---- デコード側からの入口（Widgets 版 MainWindow::decode_view 相当）----
    //   upload   : 新しいフレーム（GLWidget::uploadToGLTexture 相当）
    //   rerender : 停止中の再描画（GLWidget::FBO_Rendering 相当）
    void upload(const VideoFrame& Frame);
    void rerender(const VideoFrame& Frame);

    // ファイルを閉じたとき（画面を黒に戻す）
    void reset();
    // ファイルの後始末（docs/DECODE_CORE.md 3.7）: reset に加え、組（表・処理済み・裏・空き）を全部消し、頼んでいた組も届きしだい捨てる。
    //   消した GL の資源を実際に消し終え（描画が 2 回過ぎてから。retireGl）、GPU で終わったら fileResourcesReleased を出す。
    //   次のファイルの最初のコマでは入力テクスチャなども作り直す
    void releaseFileResources();
    bool releasingFile() const { return releasing_; }

    // エンコード状態（GLWidget::encode_mode と同じ）
    void encode_mode(int flag);

    // フィルタの ON/OFF・パラメータを変えたら立てる（次の描画で setShaderUniformEnable）
    bool filter_change_flag = true;

    // ガウシアン / 平均化の係数（行優先 size×size、正規化済み）
    //   GUI スレッドから呼ぶ（FBO_Rendering も同じスレッド）。次の描画で GPU へ送る
    void setFilterKernel(bool gaussian, int size, const std::vector<float>& coeffs);
    bool screenshot_flag = false;

    int MinFrame = 0;
    int MaxFrame = 0;
    int encode_FrameCount = 0;

    double fps = 0.0;            // OpenGL Rendering FPS（表示用）

    // 性能 HUD の計測（PlayerController が ON/OFF・集計の取り出し・デコード時間の追加をする）
    PerfMeter& perf() { return perf_; }

    // ---- GUI スレッドから（最後に描いたフレーム = 裏の状態）----
    bool    hasFrame()        const { return frame_valid_; }
    QSize   displaySize()     const { return QSize(width_, height_); }
    // 10bit 経路か（テクスチャが RGBA16）。10bit 以上の素材のとき upload が自動で切り替える
    bool    highBitDepth()    const { return rgba16_; }
    // スポイト（フレーム単位）
    //   setPickRequest で位置（左上原点のピクセル、-1 で停止）を指定すると、描画した
    //   フレームごとに CUDA の非同期コピーでその画素（補正後・補正前）を拾う（GPU を待たない）
    //   pickResult は最後に拾えた値 {frame, x, y, r, g, b, r0, g0, b0}（なければ空）
    void setPickRequest(int x, int y) { pickX_ = x; pickY_ = y; if (x < 0) pickResult_.clear(); }
    QVariantMap pickResult();
    QVariantMap lastPick() const { return pickX_ < 0 ? QVariantMap() : pickResult_; }
    // HistogramItem の実ピクセルサイズ。次の描画でプロット先をこの大きさに作り直す
    //   （固定サイズの拡大縮小だと、大きな画面でぼやけ、小さな画面で線が消える）
    void    setHistViewport(const QSize& px, qreal dpr);
    bool    histValid()       const { return hist_valid_; }
    quint64 frameSerial()     const { return frame_serial_; }

    // ---- 描画の sync から（VideoItem / HistogramItem::updatePaintNode。GUI スレッドは止まっている）----
    //   syncFront: 処理済みのコマのうち、出してよく GPU の処理も終わった一番新しいものを表に入れる（出してよい sync より前には入れない）。
    //   どちらの item から何回呼んでもよい（入れ替えは 1 回）。入れ替えたら backFreed を出す
    bool    syncFront();
    bool    frontValid()       const { return front_.valid; }
    // 表示するテクスチャ。表示ツールが ON なら tempTexture（fbo に重ねた表示専用）、OFF なら fbo
    GLuint  frontTexture()     const { return front_.dispTex; }
    QSize   frontSize()        const { return front_.size; }
    bool    frontHistValid()   const { return front_.histValid && front_.histTex != 0; }
    GLuint  frontHistTexture() const { return front_.histTex; }
    QSize   frontHistSize()    const { return front_.histSize; }

    // シーングラフのコンテキスト（PresentHost）がカレントの状態で呼ぶ
    void waitFrameFence();            // engine の描画完了を GPU 側で待つ（sync）
    // Present した絵が画面に入った（onPresentShown から）。画面に出たフレームの計測を onFrameShown へ渡す
    void recordShownFrame();
    // 自前の表示（PresentHost）から: Present した絵が画面に入った（待機ハンドルの合図。GUI スレッド）。
    //   presentId = その Present の番号、timeline = どの present がどの vblank に出たかの記録（PresentHost が持つ）。
    //   映像のコマが予定の vblank に出たかは、時計からの推測ではなくこの記録で判定する（onFrameShown の取りこぼし）
    void onPresentShown(unsigned presentId, PresentTimeline* timeline);
    // 取りこぼしを表示の実績（PresentTimeline）で判定しているか（false = 表示の統計が取れない。Present の間隔から推測する）
    bool hasDisplayFeedback() const;
    // この vblank の描画を Present した（PresentHost::renderFrame）。その描画が GPU で終わったら、待っていた次のコマの処理を始めてよい
    //   （vblankDrawIssued。描画の終わりは待つ専用のスレッド DrawDoneWaiter が見て、通ったらすぐ知らせる。onDrawDone）
    void notePresentIssued();
    // 描画と次のコマの処理の順番を GPU で決める（PresentHost が持つ DrawOrderFence を CUDA に読み込む）。
    //   読み込めたら、upload は次のコマの CUDA の仕事の前に、最後に積んだ描画の合図を GPU で待つ。CPU は描画の終わりを待たない。
    //   読み込めなければ CPU が描画の終わりを待つ（DrawDoneWaiter）。detach は PresentHost が消える前に
    void attachDrawOrder(DrawOrderFence* fence);
    void detachDrawOrder();
    // QQuickWindow::afterRendering（Present の直前）から: 描き終えたフェンス（displayDoneFence_）を張り、Present の時間を測る起点を記録する
    void noteAfterRendering(QQuickWindow* w);
    // QQuickWindow::beforeRendering から（計測: 描画が GPU で始まった時刻）
    void noteBeforeRendering(QQuickWindow* w);

    // ---- 表示の計測（画面に出たフレーム。性能 HUD と CSV ログ）----
    //   upload しただけでは画面に出たとは限らない（入れ替える前に次のコマで裏を上書きすると出ない）。
    //   sync で表にしたフレームを、その後の Present が画面に入ったときに「出た」と数える（onFrameShown）
    //   CSV: 環境変数 CUDA_VIEWER_PRESENT_LOG=<パス> で 1 表示ごとに 1 行（HUD の ON/OFF と無関係）
    void setSteadyPlayback(bool on);          // 安定して順方向に再生しているか（PlayerController::decode_view）。
                                              //   false の間は間隔の起点を捨てる（一時停止・シークの明けを数えない）

    // ---- 表示のペース（PlayerController の待ち行列が使う）----
    // 実際の vblank の格子。vbNs = 直近の vblank の時刻（mono_now_ns と同じ物差し）、perNs = 周期。取れなければ false
    bool   vblankGrid(qint64& vbNs, double& perNs) const;   // ウィンドウのモニター（VblankClock）→ 測れなければ DWM
    // 次のコマを書く組がある（裏・空き・まだ作っていない組のどれか）。無いうちに upload すると、まだ出ていない一番古いコマを上書きする
    // 次のコマを upload してはいけない（PlayerController::tryPresent。終われば・次の拍で vblankDrawIssued が来る）:
    //   ・この vblank の拍で描画を頼み、その描画をまだ積んでいない（GPU で順番を決めるとき）・GPU で終わっていない（決められないとき）
    //   ・拍の最中に、処理済みでまだ描いていないコマがある（それを描く拍がまだ来ていない・GUI スレッドに届いていない）。
    //     その前に upload すると、次のコマの変換・処理がそのコマの描画の前に GPU で走る（拍が GUI に届く前に、データが揃った
    //     見直し・裏が空いた知らせから upload したコマが、描画の GPU が遅れたコマ（B）の 99% だった。2026-11-29）
    bool   drawPending() const { return awaitingPresent_ || (heartbeat_ && !ready_.empty()); }
    bool   backFree() const { return fbo != 0 || !spare_.empty() || slotsMade_ + slotsPending_ < ringSize_; }
    // 今のファイルの組の数を決め、その数だけ作り終えた（頼んで届いていない組がない）
    bool   ringComplete() const { return ringDecided_ && slotsPending_ == 0 && slotsMade_ >= ringSize_; }
    // 計測（診断）: 表示側が持っている組のメモリ（例「組 4 個（頼んで届いていない 0）× 2.12 GB = 8.49 GB・消す待ち 0.00 GB」）
    QString ringMemoryText() const;
    // 計測（診断）: 再生を始めてからこの時刻まで、処理に要る時間（readySpan）の 1 コマごとの内訳をログに出す（[start]）
    void   traceStartup(qint64 untilNs) { startTraceUntilNs_ = untilNs; startTraceBeginNs_ = mono_now_ns(); }
    int    ringSize() const { return ringSize_; }       // 組の数（2〜4。ファイルを開いたときに決める）
    int    readyCount() const { return int(ready_.size()); }   // 処理済みで表を待つコマの数
    static int  procBands();       // 診断 CUDA_VIEWER_PROC_BANDS
    // 拍（sync の回数）は vblank の時計（VblankClock::setTick → onVblankTick）で数える。描かない vblank も数え、描くのは出すコマがある・
    //   UI が変わった vblank だけ（以前の Qt の窓の経路は毎 vblank 描いて、描いた回数を数えていた。その経路は削除した）
    // 表示の間隔の予定（何 vblank ごとに出すか。PlayerController::presentEveryVblanks）。UI だけの更新はこの間隔まで次のコマの描画を
    //   待ってまとめる（onVblankTick）。表示の統計が無いときの取りこぼしは、この予定より遅れたときだけ数える
    void setPlannedPresentInterval(int vblanks) { plannedEvery_.store(vblanks < 1 ? 1 : vblanks); }
    // 次に出すコマ（処理済みの先頭）が出してよい時刻を待っているか（その間は item を描き直させない。時刻になったら kickPresent が描かせる）
    bool   waitingRelease() const {
        if (ready_.empty()) return false;
        const ReadyFrame& r = ready_.front();
        return (r.releaseAtGen > 0 && r.releaseAtGen > syncGen_.load()) || r.releaseAtNs > mono_now_ns();
    }
    // 表示のペース（vsync オン）: 何回目の sync で表に入れてよいか（sync の回数 = vblank の拍の回数で数える。
    //   0 = 数えない）。setNextRelease の時刻は CSV と保険のタイマーにだけ使う
    void   setNextReleaseGen(quint64 gen) { nextReleaseGen_ = gen; }
    quint64 syncGen() const { return syncGen_.load(); }      // これまでの sync の回数（GUI スレッドから読む）
    qint64 lastSyncNs() const { return lastSyncNs_.load(); }  // 最後の sync の時刻（拍の vblank の時刻。VblankClock）
    qint64 lastTickRecvNs() const { return lastTickRecvNs_; }  // GUI スレッドがその拍を受けた時刻（診断。PresentTrace）
    qint64 lastTickPostNs() const { return lastTickPostNs_; }  // その拍を VblankClock が送った時刻（診断。GuiActivity）
    quint64 frontSerial() const { return front_.valid ? front_.shown.serial : 0; }   // 表にあるコマ（診断。PresentTrace）
    // 次の upload / rerender で描くコマを出してよい時刻（mono_now_ns。0 = すぐ）。1 回の描画で使い捨て
    void   setNextRelease(qint64 releaseAtNs) { nextReleaseNs_ = releaseAtNs; }
    // upload にかかる CPU の時間の移動平均（ms。表示のペースが「今から間に合う vblank」を見積もる）
    double uploadCpuMs() const { return uploadCpuEmaMs_; }
    // upload を始めてから、そのコマの GPU の処理（変換・フィルタ・ヒストグラム）が終わるまで（ms。画面に出たコマの直近 32 枚の最大。
    //   測れていなければ -1）。計測（CSV の ready_lat_ms）
    double readyLatencyMs() const { return readyLat_.percentile(1.0, 1); }
    // 1 コマの GPU の仕事の時間（ms。変換＋GL の処理。待ち時間を含まない。直近 32 枚の 9 割の値。測れていなければ -1）。
    //   表示の間隔（何 vblank ごとに出すか。PlayerController::presentEveryVblanks）はこれと renderGpuMs で決める
    double gpuWorkMs() const { return gpuWork_.percentile(0.9, 8); }
    // 同じく中央値（表示の間隔の下限に使う。下限は外れ値で上げない: ファイルを開いた直後の 1 枚目は処理済みのコマの組を
    //   作るぶん重く（16K 10bit で約 34ms、落ち着くと約 7ms）、9 割の値だと 8 枚のうち 1 枚で 60Hz の 1 → 3 に上げていた）
    double gpuWorkMedianMs() const { return gpuWork_.percentile(0.5, 8); }
    // 1 回の描画（UI と映像を画面へ）の GPU の時間（ms。直近 64 回の 9 割の値。測れていなければ -1）。vblank ごとに掛かる
    double renderGpuMs() const { return renderGpu_.percentile(0.9, 8); }
    // 処理に要る時間（ms）: upload を始めてから、そのコマの GPU の処理が終わるまで（順番待ちを含む）。画面に出たコマの直近 64 枚の
    //   99 パーセンタイル。測れていなければ -1。表示のペースは、出す sync のこの時間前に upload する（PlayerController::tryPresent）
    double readySpanMs() const { return readySpan_.percentile(0.99, 16); }
    // 1 コマに要る時間（ms）: 拍で描き始めてから次のコマを積んでよくなるまで（その拍の描画を積む。GPU で順番を決められないときは
    //   描画が終わるまで）＋ そのコマの処理に要る時間（upload の始めから GPU の処理の終わり。描画を GPU で待つ分を含む）。
    //   拍が GUI スレッドに届くまでの遅れは入れない（GUI スレッドが他の仕事で塞がった一時の遅れで、1 コマごとに掛かるものではない）。
    //   表示の間隔 N は、これが N 周期に収まる一番小さい数（PlayerController::presentEveryVblanks）。
    //   p = 0.9（上げる）・1.0 = 最大（下げる）。画面に出たコマの直近 64 枚。測れていなければ -1
    double frameCycleMs(double p) const { return frameCycle_.percentile(p, 16); }
    // 直近 16 枚の最大（下げてよいかを見る。直近 64 枚の最大で見ていた頃は、ファイルを開いた直後の重いコマ（デコーダが枠を
    //   埋めて転送が混む間。60Hz・16K 10bit で 1 コマ約 20ms、落ち着くと約 10ms）が 2 vblank ごとの 64 枚分（約 2 秒）残り、
    //   1 vblank ごとに戻るまで 3 秒かかった。2026-11-29）
    double frameCycleRecentMaxMs() const { return frameCycle_.recentMax(16, 16); }
    // 1 コマに要る時間を測り直す（表示の間隔を変えた: 前の間隔で測った値は、その間隔の順番待ちを含むので使わない）。
    //   変える前に upload したコマ（前の間隔の予定で処理した分）も数えない
    void   restartFrameCycle() { frameCycle_.clear(); ++cycleEpoch_; }
    // 1 コマの仕事が変わった（画像処理の ON / OFF・カーネルの大きさ・ヒストグラム等）: 1 コマの GPU の仕事・処理に要る時間・
    //   1 コマに要る時間をすべて測り直す（前の仕事で測った値は使わない。変える前に upload したコマも数えない）
    void   restartWorkMeasure() { gpuWork_.clear(); readySpan_.clear(); ++workEpoch_; restartFrameCycle(); }
    // 映像を出すウィンドウ（PresentHost の見えない QQuickWindow。qmlapp.cpp が渡す）
    void   setPresentWindow(QQuickWindow* w);   // kickPresent の UpdateRequest の宛先。拍の間の UpdateRequest をここで止める
    // 拍（表示のペースの最中だけ）: ウィンドウの UpdateRequest を止め、vblank の拍で必要なときだけ描く（onVblankTick）
    void   setHeartbeat(bool on);
    bool   heartbeatOn() const { return heartbeat_; }
    // UI の変更で描きたい（PresentHost::requestFrame。Qt Quick の renderRequested / sceneChanged）。拍の最中は描かずに印だけ付け、
    //   次にコマを出す vblank の描画にまとめる（onVblankTick）。true = 止めた（PresentHost は自分では描かない）
    bool   holdUiRender() { if (!heartbeat_) return false; deferredUpdate_ = true; return true; }
    // 表示のペースの状態（CSV の target_fps / cap_fps / over。PlayerController が渡す）
    void   setPacingDiag(double targetFps, double capFps, bool over) { diagTargetFps_ = targetFps; diagCapFps_ = capFps; diagOver_ = over; }
    // ログ用の数（読んだら 0 に戻す）: 拍を打った回数、空回り止めで次の vblank まで待った回数
    int    takeKicks()      { const int n = kicks_; kicks_ = 0; return n; }

    // ヒストグラム統計（QML 表示用）
    QVariantMap histStats() const;

protected:
    bool eventFilter(QObject* obj, QEvent* ev) override;

signals:
    void initialized();
    void frameReady();                // 新しい表示フレームができた
    // 新しいフレームが画面に入った（onFrameShown。表示のペースが UI の通知を出す合図）。
    //   presentNs = 画面に入った知らせの時刻、missCls = 取りこぼしの分類（0 なし / 1 表示側（vblank に Present が間に合わない）/
    //   2 GUI（GUI スレッドが止まった）/ 3 処理（GPU の処理が予定の sync に間に合わず表に入るのが遅れた））、
    //   swapMaxMs = 前のコマからの描画〜画面に入るまでの最長、guiLagMs = 画面に入った知らせが GUI スレッドに届くまでの最長
    void framePresented(qint64 presentNs, int missCls, double swapMaxMs, double guiLagMs);
    void backFreed();                 // 裏のコマが表に入り、裏が空いた（描画から出る。受け手は Queued）
    // 今のファイルの組（処理済みのコマの置き場）が全部そろった（ringComplete。決めるたびに 1 回。受け手は Queued）。
    //   PlayerController はこれと最初のコマを待ってから再生を始める（docs/DECODE_CORE.md 3.8）
    void ringCompleted();
    void fileResourcesReleased();     // releaseFileResources の後始末が終わった（受け手は Queued）
    // この vblank の描画を GPU に積み終えた（Present した。描かない vblank は拍を処理し終えたとき）。
    //   PlayerController::tryPresent は次のコマの処理（upload）をこの後に積む（描画が処理の後ろに並んで vblank に遅れないように）
    void vblankDrawIssued();
    // この拍で映像のコマを含む描画を積んだ（vblankDrawIssued の後に出す）。次の描画の拍まで GUI スレッドが空く: UI の定期更新はここで出す
    //   （PlayerController::onDrawIssuedUi）
    void drawIssued();
    void presentRequested();          // 出してよい時刻を待つコマがある。VideoItem / HistogramItem は update する
    void histogramChanged();
    void pickUpdated();               // スポイトの値が新しいフレームの分に更新された
    void encode_finished();
    void encode_error(QString error);
    void screenshot_finished();

private:
    static VideoEngine* s_instance;

    bool makeCurrent();
    void doneCurrent();

    void FBO_Rendering(const VideoFrame& Frame);
    void downloadToGLTexture_and_Encode(const VideoFrame& Frame);
    void finishEncode();                  // エンコーダを閉じて結果を通知（完了 / 中断）
    void abortEncode(const char* what, cudaError_t err);   // FBO の受け渡しの失敗で中断する（エンコード中だけ）
    void setShaderUniformEnable();
    void uploadKernels();                 // 係数をシェーダの uniform へ

    struct KernelData { int size = 0; float k[81] = {}; };
    KernelData gaussKernel_, avgKernel_;
    bool kernel_change_flag = false;
    void setShaderUniform(int width, int height);

    void initCudaTexture(int width, int height);
    void initCudaScreenshot(int width, int height);
    void initCudaHist();
    void initHistTarget(const QSize& size);
    void histgram_Analysys();
    void drawHistogram();
    void doScreenshot(const VideoFrame& Frame);

    bool mergeToSurface(const VideoFrame& Frame, cudaSurfaceObject_t surf);
    bool yuvToSurface(const VideoFrame& Frame, cudaSurfaceObject_t surf);
    bool createInputSurface(cudaArray_t array, cudaSurfaceObject_t& out);
    bool createArrayTexture(cudaArray_t array, cudaTextureObject_t& out, const char* tag);

    void queryCudaGPUs();
    void getCudaDeviceIDFromOpenGL();
    static std::vector<int> make_nice_y_labels(int max_value);

    void waitBackFree();              // 自分のコンテキストで backFreeFence_ を待つ（裏に書く前）
    GLsync makeFrameFence();          // 書き終えたコマのフェンス（他のコンテキストが待てるよう flush する）
    void retireGl(GLuint tex, GLuint fb, qint64 bytes = 0);   // 描画が貼っているかもしれない GL の名前は後で消す
    void collectRetiredGl();                         // 表から外れ、sync を 2 回過ぎたものを消す
    void kickPresent();                              // 待っているコマを sync に拾わせる（GUI スレッド）
    void onVblankTick(qint64 vblankNs, int vblanks, qint64 postNs); // vblank の拍（自前の表示。VblankClock から GUI スレッドへ）
    bool frameDue();                                 // 次の描画で表に入るコマがある（出してよい sync・時刻を過ぎ、GPU の処理も終わった）
    void setInteropNonBlocking(bool nb);             // 変換のストリームを blocking / non-blocking に（videoengine.cpp）
    bool interopNonBlocking_ = false;
    // 画面に入った後の計測（recordShownFrame が Queued で呼ぶ）
    struct ShownFrame;
    // 描画の GPU の時刻（計測。-1 = 読めなかった）
    struct RenderGpu { qint64 cpuBeginNs = -1, gpuStartNs = -1, gpuEndNs = -1; };
    void onFrameShown(qint64 nowNs, qint64 afterRenderNs, const ShownFrame& shown, quint64 syncGenAtSwap,
                        const RenderGpu& rg, unsigned presentId);
    // 取りこぼしの判定と分類（onFrameShown）: 予定の vblank に出なかったか、なぜか（missCls。framePresented の説明）
    int  classifyMiss(double intervalMs, const ShownFrame& painted);
    // engine の処理の GPU の時刻（計測）: FBO_Rendering の始め（CPU と GPU）と終わり（GPU）。-1 = なし
    struct ProcGpu { qint64 cpuStartNs = -1, gpuStartNs = -1, gpuEndNs = -1;
                     double histGpuMs = -1; };   // ヒストグラムのコンピュートシェーダの GPU の時間
    struct GpuQ { quint64 serial; GLuint qs, qe; qint64 cpuStartNs; GLuint hqs = 0, hqe = 0; };
    GLuint curHistQs_ = 0, curHistQe_ = 0;   // このコマのヒストグラムの GL タイムスタンプ（計測。ログを取っているときだけ）
    void deleteGpuQ(const GpuQ& q);
    // 表示の CUDA ストリーム（変換・ヒストグラム）の優先度。デコーダの作業より先に SM を割り当てさせる
    //   CUDA_VIEWER_DISPLAY_PRIO=0 で既定の優先度（比較の計測用）
    int displayPrio_ = 0;
    bool displayPrioInit_ = false;
    int displayStreamPriority();
    // 変換のストリームの CPU コールバックの時刻（計測）: データが揃った・変換が終わった
    // readyNs = データが揃った（decode_ready を待ち終えた）、expandNs = 詰めたタイルの解凍が終わった（無ければ -1）、convNs = 変換が終わった
    struct HostStamp { std::atomic<quint64> seq{0}; std::atomic<qint64> readyNs{-1}, expandNs{-1}, convNs{-1}; };
    static constexpr int kHostStamps = 64;
    HostStamp hostStamps_[kHostStamps];
    quint64 uploadSeq_ = 0, curUploadSeq_ = 0;
    std::deque<GpuQ> gpuQs_;
    qint64 gpuOffsetNs_ = 0, gpuCalibNs_ = 0;   // GPU の時計 → mono_now_ns の差
    ProcGpu takeProcGpu(quint64 serial);
    // 描画の GL のタイムスタンプ（描画だけが触る）
    bool   rsInit_ = false;
    QFunctionPointer rsQueryCounter_ = nullptr;
    QFunctionPointer rsGetQueryUi64_ = nullptr;
    GLuint rsQs_ = 0, rsQe_ = 0;
    qint64 rsCpuBeginNs_ = -1, rsOffsetNs_ = 0, rsCalibNs_ = 0;
    bool   renderStampInit();
    GLuint renderStamp();
    qint64 renderStampRead(GLuint q, bool wait = false);
    std::atomic<bool> renderStampsOn_{true};    // 描画の GPU 計測（表示の間隔に使うので常に。renderGpuMs）

    void waitScreenshotSaved();

    // ---- GL ----
    QOpenGLContext*    ctx_ = nullptr;
    QOffscreenSurface* surface_ = nullptr;
    bool initialize_completed_flag = false;

    GLuint inputTextureID = 0;
    GLuint fboTextureID   = 0;
    GLuint curveTexID     = 0;      // トーンカーブの対応表（1D、256×RGB）
    // スポイト（フレームごとの非同期コピー）
    int          pickX_ = -1, pickY_ = -1;      // 要求中の位置（-1 = 停止）
    bool         pickPending_ = false;          // コピーを積んで結果待ち
    int          pickReqX_ = 0, pickReqY_ = 0, pickReqFrame_ = 0;
    unsigned char* h_pick_ = nullptr;           // ピン留めしたホストメモリ（16 バイト：補正後 RGBA、補正前 RGBA。8bit 経路は前 8 バイトだけ使う）
    bool         pickReqRgba16_ = false;          // 要求したときの経路（結果の読み方）
    cudaEvent_t  pickEvent_ = nullptr;
    QVariantMap  pickResult_;
    void pickCollect();                         // 終わったコピーの結果を受け取る（待たない）
    void pickIssue(int frameNo);                // この描画フレームの画素のコピーを積む
    GLuint tempTextureID  = 0;
    GLuint fbo     = 0;
    GLuint tempfbo = 0;
    GLuint vao = 0;
    GLuint vbo = 0;
    GLuint ebo = 0;
    // 2 パス目以降用（上下反転しない quad）。vao は 1 パス目で CUDA の上下逆のデータを
    //   反転させる。全パスで反転するとパス数が偶数のときに逆さまになる
    GLuint vaoNoFlip = 0;
    GLuint vboNoFlip = 0;

    // ヒストグラムのプロット先（QML の HistogramItem が貼る）
    QSize  histSize_{480, 320};        // 現在のプロット先
    QSize  histWanted_{480, 320};      // 表示側が求めている大きさ
    qreal  histDpr_ = 1.0;
    GLuint histFbo = 0;
    GLuint histTextureID = 0;
    GLuint vbo_hist = 0;
    bool   hist_valid_ = false;

    QOpenGLShaderProgram Sobel_program;
    QOpenGLShaderProgram Gaussian_program;
    QOpenGLShaderProgram Averaging_program;
    QOpenGLShaderProgram Zebra_program;
    GLuint displayTex_ = 0;            // 最後に描いたフレームの表示用テクスチャ（0 = fbo）
    // 追加の uniform（ソーベルのモード、表示専用パス、ガウシアンのシャープ化）
    //   注意: zebraProg_ / Zebra_program は名前に反して表示専用パス全体（zebra.frag）
    struct ExtraLocs {
        GLint sobelMode = -1, sobelThreshold = -1, sobelColor = -1;
        GLint zTex = -1, zHighOn = -1, zHigh = -1, zLowOn = -1, zLow = -1, zPeriod = -1;
        GLint zOn = -1, zChannel = -1;          // ゼブラ ON/OFF、チャンネル表示
        GLint cOrig = -1, cOn = -1, cDir = -1, cPos = -1, cLine = -1;   // 比較表示
        GLint sOn = -1, sGrid = -1, sSize = -1, sThr = -1, sBand = -1, sColor = -1; // タイル境界の段差
        GLint gMode = -1, gAmount = -1;         // ガウシアン：ぼかし / シャープ化
    } xl_;
    GLuint zebraProg_ = 0;
    struct shader {
        GLuint progId = 0;
        GLint loc_tex = 0;
        GLint loc_texelSize = 0;
        GLint loc_filterEnabled = 0;
        GLint loc_radius = -1;           // 0 = シェーダ内の固定 7x7 カーネル（Widgets 版）
        GLint loc_kernel = -1;
    };
    shader Sobel_shader;
    shader Gaussian_shader;
    shader Averaging_shader;
    shader Color_shader;                 // 画像補正 ＋ 色補正 ＋ トーンカーブ（1 パス）
    QOpenGLShaderProgram Color_program;
    struct ColorLocs { GLint toneOn = -1, brightness = -1, contrast = -1, shadows = -1, highlights = -1, gamma = -1,
                       rgbOn = -1, wb = -1, gain = -1, curveOn = -1, curveTex = -1, offset = -1, rgbGamma = -1, saturation = -1; } cl_;

    // ---- フェンス（GLsync は void* 相当の不透明ポインタ）----
    mutable QMutex fenceMutex_;
    GLsync frameFence_       = nullptr;
    bool   frameFenceWaited_ = false;
    GLsync displayDoneFence_ = nullptr;   // 描画の最後の描画（afterRendering のたび。swap の前）
    GLsync backFreeFence_    = nullptr;   // 今の裏を描画が読み終えた（表から外した sync の時点の displayDoneFence）

    // ---- CUDA interop ----
    cudaGraphicsResource* cudaResource1 = nullptr;   // 入力テクスチャ
    cudaGraphicsResource* cudaResource2 = nullptr;   // FBO（NVENC / ヒストグラム）
    cudaGraphicsResource_t cudaResource_screenshot = nullptr;
    CUDA_ImageProcess* CUDA_IMG_Proc = nullptr;
    cudaStream_t interop_stream = nullptr;
    cudaEvent_t encode_gl_event = nullptr;

    CudaObjRetireRing inputSurfRetire;
    CudaObjRetireRing fboTexRetire;

    // in-flight クランプ（GLWidget と同じ理由で 2）
    static const int kMaxFramesInFlight = 2;
    cudaEvent_t frameDone[kMaxFramesInFlight] = {};
    bool        frameDoneValid[kMaxFramesInFlight] = {};
    int         frameDoneNo = 0;

    // ---- エンコード ----
    int encode_state = STATE_NOT_ENCODE;
    int prev_encode_state = STATE_NOT_ENCODE;
    save_encode* save_encoder = nullptr;

    // ---- 動画情報 ----
    int width_ = 0, height_ = 0;
    // 処理経路: false = 8bit 経路（テクスチャ RGBA8）、true = 10bit 経路（RGBA16）
    //   入力・fbo・tempfbo の 3 枚がこの形式。CUDA のカーネルも経路ごとに別（cuda_kernels/*_8bit / *_10bit）
    bool rgba16_ = false;
    bool wantsRgba16(const VideoFrame& Frame) const;   // この素材は 10bit 経路で処理するか
    bool p010ToSurface(const VideoFrame& Frame, cudaSurfaceObject_t surf);   // 10bit 経路の NVDEC 入力
    int FrameNo = 0;
    bool frame_valid_ = false;
    quint64 frame_serial_ = 0;
    const DecodeInfo& VideoInfo = DecodeInfoManager::getInstance().getSettings();

    QElapsedTimer fpsTimer;
    int fpsCount = 0;
    PerfMeter perf_;             // 性能 HUD（OFF の間は何もしない）

    // ---- 表示の計測（syncFront / recordShownFrame / onFrameShown）----
    //   時刻はすべて mono_now_ns（__global__.h。QPC の ns。スレッド・DWM の vblank と同じ物差し）
    struct ShownFrame {
        quint64 serial   = 0;    // frame_serial_（0 = なし）
        int     frameNo  = -1;
        qint64  uploadNs = -1;   // upload の先頭（一時停止中の描き直しは描いた時刻）
        qint64  releaseOffNs = -1;   // その upload の前に描いた拍で、描画を頼んでから次のコマを積んでよくなるまで（frameCycleMs）
        quint32 cycleEpoch = 0;      // upload したときの cycleEpoch_
        quint32 workEpoch = 0;       // upload したときの workEpoch_
        qint64  tickNs = 0, decodeBeginNs = 0, emitNs = 0, recvNs = 0;   // VideoFrame の t_*（0 = なし）
        int     paced = 0;                                              // VideoFrame::paced
        qint64  wakePlanNs = 0, wakeNs = 0; int pendWaits = 0;          // VideoFrame::t_wake_plan_ns / t_wake_ns / pend_waits
        int     dropped = 0;                                            // VideoFrame::paced_dropped
        qint64  releaseNs = 0;   // 出してよい時刻（0 = すぐ）
        quint64 releaseGen = 0;  // 表に入れてよい sync の回数（表示のペースの予定。0 = 予定なし）
        quint64 entryGen = 0;    // 実際に表に入った sync の回数
        bool    heldNotReady = false;   // GPU の処理が終わっておらず、入れ替えを見送った sync があった
        qint64  syncNs = 0;      // 表に入れた sync の時刻
        quint64 upSeq = 0;       // upload の通し番号（計測の hostStamps_。rerender は 0）
        // upload の内訳（計測。ms、-1 = なし）: 2 つ前のコマの GPU 待ち・入力テクスチャの map・FBO_Rendering・全体
        double  upWaitMs = -1, upMapMs = -1, upFboMs = -1, upTotalMs = -1;
    };

    // ---- 組（Slot）の輪（videoengine_ring.cpp。この見出しのコメントは先頭の説明）----
    struct Slot {
        bool   valid = false;                      // 表: 出すコマがある
        GLuint fbo = 0, fboTex = 0, tempfbo = 0, tempTex = 0;
        cudaGraphicsResource* res = nullptr;       // fboTex の登録（NVENC / ヒストグラム / スポイト）
        cudaGraphicsResource* resShot = nullptr;   // fboTex の登録（画像保存）
        int    w = 0, h = 0; bool rgba16 = false;  // fbo / tempfbo を作ったときの大きさ・形式
        GLuint dispTex = 0;                        // 表示するテクスチャ（fboTex か tempTex）
        QSize  size;                               // その大きさ
        GLuint histFbo = 0, histTex = 0;
        QSize  histSize{480, 320};
        bool   histValid = false;
        ShownFrame shown;                          // このコマ（表示の計測）
    };
    struct ReadyFrame {                            // 処理済みで、まだ表に入っていないコマ
        Slot    slot;
        GLsync  fence = nullptr;                   // このコマの GPU の処理（engine が書き終えた）
        qint64  releaseAtNs = 0;                   // 出してよい時刻（0 = すぐ）
        quint64 releaseAtGen = 0;                  // 表に入れてよい sync の回数（0 = 数えない）
        bool    heldNotReady = false;              // GPU の処理が終わっておらず見送った sync があった
    };
    struct SpareSlot {                             // 空いている組
        Slot   slot;
        GLsync freeFence = nullptr;                // 描画がこの組を読み終えた（表から外したときの displayDoneFence）
    };
    Slot front_;                                   // 表（書くのは syncFront だけ）
    std::deque<ReadyFrame> ready_;                 // 処理済み（出す順）
    std::vector<SpareSlot> spare_;                 // 空き
    std::vector<GLsync> deadFences_;               // 捨てたフェンス（engine のコンテキストで消す。deleteDeadFences）
    int    ringSize_ = 2;                          // 組の数（decideRingSize）
    int    slotsMade_ = 0;                         // 今ある組の数（表・処理済み・裏・空きの合計）
    // 診断: 最後の rebuildRing で作った・消した組の数と時間（最初のコマの upload の内訳のログ）
    int    ringMadeLast_ = 0, ringFreedLast_ = 0;
    double ringMakeMsLast_ = 0, ringFreeMsLast_ = 0;
    // 裏の状態（fbo などのメンバが指す組）
    int    backW_ = 0, backH_ = 0; bool backRgba16_ = false;   // fbo / tempfbo を作ったときの大きさ・形式
    bool   backHistValid_ = false;     // 裏のヒストグラムのプロットがこのコマのものか
    qint64 nextReleaseNs_ = 0;         // 次に描くコマの出してよい時刻（setNextRelease）
    quint64 nextReleaseGen_ = 0;       // 同・sync の回数（setNextReleaseGen）
    // 輪の操作（videoengine_ring.cpp。engine のコンテキストで。syncFront だけは描画の sync）
    Slot   takeBack();                             // 裏の組をメンバから外して返す（メンバは空になる）
    void   putBack(const Slot& s);                 // 組を裏にする（メンバへ）
    bool   createSlot(Slot& s, int width, int height);   // fbo / tempfbo と CUDA の登録を作る（GUI スレッドで。SlotMaker が無いとき）
    // 組を n 個頼む（SlotMaker が別スレッドで作り、onSlotMade で受け取る。SlotMaker が無ければここで作る）
    void   requestSlots(int n, int width, int height);
    void   onSlotMade(const SlotMaker::Made& m);    // 別スレッドで作った組を受け取る（FBO はここで作る）
    void   discardMade(const SlotMaker::Made& m);   // 要らなくなった組（大きさ・形式が変わった）を消す
    void   takeSpareToBack();                       // 空きの組を裏にする（acquireBack）
    SlotMaker* slotMaker_ = nullptr;                // 組のテクスチャを作る専用のスレッド
    int    slotsPending_ = 0;                       // 頼んでまだ受け取っていない組の数
    void   destroySlot(Slot& s);                   // 組を消す（GL の名前は描画が読み終えてから: retireGl）
    bool   acquireBack();                          // 書く組を用意する（裏 → 空き → 新しく作る → 一番古い処理済みを上書き）
    void   commitBack(qint64 releaseAtNs, quint64 releaseAtGen);   // 書き終えた裏を処理済みへ
    void   dropAllReady();                         // 処理済みのコマを出さずに空きへ（reset）
    void   rebuildRing(int width, int height);     // 解像度・形式が決まった（ファイルを開いた）: 組の数を決めて作り直す
    int    decideRingSize(qint64 bytesPerSlot) const;   // 表示用 GPU の空きメモリから（2〜4）
    void   deleteDeadFences();
    qint64 slotBytes(int width, int height, bool rgba16) const;
    qint64 retiredBytes_ = 0;                      // retireGl でまだ消していない分（空きメモリに足して数える）
    bool   ringDecided_ = false;                   // 今のファイルの組の数を決めた（reset で false）
    bool   ringCompleteSent_ = false;              // ringCompleted を出した（組の数を決め直すと false）
    // ファイルの後始末（releaseFileResources）
    bool   releasing_ = false;
    qint64 releaseStartNs_ = 0;
    int    releaseRenders_ = 0;                    // 後始末の間に画面に入った描画の回数（ログ用）
    Slot   releasedFront_;                         // 後始末で表から外した組（syncFront が外し、continueRelease が消す）
    bool   forceInputReinit_ = false;              // 次の upload で入力テクスチャなどを作り直す
    void   continueRelease();
    int    texDeletesPending_ = 0;                 // SlotMaker に消すのを頼んで終わっていない回数
    qint64 releaseFreedBytes_ = 0;                 // 後始末で消した量（ログ用）
    double releaseDeleteMs_ = 0;                   //   それを消すのにかかった時間（SlotMaker のスレッド。ログ用）
    void   onTexturesDeleted(qint64 bytes, int count, double ms);
    void   noteRingProgress();                     // そろったら ringCompleted を 1 回出す
    std::atomic<qint64> lastSyncNs_{0};
    qint64 lastTickRecvNs_ = 0;
    qint64 lastTickPostNs_ = 0;
    std::atomic<bool> frontReset_{false};   // reset で表を消す（次の sync で）
    std::atomic<quint64> syncGen_{0};     // vblank の拍の回数（onVblankTick）
    std::atomic<int> plannedEvery_{1};    // 表示の間隔の予定（vblank の数。setPlannedPresentInterval）
    std::atomic<int> notReadyHolds_{0};   // 裏のコマの GPU の処理が終わっておらず入れ替えなかった sync の数（CSV の not_ready）
    std::atomic<quint64> renderGen_{0};   // 画面に入った描画の回数（retireGl の消してよい時期）
    struct RetiredGl { GLuint tex = 0, fb = 0; quint64 gen = 0; qint64 bytes = 0; };
    std::vector<RetiredGl> retiredGl_;
    QTimer* releaseTimer_ = nullptr;   // 出してよい時刻の 1/4 周期後に、まだ裏に残っていれば kickPresent（拍が止まったときの保険）
    bool   heartbeat_ = false;         // 拍の最中（setHeartbeat）
    bool   inKick_ = false;            // kickPresent が送った UpdateRequest（止めない）
    bool   deferredUpdate_ = false;    // 拍の間に止めた UI の更新がある（holdUiRender・eventFilter）
    int    kicks_ = 0;
    bool   awaitingPresent_ = false;   // この vblank の拍で描画を頼み、その描画がまだ GPU で終わっていない（vblankDrawIssued を待たせている）
    GLsync drawDoneWaitFence_ = nullptr;   // その描画の終わりのフェンス（displayDoneFence_ の写し。比べるだけで消さない）
    QTimer* drawDoneTimer_ = nullptr;      // その終わりを 1ms ごとに見直す（pollDrawDone。DrawDoneWaiter が使えないときだけ）
    void   pollDrawDone();
    DrawDoneWaiter* drawDoneWaiter_ = nullptr;   // 描画の終わりを待つ専用のスレッド（通ったら onDrawDone。GPU で順番を決められないとき）
    DrawOrderFence* drawOrder_ = nullptr;        // 描画の合図（PresentHost のもの）
    cudaExternalSemaphore_t drawOrderSem_ = nullptr;   // それを CUDA に読み込んだもの（あれば GPU で順番を決める）
    GLsync drawWaitFence_ = nullptr;   // DrawDoneWaiter に渡すフェンス（noteAfterRendering が描画の終わりに張る。渡したらそちらのもの）
    quint64 drawWaitToken_ = 0;        // 拍で描画を頼むたびに進める。古い拍の知らせ（onDrawDone）を捨てる
    qint64 drawKickNs_ = 0;            // 拍で描画を頼んだ時刻（onVblankTick → kickPresent。frameCycleMs の起点）
    qint64 drawReleaseOffNs_ = -1;     // 最後に描いた拍で、描画を頼んでから次のコマを積んでよくなるまで（releaseAfterDraw。frameCycleMs）
    void   releaseAfterDraw();         // この拍の描画の後: 次のコマを積んでよい（vblankDrawIssued）
    void   onDrawDone(quint64 token, qint64 doneNs);
    int    ticksSinceDraw_ = 0;        // 最後に描画を頼んでから何 vblank 経ったか（UI だけの更新をまとめる。onVblankTick）
    double diagTargetFps_ = 0, diagCapFps_ = 0;
    bool   diagOver_ = false;
    double uploadCpuEmaMs_ = 2.0;
    RecentSamples<32> readyLat_;      // upload → GPU の処理の終わり（readyLatencyMs）
    RecentSamples<32> gpuWork_;       // 1 コマの GPU の仕事（gpuWorkMs）
    RecentSamples<64> renderGpu_;     // 1 回の描画の GPU の時間（renderGpuMs）
    RecentSamples<64> readySpan_;     // 処理に要る時間（readySpanMs）
    qint64 startTraceUntilNs_ = 0, startTraceBeginNs_ = 0;   // traceStartup
    RecentSamples<64> frameCycle_;    // 1 コマに要る時間（frameCycleMs）
    quint32 cycleEpoch_ = 0;          // 測り直した回数（restartFrameCycle。その前に upload したコマは数えない）
    quint32 workEpoch_ = 0;           // 1 コマの仕事が変わった回数（restartWorkMeasure。その前に upload したコマは数えない）
    // 表示の実績（自前の表示のときだけ。onPresentShown）
    PresentTimeline* timeline_ = nullptr;
    unsigned shownPresentId_ = 0;      // onPresentShown で受けた present の番号（recordShownFrame が onFrameShown へ渡す）
    int      lateFrames_ = 0;          // 表示側で vblank に遅れたと分かったコマのうち、まだ取りこぼしとして数えていない数
    // GUI スレッドが止まった所の計測（CSV）。前のコマが出てからこのコマが出るまで
    double upWaitMs_ = -1, upMapMs_ = -1;   // 今の upload の分（FBO_Rendering が rendered_ に移す）
    double kickMaxMs_ = 0, kickSumMs_ = 0;  // kickPresent の sync で止まった時間
    double swapToGuiMaxMs_ = 0;             // swap の通知が GUI スレッドに届くまで
    qint64     logT0Ns_ = 0;            // CSV の t_ms の起点
    qint64     prevTickNs_ = 0;         // 前に出たフレームの刻み（刻みの間隔）
    qint64     prevVblankIdx_ = -1;     // 前に出たフレームが乗った vblank の番号（DWM。時刻から数える）
    qint64     prevVblankNs_  = 0;      // 前に出たフレームの swap の後の最初の vblank の時刻
    mutable int    loggedGridSrc_ = -2;   // ログに出した格子の出どころ・周期（logGridChange）
    mutable double loggedGridPer_ = 0;
    void logGridChange(int src, double perNs) const;
    mutable int lastGridSrc_ = -1;      // vblankGrid の出どころ（1 = ウィンドウのモニター、0 = DWM、-1 = なし。CSV の vb_src）
    QQuickWindow* presentWindow_ = nullptr;
    // swap の回数と時間（CSV の swaps / swap_ms / swap_max_ms。前に出たコマから今のコマが出るまで）
    std::atomic<qint64> afterRenderNs_{0};   // 描画が書く
    int        swapsSincePresent_ = 0;
    double     swapMaxMsSince_ = -1;
    qint64     pendingUploadNs_ = -1;   // upload の先頭の時刻（FBO_Rendering が rendered_ に移す）
    ShownFrame rendered_;               // 最後に fbo に描いたフレーム
    ShownFrame presented_;              // 最後に画面に出たフレーム
    qint64     lastPresentNs_ = -1;     // 前に出た時刻（-1 = 起点なし）
    int        lastPresentFrame_ = -1;
    int        overwrittenSince_ = 0;   // 前に出てから、出る前に上書きした枚数
    bool       steady_ = false;
    std::unique_ptr<QFile>       presentLogFile_;
    std::unique_ptr<QTextStream> presentLog_;     // file より後に宣言（先に壊して flush する）
    bool       presentLogTried_ = false;
    int        presentLogLines_ = 0;

    // ---- ヒストグラム（GL のコンピュートシェーダ。videoengine.cpp の histgram_Analysys）----
    //   フレームの GL の処理（fbo への描画）と同じ GL の待ち行列で集計する。CUDA との受け渡し（map / unmap）を挟まない
    HistStats  h_hist_stats{};       // 読み出しが終わったコマの統計（ふつう 1 コマ前。CPU でヒストグラムから求める）
    QOpenGLShaderProgram histCount8_, histCount10_, histFinish_;
    bool   histProgOk_ = false;
    GLint  histSizeLoc8_ = -1, histSizeLoc10_ = -1, histBinsLoc_ = -1;
    GLuint histSsbo_ = 0;            // uint[3 × 1024]（R → G → B。8bit 経路は先頭の 3 × 256 を使う）
    static constexpr int kHistReadSlots = 3;
    GLuint  histReadBuf_[kHistReadSlots] = {};
    GLsync  histReadFence_[kHistReadSlots] = {};
    int     histReadBins_[kHistReadSlots] = {};
    quint64 histReadSeq_[kHistReadSlots] = {};
    quint64 histReadNext_ = 0, histReadTaken_ = 0;
    bool    buildHistPrograms();
    void    collectHistStats();
    std::vector<int> hist_labels_;
    int num_bins = 256;            // 最後に集計した段数（8bit 経路 256、10bit 経路 1024 = HIST10_BINS）

    // ---- スクリーンショット ----
    uint8_t* d_cudaScreenshot = nullptr;
    size_t d_cudaScreenshotPitch = 0;
    cudaStream_t screenshotStream = nullptr;
    std::unique_ptr<gpuimg::Encoder> screenshotEncoder;
    std::atomic<bool> screenshotSaving{false};
};

#endif // VIDEOENGINE_H
