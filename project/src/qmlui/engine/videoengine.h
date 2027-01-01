#ifndef VIDEOENGINE_H
#define VIDEOENGINE_H

// ==============================================================
// VideoEngine: 処理部（デコード結果の変換・画像処理・表示用の縮小・エンコード・画像保存）
//   全解像度の画像は CUDA の array（FrameStore）に置き、処理もすべて CUDA。画面への描画と Present は PresentHost。
//   1 コマの流れ: upload（デコード結果を変換して全解像度の入力へ）→ renderToBack（処理パス → 全解像度の処理後、
//     ヒストグラム、表示用の縮小と表示ツール → 表示の大きさの組のテクスチャ）→ 組の輪で表へ。
//   画像保存・エンコード・スポイトは全解像度から読む。組（表示の大きさ）は表示の D3D11 のデバイス（PresentHost の
//   swapchain と同じ）のテクスチャで、CUDA が書き Qt Quick が読む。順番は D3D11FrameSync の共有フェンス（GPU の上）。
//   GL は使わない（処理は CUDA、表示は D3D11）
//   組の輪・GPU 上の順序（フェンス）・拍は docs/RENDER_CORE.md 1・6
// ==============================================================

#include "src/videoprocess/encode/save_encode.h"
#include "src/imageprocess/cuda_imageprocess.h"
#include "src/imageprocess/framestore.h"   // 全解像度の入力・処理後（CUDA の array）
#include "src/imageprocess/d3d11planes.h"  // その置き場を D3D11 のテクスチャにするとき
#include "src/imageprocess/procparams.h"   // 処理パスの値
#include "src/main/__global__.h"
#include "src/qmlui/engine/displaytexture.h"  // 組のテクスチャ（D3D11 ＋ CUDA の surface）
#include "cuda_kernels/histogram_10bit.h"   // HIST10_BINS
#include "src/qmlui/engine/hmdfeed.h"          // HMD に渡すコマ
#include "src/qmlui/diag/perfmeter.h"       // 性能 HUD の計測
#include "src/qmlui/diag/recentsamples.h"   // 直近の測り値の百分位

#include <QImage>
#include <QObject>
#include <QElapsedTimer>
#include <QMutex>
#include <QTimer>
#include <QVariantMap>
#include <QRectF>
#include <cuda_runtime.h>
#include <atomic>
#include <memory>
#include <vector>
#include <deque>

class QFile;
class QTextStream;
class QQuickWindow;
class PresentTimeline;
class D3D11FrameSync;
struct ID3D11Texture2D;

class VideoEngine : public QObject
{
    Q_OBJECT

public:
    explicit VideoEngine(QObject* parent = nullptr);
    ~VideoEngine() override;

    // QML 側（VideoItem / HistogramItem）が参照する唯一のインスタンス
    static VideoEngine* instance() { return s_instance; }

    // 表示用の GPU の決定（メインのモニターの GPU と同じ CUDA のデバイス）・CUDA ストリーム。GPU 情報の確定もここ。
    bool initialize();
    // 表示用の GPU の DXGI のアダプタ（LUID。PresentHost が swapchain をここに作る。0 = 決められなかった）
    quint64 displayAdapterLuid() const { return displayLuid_; }
    // 表示の D3D11（PresentHost の swapchain のデバイスと順番のフェンス）をつなぐ。組のテクスチャはそのデバイスに作る。
    //   detach は PresentHost が消える前に（CUDA の仕事を終えて組を全部消す）
    void attachDisplay(D3D11FrameSync* sync);
    void detachDisplay();

    // ---- デコード側からの入口 ----
    //   upload: 新しいコマ、rerender: 停止中の再描画（前に描いたコマから何か変わったときだけ描く: rerenderNeeded）
    void upload(const VideoFrame& Frame);
    bool sourceHasAlpha() const { return sourceHasAlpha_; }   // 今のコマの素材にアルファがある
    void rerender(const VideoFrame& Frame);

    // ファイルを閉じたとき（画面を黒に戻す）
    void reset();
    // ファイルの後始末（DECODE_CORE.md 3.7）: 組を全部消し、消し終えて GPU で終わったら fileResourcesReleased
    void releaseFileResources();
    bool releasingFile() const { return releasing_; }

    // エンコード状態（STATE_NOT_ENCODE / ENCODE_READY / ENCODING）
    void encode_mode(int flag);
    // エンコードを今すぐ終える（キャンセル・設定画面を閉じたとき）。積んだ分は書き出して閉じ、
    //   結果は encode_finished / encode_error で知らせる。エンコーダが無ければ何もしない
    void stopEncode();
    // エンコード中なら理由を付けて中断する（ここまでのファイルは閉じる。encode_error で知らせる）。デコードの失敗など外からの中断
    void abortEncodeWith(const QString& reason);

    // フィルタの ON/OFF・パラメータを変えたら立てる（次の描画で処理パスの値 procParams_ を作り直す）
    bool filter_change_flag = true;

    // ガウシアン / 平均化の係数（行優先 size×size、正規化済み）。次の描画で GPU へ送る
    void setFilterKernel(bool gaussian, int size, const std::vector<float>& coeffs);
    bool screenshot_flag = false;

    int MinFrame = 0;
    int MaxFrame = 0;
    int encode_FrameCount = 0;
    int lastEncodeFrames() const { return lastEncodeFrames_; }
    // 書き出しの位置 = 範囲の先頭から何コマ目まで進んだか（素材にコマの抜けがあると、書いた枚数より大きい）
    int encodePosition() const { return encode_FrameCount > 0 ? lastEncodedNo_ - MinFrame + 1 : 0; }
    int lastEncodePosition() const { return lastEncodePosition_; }
    bool encodeUncompressed() const { return save_encoder && save_encoder->xferUncompressed(); }   // 書き出しの転送の圧縮を準備できなかった
    int lastEncodeFrames_ = 0;   // 前回の書き出しで実際に書いたコマ数（stopEncode で控える。完了の表示）
    int lastEncodePosition_ = 0;   // 前回の書き出しで着いた位置（encodePosition）
    int lastEncodedNo_ = -1;   // 最後に書いたコマの番号（先頭へ戻った・範囲の終わりに着いたのを見分ける。encodeFrame）
    int firstEncodedNo_ = -1;  // 最初に書いたコマの番号
    quint32 lastEncodedSeq_ = 0;   // 最後に書いたコマの decode_seq（送り直しを見分ける）
    bool encodeReachedEnd() const { return encode_FrameCount > 0 && lastEncodedNo_ >= MaxFrame; }   // 範囲の最後のコマまで書いた

    double fps = 0.0;            // 処理したコマの FPS（表示用）

    // 性能 HUD の計測（PlayerController が ON/OFF・集計の取り出し・デコード時間の追加をする）
    PerfMeter& perf() { return perf_; }

    // ---- GUI スレッドから（最後に描いたフレーム = 裏の状態）----
    bool    hasFrame()        const { return frame_valid_; }
    // 映像の大きさ。displaySize は向きを直した後（映す範囲・スポイトなど画面側の座標はすべてこちら）、sourceSize はデコードしたまま
    QSize   sourceSize()      const { return QSize(width_, height_); }
    QSize   displaySize()     const;   // 立体の片目だけを映しているときは、その目の絵の大きさ
    QSize   displaySizeFor(int turn) const { return (turn & kTurnSwap) ? QSize(height_, width_) : QSize(width_, height_); }
    // 向き（TurnBits。cuda_kernels/orientation.h）。全解像度の画像はそのままで、表示・画像保存・スポイトが読むときに直す。
    //   変えたら今のコマを描き直す（turnChanged で VideoItem が映す範囲を渡し直す）
    int     turn()            const { return turn_; }
    void    setTurn(int turn);
    // VR・立体の素材の形式（vr_view.h）。変えたら今のコマを描き直す（vrChanged で VideoItem が範囲・向きを渡し直す）
    const VrSource& vr()      const { return vr_; }
    void    setVr(const VrSource& v);
    int     vrGen()           const { return vrGen_; }      // setVr で変わるたびに増える
    // その絵を描いたときの VR・立体の状態
    struct VrShown {
        int    gen = 0;                            // vrGen（今と違えば、前の形式の絵）
        QSize  disp;                               // displaySize
        QSize  inner;                              // 見回す形式: 書いた範囲の真ん中の、頼まれた大きさ（外側は余白）。空 = 平らな表示
        VrLook look;                               //   と、見ていた向き
        bool   warp = false;                       //   見る向きが変わった分をかけ直してよい（画面に固定の線 = 比較の境目が無い）
    };
    const VrShown& frontVr()  const { return front_.vr; }
    // 画面の位置（displaySize の画素。見回す形式では画面全体をその大きさとみなす）→ 元画像の画素。映像の無い所なら false
    bool    screenToSource(int x, int y, int& sx, int& sy) const;
    // 10bit 経路か（全解像度の画像が 1 画素 8 バイト）。10bit 以上か HDR の素材のとき upload が自動で切り替える
    bool    highBitDepth()    const { return rgba16_; }
    bool    canBeHdr()        const { return canBeHdr_; }   // 今の素材を PQ / HLG として読めるか（「素材の種類」を選べるか）
    bool    hdrSource()       const { return hdr_; }   // 今の素材を HDR（RGBA16F）で処理している
    // HDR 素材の出し方（docs/RENDER_CORE.md 1.5）。PresentHost が表示モードとモニターの状態から決めて渡す（setHdrOut）。
    //   次に描くコマから使い、止まっていれば今のコマを描き直す
    struct HdrOut {
        float whiteNit = 0;   // HDR で出すときの UI の白。0 = SDR に圧縮して出す
        float maxNit   = 0;   // この明るさに収まるように圧縮する（モニターの最大）。0 = 圧縮しない。HDR 化では、白をこの明るさまで伸ばす
        float expand   = 0;   // SDR 素材の HDR 化の強さ（0..1。0 = しない）
        bool  on() const { return whiteNit > 0; }
        bool  operator==(const HdrOut& o) const { return whiteNit == o.whiteNit && maxNit == o.maxNit && expand == o.expand; }
    };
    //   sdr: SDR 素材の出し方。モニターの HDR がオンなら、HDR 化（1.10）か、原色が BT.709 でなければ広い色のまま（1.8）。表示モードにはよらない
    void    setHdrOut(const HdrOut& out, const HdrOut& sdr);
    // 画面のガンマ（AppSettings::screen_gamma10。SDR で出すときの見え方だけ）。設定かモニターの HDR の状態が変わったら呼ぶ
    void    updateScreenGamma(bool monitorHdr);
    // 素材の種類・色の範囲を変えた（decode_thread::apply_source_kind の後）: 次のコマから。止まっていれば今のコマを変換からやり直す（rerender）
    void    sourceKindChanged() { sourceDirty_ = true; }
    // Log 素材に使う LUT（AppSettings::log_lut がオンのとき）。変えたら sourceKindChanged も呼ぶ
    void    setLogLut(std::shared_ptr<const CubeLut> lut) { logLut_ = std::move(lut); }
    bool    hasLogLut()       const { return logLut_ != nullptr; }
    bool    logSource()       const { return log_; }   // 今の素材を Log として読んでいる
    HdrOut  hdrOut()          const { return hdr_ ? hdrOut_ : sdrOut_.expand > 0 || wideSdr() ? sdrOut_ : HdrOut(); }   // 今の素材の出し方（普通の SDR 素材なら off）
    bool    wideSdr()         const { return !hdr_ && VideoInfo.color.sdrPrim != HDR_PRIM_BT709; }   // 原色が BT.709 でない SDR 素材
    static HdrLook hdrLook() { return { g_AppSettings.hdr_curve, g_AppSettings.gamut_soft ? 1 : 0 }; }
    // スポイト: 位置（左上原点、-1 で停止）を指定すると、描いたコマごとにその画素（補正後・補正前）を拾う。
    //   pickResult は最後に拾えた値 {frame, x, y, r, g, b, r0, g0, b0}
    void setPickRequest(int x, int y) { pickX_ = x; pickY_ = y; if (x < 0) pickResult_.clear(); }
    QVariantMap pickResult();
    QVariantMap lastPick() const { return pickX_ < 0 ? QVariantMap() : pickResult_; }
    // 今の場面の圧縮の基準（nit。画面に出す用。使っていなければ 0）
    float   scenePeakNit()    const { return hdr_ && peakOk_ && g_AppSettings.hdr_peak_scene ? CUDA_IMG_Proc->hdr_peak_shown() * kHdrWhiteNit : 0.0f; }
    bool    histValid()       const { return hist_valid_; }
    // VideoItem が映す範囲（元画像の画素。左上原点）と、それを出す画面の画素数。
    //   次に描くコマから、組のテクスチャをこの範囲・大きさで作る。新しいコマが来ない（一時停止など）ときは
    //   今のコマを描き直す（redisplay）。大きさは組のテクスチャ（displayCap）までに抑える
    //   look: 見回す形式で見ている向き（このとき srcRect は使わない）
    void    setView(const QRectF& srcRect, const QSize& outPx, const VrLook& look = {});
    // 窓がある画面の大きさ（実画素。PresentHost が最初と、画面が変わったときに渡す）
    void    setScreenPx(const QSize& px);

    // ---- HMD（videoengine_hmd.cpp。docs/RENDER_CORE.md 10）----
    //   setHmdOn: 今のコマを HMD のスレッドに見せる・やめる（GUI スレッド。やめるのは、そのスレッドが終わってから）
    //   drawHmd : HMD のスレッドから。今のコマを両目に描く（積むだけ）
    bool    setHmdOn(bool on);
    HmdDrawn drawHmd(const HmdDraw& d, quint64& serial);
    int     hmdDevice()       const { return hmd_.device; }   // 描くのに使う CUDA のデバイス（表示用の GPU）

    // ---- 描画の sync から（VideoItem / HistogramItem::updatePaintNode）----
    //   syncFront: 出してよく GPU の処理も終わった一番新しいコマを表に入れる。何回呼んでもよい（入れ替えは 1 回）
    bool    syncFront();
    bool    frontValid()       const { return front_.valid; }
    // 表の組のテクスチャ（D3D11、RGBA16F、上の行が 0 行目）。左上の frontUsed() の範囲に、元画像の frontView() を映してある
    ID3D11Texture2D* frontTexture() const { return front_.tex.tex; }
    QSize   frontTexSize()     const { return front_.tex.size; }
    quint64 frontTexId()       const { return front_.tex.id; }   // 組のテクスチャを作るたびに違う番号（包み直すか）
    QSize   frontUsed()        const { return front_.used; }
    QRectF  frontView()        const { return front_.view; }
    float   frontHdrWhite()    const { return front_.valid ? front_.hdrWhite : 0.0f; }   // HDR 用の値で作った絵なら、そのときの UI の白（nit）。0 = SDR
    int     frontTurn()        const { return front_.turn; }   // その絵を描いたときの向き（turn() と違えば古い絵）
    // 表に出ているヒストグラム（R → G → B の順に nb 段ずつ）。表のコマの読み出しが終わっていればそのコマ、
    //   まだなら読み出しが終わっている一番新しいコマのもの（vsync オフでは GPU が終わる前に表に入るため）。
    //   key はコマが変わると変わる（描き直しの要否）。コマが変わったときに統計（histStats）も更新する。
    //   表のコマにヒストグラムが無ければ false
    bool    frontHistogram(const unsigned int*& bins, int& nb, quint64& key);
    // 表のコマの波形モニターの画像（videoengine_scope.cpp）。key は frontHistogram と同じ。前に返した key のままなら img は変えない
    //   戻り値 false = 出すものが無い（OFF・コマが無い・まだ 1 コマも読み出せていない）
    bool    frontWaveform(QImage& img, quint64& key);
    quint64 frontWaveSeq() const { return front_.valid ? front_.waveSeq : 0; }
    bool    frontWavePending() const { return front_.valid && front_.waveSeq != 0 && front_.waveSeq != shownWaveKey_; }
    // 表のコマのヒストグラムの通し番号（frontHistogram の key と比べる。0 = 無し）
    quint64 frontHistSeq() const { return front_.valid ? front_.histSeq : 0; }
    // 表のコマのヒストグラムをまだ読み出し中（frontHistogram は前のコマのものを返している）
    bool    frontHistPending() const { return front_.valid && front_.histSeq != 0 && front_.histSeq != shownHistKey_; }

    // 描画の sync から（VideoItem）: 表のコマを engine が書き終えるのを、描画（D3D11）が GPU で待つ。表ごとに 1 回
    void waitFrontWritten();
    // Present した絵が画面に入った（onPresentShown から）。画面に出たフレームの計測を onFrameShown へ渡す
    void recordShownFrame();
    // PresentHost から: Present した絵が画面に入った（待機ハンドルの合図）。timeline でどの vblank に出たかを判定する
    void onPresentShown(unsigned presentId, PresentTimeline* timeline);
    // 取りこぼしを表示の実績（PresentTimeline）で判定しているか（false = 表示の統計が取れない。Present の間隔から推測する）
    bool hasDisplayFeedback() const;
    // この vblank の描画を Present した: 次のコマを積んでよい（vblankDrawIssued）。
    //   順番は GPU が守る（次のコマの CUDA の仕事はこの描画の合図を待つ: upload）
    void notePresentIssued();
    // 描画のコマンドを出した（PresentHost::drawScene）。drawn = その描画の合図の値、cpuBeginNs = 描き始めた時刻（計測）
    void noteDrawSubmitted(quint64 drawn, qint64 cpuBeginNs);

    // ---- 表示の計測（画面に出たコマ。性能 HUD と CSV）----
    //   sync で表に入れたコマを、その後の Present が画面に入ったときに「出た」と数える（onFrameShown）
    void setPlaying(bool on) { playing_ = on; }   // 再生中か（逆再生も）。速さ重視のフィルタは再生中だけ
    void setSteadyPlayback(bool on);          // 安定して順方向に再生しているか（PlayerController::decode_view）。
                                              //   false の間は間隔の起点を捨てる（一時停止・シークの明けを数えない）

    // ---- 表示のペース（PlayerController が使う）----
    // 実際の vblank の格子。vbNs = 直近の vblank の時刻、perNs = 周期。取れなければ false
    bool   vblankGrid(qint64& vbNs, double& perNs) const;   // ウィンドウのモニター（VblankClock）→ 測れなければ DWM
    // 次のコマを書く組がある（裏・空き・まだ作っていない組）
    // 次のコマを upload してはいけない: この拍の描画がまだ積まれていない・終わっていない、
    //   または処理済みでまだ描いていないコマがある（RENDER_CORE.md 2.2）
    bool   drawPending() const { return !uploadFirst_ && (awaitingPresent_ || (heartbeat_ && !ready_.empty())); }
    bool   uploadingFirst() const { return uploadFirst_; }   // uploadBeforeDraw の最中
    bool   hmdWatching() const;                // HMD で見ている（直前まで HMD の絵を描いていた）
    // コマを作る拍を、モニターと HMD のどちらに合わせるか決める。fps = 再生の速さ（毎秒のコマ数。0 = 再生していない）
    void   chooseHmdClock(double fps);
    bool   hmdPaced() const { return hmdPace_.on() && heartbeat_ && hmdWatching(); }   // HMD の拍で作っている（uploadBeforeDraw が拍ごとに来る）
    bool   backFree() const { return back_.tex.valid() || !spare_.empty() || slotsMade_ < ringSize_; }
    // 今のファイルの組の数を決め、その数だけ作り終えた
    bool   ringComplete() const { return ringDecided_ && slotsMade_ >= ringSize_; }
    // 計測（診断）: 表示側が持っているメモリ（例「全解像度 2.26 GB ＋ 組 4 個 × 0.07 GB = 0.27 GB・消す待ち 0.00 GB」）
    QString ringMemoryText() const;
    int    ringSize() const { return ringSize_; }       // 組の数（2〜4。ファイルを開いたときに決める）
    int    readyCount() const { return int(ready_.size()); }   // 処理済みで表を待つコマの数
    // 表示の間隔の予定（PlayerController::presentEveryVblanks）。UI だけの更新はこの間隔まで待ってまとめる
    void setPlannedPresentInterval(int vblanks) { plannedEvery_.store(vblanks < 1 ? 1 : vblanks); }
    // 次に出すコマ（処理済みの先頭）が出してよい時刻を待っているか（その間は item を描き直させない。時刻になったら kickPresent が描かせる）
    bool   waitingRelease() const {
        if (ready_.empty()) return false;
        const ReadyFrame& r = ready_.front();
        return (r.releaseAtGen > 0 && r.releaseAtGen > syncGen_.load()) || r.releaseAtNs > mono_now_ns();
    }
    // 何回目の sync で表に入れてよいか（0 = 数えない）。setNextRelease の時刻は CSV と保険のタイマーにだけ使う
    void   setNextReleaseGen(quint64 gen) { nextReleaseGen_ = gen; }
    quint64 syncGen() const { return syncGen_.load(); }      // これまでの sync の回数（GUI スレッドから読む）
    qint64 lastSyncNs() const { return lastSyncNs_.load(); }  // 最後の sync の時刻（拍の vblank の時刻。VblankClock）
    qint64 lastTickRecvNs() const { return lastTickRecvNs_; }  // GUI スレッドがその拍を受けた時刻（診断。PresentTrace）
    qint64 lastTickPostNs() const { return lastTickPostNs_; }  // その拍を VblankClock が送った時刻（診断。GuiActivity）
    quint64 frontSerial() const { return front_.valid ? front_.shown.serial : 0; }   // 表にあるコマ（診断。PresentTrace）
    // 次の upload / rerender で描くコマを出してよい時刻（mono_now_ns。0 = すぐ）。1 回の描画で使い捨て
    void   setNextRelease(qint64 releaseAtNs) { nextReleaseNs_ = releaseAtNs; }
    void   setNextDue(qint64 dueNs) { nextDueNs_ = dueNs; }   // 同じコマの理想の時刻（vblank に合わせる前。HMD が出すコマを選ぶ。0 = すぐ）
    // upload にかかる CPU の時間の移動平均（ms。表示のペースが「今から間に合う vblank」を見積もる）
    double uploadCpuMs() const { return uploadCpuEmaMs_; }
    // upload の始めからそのコマの GPU の処理の終わりまで（ms。直近 32 枚の最大。-1 = 未測定）。CSV の ready_lat_ms
    double readyLatencyMs() const { return readyLat_.percentile(1.0, 1); }
    // 1 コマの GPU の仕事（ms。変換＋処理。待ちを含まない。直近 32 枚の 9 割の値）
    double gpuWorkMs() const { return gpuWork_.percentile(0.9, 8); }
    // 同じく中央値（表示の間隔の下限に使う。外れ値で上げない）
    double gpuWorkMedianMs() const { return gpuWork_.percentile(0.5, 8); }
    // 1 回の描画（UI と映像を画面へ）の GPU の時間（ms。直近 64 回の 9 割の値。測れていなければ -1）。vblank ごとに掛かる
    double renderGpuMs() const { return renderGpu_.percentile(0.9, 8); }
    // 処理に要る時間（ms。upload の始めから GPU の処理の終わり。順番待ちを含む。直近 64 枚の p99）。
    //   表示のペースは出す sync のこの時間前に upload する
    double readySpanMs() const { return readySpan_.percentile(0.99, 16); }
    // 1 コマに要る時間（ms）= 拍で描き始めてから次のコマを積めるまで ＋ 処理に要る時間（RENDER_CORE.md 3.1）。
    //   p = 0.9（上げる）・1.0（最大）。直近 64 枚。-1 = 未測定
    double frameCycleMs(double p) const { return frameCycle_.percentile(p, 16); }
    // 直近 16 枚の最大（下げてよいかを見る）
    double frameCycleRecentMaxMs() const { return frameCycle_.recentMax(16, 16); }
    // 1 コマに要る時間を測り直す（間隔を変えた。前の間隔で処理したコマも数えない）
    void   restartFrameCycle() { frameCycle_.clear(); ++cycleEpoch_; }
    // 1 コマの仕事が変わった: GPU の仕事・処理に要る時間・1 コマに要る時間をすべて測り直す
    void   restartWorkMeasure() { gpuWork_.clear(); readySpan_.clear(); ++workEpoch_; restartFrameCycle(); }
    // 映像を出すウィンドウ（PresentHost の見えない QQuickWindow。qmlapp.cpp が渡す）
    void   setPresentWindow(QQuickWindow* w);   // kickPresent の UpdateRequest の宛先。拍の間の UpdateRequest をここで止める
    // 拍（表示のペースの最中だけ）: ウィンドウの UpdateRequest を止め、vblank の拍で必要なときだけ描く（onVblankTick）
    void   setHeartbeat(bool on);
    bool   heartbeatOn() const { return heartbeat_; }
    // UI の変更で描きたい（PresentHost::requestFrame）。拍の最中は印だけ付けて次の拍でまとめる。true = 止めた
    bool   holdUiRender() { if (!heartbeat_) return false; deferredUpdate_ = true; return true; }
    // 見回す形式の見る向きを変えた（VideoItem）。拍の最中も、次のコマに障らない vblank で、かけ直した絵を描く（onVblankTick）
    void   requestLookDraw() { if (heartbeat_ && front_.vr.warp) lookMoved_ = true; }
    // 表示のペースの状態（CSV の target_fps / cap_fps / over。PlayerController が渡す）
    void   setPacingDiag(double targetFps, double capFps, bool over) { diagTargetFps_ = targetFps; diagCapFps_ = capFps; diagOver_ = over; }
    // ログ用の数（読んだら 0 に戻す）: 拍を打った回数、空回り止めで次の vblank まで待った回数
    int    takeKicks()      { const int n = kicks_; kicks_ = 0; return n; }

    // ヒストグラム統計（QML 表示用。表のコマのもの）
    QVariantMap histStats() const;
    // 切りのよい縦軸の目盛り（3 本。HistogramItem のグリッドと QML の目盛りが使う）
    static std::vector<int> make_nice_y_labels(int max_value);

protected:
    bool eventFilter(QObject* obj, QEvent* ev) override;

signals:
    void initialized();
    void frameReady();                // 新しい表示フレームができた
    void hdrSourceChanged();          // HDR 素材として処理するかが変わった（hdrSource。受け手は Queued）
    // 新しいコマが画面に入った（UI の通知を出す合図）。missCls = 取りこぼしの分類（classifyMiss）、
    //   swapMaxMs = 描画〜画面に入るまでの最長、guiLagMs = 画面に入った知らせが GUI スレッドに届くまでの最長
    void framePresented(qint64 presentNs, int missCls, double swapMaxMs, double guiLagMs);
    void backFreed();                 // 裏のコマが表に入り、裏が空いた（描画から出る。受け手は Queued）
    // 今のファイルの組が全部そろった（受け手は Queued）。PlayerController はこれと最初のコマを待って再生する（DECODE_CORE.md 3.8）
    void ringCompleted();
    void fileResourcesReleased();     // releaseFileResources の後始末が終わった（受け手は Queued）
    // この vblank の描画を GPU に積み終えた。次のコマの処理（upload）はこの後に積む
    void vblankDrawIssued();
    // HMD で見ている間だけ、拍ごとに: この拍の描画を待たずに、次のコマを積んでよい（同期の接続。onVblankTick）
    void uploadBeforeDraw();
    // この拍でコマを含む描画を積んだ（vblankDrawIssued の後）。次の拍まで GUI スレッドが空くので UI の通知を出す
    void drawIssued();
    void presentRequested();          // 出してよい時刻を待つコマがある。VideoItem / HistogramItem は update する
    void histogramChanged();
    void turnChanged(int from);       // 向きが変わった（from = 前の向き）
    void vrChanged(bool keepLook);    // VR・立体の形式が変わった（keepLook = 目だけ。見ている向きと範囲はそのまま）
    void pickUpdated();               // スポイトの値が新しいフレームの分に更新された
    void encode_finished();
    void encode_error(QString error);
    void screenshot_finished();
    // 画像を保存できなかった（screenshot_finished の前に出す）。level = "warning"（VRAM 不足）/ "error"
    void screenshotFailed(QString level, QString title, QString text);
    // VRAM の空きが足りず画像処理をかけられない（処理前を出している）。処理の設定が変わるまで 1 回だけ。
    //   maxConvPasses = 今の空きでかけられる畳み込み・ソーベルのパスの数（ガウシアン・ソーベル・平均化の ON の数の上限）
    void procVramShortage(QString text, int maxConvPasses);

private:
    static VideoEngine* s_instance;

    void renderToBack(const VideoFrame& Frame);
    void encodeFrame(const VideoFrame& Frame);   // 全解像度の処理後をエンコーダへ
    void abortEncode(const char* what, cudaError_t err);   // 受け渡しの失敗で中断する（エンコード中だけ）

    FilterTaps gaussKernel_, avgKernel_;  // ガウシアン / 平均化の係数（FilterKernel から）
    bool kernel_change_flag = false;

    // ---- 処理パス（全解像度の入力 → 処理後。CUDA。docs/IMG_PROCESS_CORE.md 5）----
    ProcParams  procParams_;              // 処理パスの値（設定・係数が変わったら作り直す。ON/OFF は毎コマ読む）
    bool encodeSdrReady();
    // 速さ重視（AppSettings::filter_fast）: 再生中だけ、フィルタを全画素ではなく表示の大きさの絵にかける（renderDisplay の proc_view）。
    //   処理後（全解像度）には補正までしか入らない。一時停止・画像保存・書き出しは全画素（IMG_PROCESS_CORE.md 5.7）
    bool fastFilters() const;
    bool playing_ = false;
    bool viewFiltered_ = false;           // 今の処理後にはフィルタが入っていない（表示のときにかける）
    bool process();                       // 処理パスをかける（処理後を決める: procIsInput_）
    bool procShortNotified_ = false;      // procVramShortage を出した（設定が変わるか、かけられたら戻す）

    // ---- 全解像度（FrameStore）。処理パスが全部 OFF のコマは処理後を作らず入力をそのまま使う ----
    FrameStore frames_;
    bool procIsInput_ = true;             // 今の処理後 = 入力（素通し）
    // 透明度（画像の素材）: 素材にアルファがあるか、変換で使った背景（ALPHA_BG_*）、入力の A にアルファを残したか（市松模様）
    bool sourceHasAlpha_ = false;
    int  alphaBgUsed_ = 0;
    bool alphaStored_ = false;
    const FrameStore::Plane& procPlane() const { return procIsInput_ ? frames_.in() : frames_.proc(); }

    void initFrameStore(int width, int height);
    void releaseFrameStore();             // 全解像度の画像を放す
    // 全解像度の画像の置き場（CUDA_VIEWER_FRAMES）:
    //   d3d（既定）: D3D11 のテクスチャ（BindFlags に RENDER_TARGET）を CUDA に取り込む（D3D11Planes）
    //   d3duav     : D3D11 のテクスチャ（UNORDERED_ACCESS）。cuda: cudaMallocArray。どちらも比べる用
    //   16K 8bit・フィルタ OFF の変換: d3d 1.30 / d3duav 1.76 / cuda 2.02 ms（fps 237 / 228 / 229。GL のテクスチャは 1.36 ms だった）。
    //   描画先にできるテクスチャはドライバがメモリを圧縮して持つため速いと見ている（UNORDERED_ACCESS だと圧縮されない）
    enum class FramesOn { D3d11, D3d11Uav, Cuda };
    FramesOn framesOn_ = FramesOn::D3d11;
    D3D11Planes d3dPlanes_;
    // 画像保存（videoengine_screenshot.cpp）。keepAlpha: 処理後の A を透明度としてそのまま保存する（false = 不透明）
    void doScreenshot(const VideoFrame& Frame, bool keepAlpha = false);
    // 透明のまま保存する要求か（背景が市松模様・PNG / TIFF・アルファのある画像）。変換からやり直すので upload の中で保存する
    bool shotKeepsAlpha(const VideoFrame& Frame) const;
    // VR・立体の素材で、見えている画面を保存するか（設定 screenshot_vr_view）と、その絵を dst（全解像度の画像と同じ形式）に描く処理。
    //   画面と同じ範囲・向きで、表示ツールと画面のガンマはかけない SDR。arr・surf は途中の絵（呼んだ側が放す）
    bool shotAsView() const;
    bool drawShotView(cudaArray_t& arr, cudaSurfaceObject_t& surf, void* dst, size_t pitch, const QSize& size);
    void shotWithAlpha(const VideoFrame& Frame, const SplitSurf& surf);
    void updateProcParams();              // 処理パスの値を今の設定に合わせる

    //   gradesOnUpload なら、補正をかけた処理後まで書く
    bool nvdecTilesToSurface(const VideoFrame& Frame, const SplitSurf& surf);   // NVDEC のタイル（8bit / 10bit）
    bool cpuFrameToSurface(const VideoFrame& Frame, const SplitSurf& surf, bool keepAlpha = false);   // keepAlpha: 背景と重ねない（保存用）

    // ---- 表示（表示用の縮小と表示ツール → 裏の組のテクスチャ）----
    struct ViewRequest {
        QRectF src; QSize outPx; int turn = 0;
        VrLook look; int vrGen = 0;
        bool operator==(const ViewRequest& o) const
        { return src == o.src && outPx == o.outPx && turn == o.turn && look == o.look && vrGen == o.vrGen; }
    };
    ViewRequest view_;                    // VideoItem が最後に頼んだもの（setView。空なら全体を組のテクスチャに収める）
    ViewRequest renderedView_;            // 最後に描いたコマが使ったもの（描き直しが要るか）
    HdrOut hdrOut_, sdrOut_;              // setHdrOut の値
    struct ScreenGamma {
        float power = 0;   // 0 = そのまま
        bool  srgb = false;
        bool  operator==(const ScreenGamma& o) const { return power == o.power && srgb == o.srgb; }
    };
    ScreenGamma screenGamma() const;
    ScreenGamma renderedGamma_;           // 最後に描いたコマが使ったもの
    bool   monitorHdr_ = false;           // 窓があるモニターの HDR がオン（updateScreenGamma）
    bool   sourceDirty_ = false;          // 素材の種類・色の範囲を変えて、まだ変換していない
    HdrOut renderedHdrOut_;               // 最後に描いたコマが使ったもの（描き直しが要るか）
    int    turn_ = 0;                     // 向き（setTurn。次のファイルを開くとき PlayerController が入れ直す）
    VrSource vr_;                         // VR・立体の形式（setVr。同上）
    int    vrGen_ = 0;
    void   resetView();                   // 映す範囲は VideoItem が渡し直す（それまでは全体を収める）
    void   redisplaySoon();               // 次の GUI の処理で描き直す（続けて呼ばれても 1 回）
    void   viewSource(dispgpu::ViewArgs& a);   // 引数のうち、画像と色・向き・VR の分（ツールと範囲は別）
    // 見回す形式の範囲と向き（viewSource の後に呼ぶ）。inner = 頼まれた範囲、padX・padY = その外側に余分に描く分（出力の画素）
    void   viewSphere(dispgpu::ViewArgs& a, const QSize& inner, const VrLook& look, int padX = 0, int padY = 0) const;
    QSize  displayCap_;                   // 組のテクスチャの大きさ（窓がある画面 × 余白。頼まれた大きさが超えたら広げる）
    QSize  screenPx_;                     // setScreenPx の値（空 = まだ）
    void   updateDisplayCap(const QSize& atLeast = QSize());
    bool   renderDisplay();               // 処理後 → 裏の組（表示用の縮小と表示ツール）
    bool   redisplayPending_ = false;     // 描き直しを頼んだ（まとめて 1 回）
    void   redisplay();                   // 今のコマを今の映す範囲で描き直す（新しいコマが来ないとき）
    qint64 lastUploadNs_ = 0;             // 最後の upload の時刻（描き直すかどうか）

    // ---- HMD（videoengine_hmd.cpp）----
    HmdFeed hmd_;
    bool   hmdOn_ = false;                // 処理後を毎コマ全部、全画素で作る（HMD は画面と違う所を見る）
    std::unique_lock<std::timed_mutex> hmdWrite_;   // 全解像度の画像を書き換えている間の鍵（持つのは GUI スレッドだけ）
    void   hmdBeginWrite();               // 書き換えを積む前に
    void   hmdPublish();                  // 処理後ができた: 見せて、鍵を放す
    void   hmdShrink();                   // 縮めた画像を作る（HMD と画面の表示が読む）
    void   hmdEndWrite() { if (hmdWrite_.owns_lock()) hmdWrite_.unlock(); }
    struct HmdWriteScope { VideoEngine* e; ~HmdWriteScope() { e->hmdEndWrite(); } };   // 途中で抜けても鍵を放す
    std::unique_lock<std::timed_mutex> hmdHold();   // ほかの所で触るとき（書き換えの途中なら、もう持っている）
    void   hmdRefresh();                  // 画像は同じで、向き・VR の形式だけ変わった
    void   hmdDrop();                     // 画像を放す前に（HMD が読み終えるのを待つ）

    // ---- ヒストグラムと波形モニター（videoengine_scope.cpp。全解像度の処理後から CUDA で集計 → 読み出しの輪（ピン留めメモリ）へ）----
    //   読み出しは組と別の輪に持つ: vsync オフでは表のコマの読み出しが終わる前に次のコマが表に入るので、
    //   表を外れたコマの結果も「読み出しが終わった一番新しいもの」として使えるようにする
    struct HostRead {
        unsigned int* host = nullptr;     // ヒストグラム: R → G → B に bins 段ずつ（1024 段まで入る）/ 波形: 線の画像
        cudaEvent_t   done = nullptr;     // 読み出しが終わった印
        quint64       seq  = 0;           // 通し番号（0 = 空き）
        int           bins = 0;
    };
    static constexpr int kHostReads = 8;  // 表・処理済み（4 組まで）と読み出し待ちが重なっても上書きしない数
    static bool prepareRead(HostRead& r, size_t bytes);
    static const HostRead* newestRead(const HostRead (&reads)[kHostReads], quint64 upTo, quint64 shown);
    // 大きい動画の再生中に両方を出しているときは、1 コマごとに片方ずつ集計する（1 コマに乗る重さを片方ぶんにする）
    enum class ScopeTurn { Both, Hist, Wave };
    ScopeTurn scopeTurn_ = ScopeTurn::Both;   // 最後に積んだもの
    bool    scopeBoth_ = false;           // 前のコマの組に、両方の結果が付いたか
    void    scopesToBack();               // 出しているものを積み、裏の組に通し番号を付ける
    void    resetScopes();
    void    releaseScopes();

    void*   d_hist_ = nullptr;            // 集計先（HistData10 の大きさ。8bit 経路は HistData の先頭 3 × 256 段）
    HostRead histReads_[kHostReads];
    quint64 histSeq_ = 0;
    bool    histogramToBack();
    void    updateHistStats(const unsigned int* bins, int nb);   // 表のコマの統計（histStats）
    std::vector<unsigned int> shownHist_; // 表に出しているヒストグラム（読み出しが終わったコマの写し。枠は使い回されるので写す）
    int     shownHistBins_ = 0;
    quint64 shownHistKey_ = 0;            // その通し番号（0 = 無し）

    unsigned int* d_wave_ = nullptr;      // 線の画像（デバイス。kWaveW × kWaveH の RGBA8。初めて使うときに作る）
    HostRead waveReads_[kHostReads];
    quint64 waveSeq_ = 0, shownWaveKey_ = 0;
    int     waveRendered_ = -1;           // 最後に積んだときの種類（WaveMode。-1 = OFF）
    int     waveSkip_ = 1;                //   と、読んだ帯の間隔（WaveArgs::skip。2 以上なら止まったときに全部読み直す）
    static int waveWanted() { return g_AppSettings.wave_flag ? g_AppSettings.wave_mode : -1; }
    bool    waveformToBack();             // OFF なら裏の組の通し番号を 0 にするだけ

    void queryCudaGPUs();
    void selectDisplayGpu();          // 表示用の GPU（メインのモニターの GPU）と同じ CUDA のデバイスにする（displayLuid_）
    quint64 displayLuid_ = 0;

    // ---- 表示の D3D11 との順番（D3D11FrameSync。PresentHost のもの）----
    D3D11FrameSync* sync_ = nullptr;
    quint64 backFreeAfter_ = 0;       // 裏の組を描画が読み終える描画の値（書く前に CUDA が待つ: renderDisplay。0 = 待たない）
    quint64 drawnWaited_ = 0;         // 変換のストリームがもう待った描画の値（同じ値を重ねて待たない）
    quint64 frontWrote_ = 0;          // 表のコマを engine が書き終えた合図の値（描画が待つ: waitFrontWritten）
    bool    frontWaited_ = false;
    quint64 lastDraw_ = 0;            // 最後に出した描画の値（noteDrawSubmitted。計測は画面に入ったときに読む）
    qint64  drawCpuBeginNs_ = -1;     // その描画を始めた時刻（計測。CSV の rnd_q_ms）
    void    waitDrawn(quint64 v);     // 変換のストリームのこの後の仕事を、描画 v が GPU で終わるまで待たせる
    void    destroyAllSlots();        // 組を全部消す（detachDisplay・破棄）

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
    // 前に出たコマから何コマ進んだか（範囲の終わりから始めへの折り返しを含む。onFrameShown・性能 HUD の Skipped）
    int  frameStepSince(int prevFrameNo, int frameNo) const;
    // engine の処理の GPU の時刻（計測）: renderToBack の始め（CPU）、処理の始め（変換の終わり）と終わり（GPU）。-1 = なし
    struct ProcGpu { qint64 cpuStartNs = -1, gpuStartNs = -1, gpuEndNs = -1;
                     double histGpuMs = -1; };   // ヒストグラムの集計の GPU の時間
    // 表示の CUDA ストリーム（変換・ヒストグラム）の優先度（CUDA_VIEWER_DISPLAY_PRIO=0 で既定）
    int displayPrio_ = 0;
    bool displayPrioInit_ = false;
    int displayStreamPriority();
    // 変換のストリームの CPU コールバックの時刻（計測）: readyNs = データが揃った、expandNs = 解凍が終わった、
    //   convNs = 変換が終わった（= 処理の始め）。処理（処理パス・ヒストグラム・表示）の終わりは CPU のコールバックにせず
    //   （コールバックはストリームを止める）、変換の終わりと処理の終わりの CUDA のイベントの間隔を convNs に足して出す（procEv）。
    //   procCpuNs = renderToBack の始め（CPU）。histEv = ヒストグラムの集計の前後（CSV を取っているときだけ記録）
    struct HostStamp { std::atomic<quint64> seq{0}; std::atomic<qint64> readyNs{-1}, expandNs{-1}, convNs{-1};
                       qint64 procCpuNs = -1; cudaEvent_t procEv[2] = {}; bool procTimed = false;
                       cudaEvent_t histEv[2] = {}; bool histTimed = false; };
    static constexpr int kHostStamps = 64;
    HostStamp hostStamps_[kHostStamps];
    quint64 uploadSeq_ = 0, curUploadSeq_ = 0;
    ProcGpu takeProcGpu(quint64 upSeq);
    void waitScreenshotSaved();

    bool initialize_completed_flag = false;

    // スポイト（フレームごとの非同期コピー）
    int          pickX_ = -1, pickY_ = -1;      // 要求中の位置（-1 = 停止）
    bool         pickPending_ = false;          // コピーを積んで結果待ち
    int          pickReqX_ = 0, pickReqY_ = 0, pickReqFrame_ = 0;
    unsigned char* h_pick_ = nullptr;           // ピン留めしたホストメモリ（補正後 RGBA・補正前 RGBA で 16 バイト。8bit 経路は前 8 バイトだけ使う。続く 8 バイトは場面ごとの明るさ）
    bool         pickReqRgba16_ = false;          // 要求したときの経路（結果の読み方）
    cudaEvent_t  pickEvent_ = nullptr;
    bool  pickReqHdr_ = false;            // 読んだ画素が RGBA16F（SDR の値に直して返す）
    float pickReqPeak_[2] = {1, 1};       // そのときの最大の明るさ（処理後・処理前）
    bool  pickReqScene_ = false;          //   場面ごとの明るさなら h_pick_ に入っている
    bool  pickReqGrade_ = false;          // 処理後の画素は補正前（読んだ後に補正をかける）
    QVariantMap  pickResult_;
    void pickCollect();                         // 終わったコピーの結果を受け取る（待たない）
    void pickIssue(int frameNo);                // この描画フレームの画素のコピーを積む

    // ヒストグラムの統計（表のコマのもの）
    bool   hist_valid_ = false;
    bool   histRendered_ = false;   // 最後に描いたコマでヒストグラムを集計したか（一時停止中に ON にしたら描き直す）
    // 一時停止中の再描画が要るか: 別のコマ・処理の設定や係数の変更・画像保存の要求・ヒストグラムの ON/OFF
    bool   rerenderNeeded(const VideoFrame& Frame) const;

    // ---- CUDA ----
    CUDA_ImageProcess* CUDA_IMG_Proc = nullptr;
    cudaStream_t interop_stream = nullptr;
    cudaEvent_t encode_ready_event = nullptr;   // 処理後ができた印（エンコーダのストリームが待つ）
    cudaEvent_t screenshot_event = nullptr;  // 画像保存のコピーが終わった印（保存のストリームが待つ）

    // in-flight クランプ（2）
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
    // 処理経路: false = 8bit（RGBA8）、true = 10bit（RGBA16）。全解像度の入力・処理後がこの形式
    bool rgba16_ = false;
    bool wantsRgba16(const VideoFrame& Frame) const;   // この素材は 10bit 経路で処理するか
    // HDR 素材（PQ / HLG。rgba16_ も true）: 入力も処理後も RGBA16F（リニア）。表示（SDR に圧縮するか HDR のまま: hdrOut）・
    //   ヒストグラム・スポイト・HDR のままの書き出しは処理後から直接作る。画像保存と SDR での書き出しだけは、
    //   SDR に圧縮した RGBA16 の画像（frames_.sdr()）を作って渡す（docs/PLAN_HDR.md）
    bool hdr_ = false;
    bool sdrReady_ = false;                             // SDR の画像に今のコマが入っている
    cudaEvent_t sdrEvent_ = nullptr;                    // SDR の画像を最後に読み終えた印（trimSdr）
    QString sdrShortage_;                               // VRAM が足りずに SDR の画像を作らなかった説明
    void markSdrUsed();                                 // SDR の画像を読む仕事を積んだ後に呼ぶ
    void trimSdr();                                     // もう使わない SDR の画像を放す（待たない）
    // 保存・SDR の書き出しが読む画像（ensureSdr の後で）
    const FrameStore::Plane& sdrPlane() const { return hdr_ ? frames_.sdr() : procPlane(); }
    // 補正（画像補正・色補正・トーンカーブ）のかけ方。SDR / HDR 共通（docs/IMG_PROCESS_CORE.md 5.6）
    //   再生・一時停止・書き出しとも、変換しながらかけて処理後を作り（uploadGraded_）、補正前（入力）は画面に出すのに要る所だけ一緒に書く（area_）。
    //     一時停止中の描き直しは、変換から（補正前も全部書いて）やり直す（止まっている間、コマの YUV は残っている）
    //     書き出しでは補正前を書かない。書き出しの変換は処理後を読むだけ
    //   ぼかし・輪郭・平均化と一緒のとき、変換と一緒にかけられないコマ（CPU デコード）は、入力 → 処理後の処理パスでかける
    //   gradeLazy_: HDR 素材で CUDA_VIEWER_PROC=fast のときの表示だけ。処理後を作らず、読んだ分だけかける（比べる用）
    bool inValid_ = false;                              // 入力に今のコマの補正前が全部入っている
    bool keepAllInput_ = false;                         // 次の upload は補正前も全部書く（一時停止中の描き直し）
    bool uploadGraded_ = false;                         // 今の upload が、変換と一緒に処理後まで書いた
    WriteArea area_;                                    // 今のコマで書いた所（inValid_ でないとき）
    int  areaCompareDir_ = -1;                          // 比較表示のために補正前を書いたときの向きと境目（-1 = 書いていない）
    float areaComparePos_ = 0;
    WriteArea writeArea();                              // 今の表示ツールに要る所（areaCompare* も決める）
    bool gradesOnUpload();                              // 今のコマを変換しながら補正するか（するなら gradeArgs_ / colorArgs_ を作る）
    bool wantsInput() const;                            // 補正前を読む機能（比較・スポイト・タイル境界）が ON か
    procgpu::ColorArgs colorArgs_ = {};                 // SDR 素材の補正の値（curve はデバイスの表）
    bool gradeLazy_ = false;
    HdrGradeArgs gradeArgs_ = {};                       // そのときカーネルへ渡す値（curve はデバイスの表）
    const HdrGradeArgs* grade() const { return gradeLazy_ ? &gradeArgs_ : nullptr; }
    // 処理後の最大の明るさ ÷ 203 nit（補正で変わる。素材の最大と補正の値が変わったときだけ計算し直す）
    float hdrProcPeak();
    HdrGradeArgs peakKey_ = {};
    quint64 peakCurve_ = 0;
    float peakSrc_ = 0, peakProc_ = 1;
    bool wantsHdr(const VideoFrame& Frame) const;
    bool canBeHdr(const VideoFrame& Frame) const;
    bool wantsLog(const VideoFrame& Frame) const;       // Log として読むか（LUT の結果が SDR なら RGBA16、ほかは hdr_ の経路）
    bool logArgs(LogArgs& a);                           // カーネルへ渡す値（LUT も送る）。使えなければ false
    bool log_ = false;
    std::shared_ptr<const CubeLut> logLut_;
    bool canBeHdr_ = false;
    float hdrPeak() const;                              // 素材の最大の明るさ ÷ 203 nit
    // 場面ごとの明るさ（AppSettings::hdr_peak_scene。hdr_peak.h）: 圧縮の基準を毎コマ測る。false なら上の 2 つ（動画全体の最大）
    const float* scenePeaks();                          // 今のコマの値（デバイス）。使わない・測れないなら null
    void planScenePeak(int frameNo);
    bool peakDue_ = false, peakOk_ = false;             // まだ測っていない・前の計測がうまくいった
    int  peakFrame_ = -1;                               // 最後に測ったコマ（-1 = 無し）
    HdrPeakStep peakStep_ = {};
    HdrPeakMap  peakMap_ = {};                          // 変換が集めた、測る点の値
    bool peakMapped_ = false;                           // それが今のコマのもの
    HdrGradeArgs sceneKey_ = {};                        // そのときの補正
    quint64 sceneCurve_ = 0;
    bool scenePass_ = false;
    bool renderedPeakScene_ = false;                    // 最後に描いたコマの設定
    HdrLook renderedLook_;                              //   同上
    bool encodingKeepsHdr() const { return save_encoder && save_encoder->hdrOut; }   // HDR のまま書き出している（SDR の画像は要らない）
    bool ensureSdr();                                   // HDR 素材なら処理後から SDR の画像を作る（作ってあれば何もしない）。SDR 素材は何もせず true
    YuvCoef yuvCoef() const;                            // 変換の色の行列とレンジ（素材と今の経路から）
    int FrameNo = 0;
    bool frame_valid_ = false;
    quint64 frame_serial_ = 0;
    const DecodeInfo& VideoInfo = DecodeInfoManager::getInstance().getSettings();

    QElapsedTimer fpsTimer;
    int fpsCount = 0;
    PerfMeter perf_;             // 性能 HUD（OFF の間は何もしない）

    // ---- 表示の計測（syncFront / recordShownFrame / onFrameShown）。時刻はすべて mono_now_ns ----
    struct ShownFrame {
        quint64 serial   = 0;    // frame_serial_（0 = なし）
        int     frameNo  = -1;
        quint32 decodeSeq = 0;   // VideoFrame::decode_seq（飛ばしたコマを数える）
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
        quint32 steadySession = 0;   // 描いたときの安定した再生の区切り（steadySession_。0 = 安定した再生の外で描いた）
        // upload の内訳（計測。ms、-1 = なし）: 2 つ前のコマの GPU 待ち・入力テクスチャの map・renderToBack・全体
        double  upWaitMs = -1, upMapMs = -1, upFboMs = -1, upTotalMs = -1;
    };

    // ---- 組（Slot）の輪（videoengine_ring.cpp。この見出しのコメントは先頭の説明）----
    struct Slot {
        bool   valid = false;                      // 表: 出すコマがある
        DisplayTexture tex;                        // 表示の大きさのテクスチャ（D3D11 の RGBA16F、上の行が 0 行目。CUDA が
                                                   //   surface で書く）。大きさ tex.size は作ったときの displayCap_
        QSize  used;                               // 書いた範囲（左上から）
        QRectF view;                               // そこに映した範囲（向きを直した画像の画素）
        int    turn = 0;                           // 描いたときの向き
        VrShown vr;                                // 描いたときの VR・立体の状態
        float  hdrWhite = 0;                       // HDR 用の値で描いたときの UI の白（nit）。0 = SDR
        quint64 waveSeq = 0;                       // 同じく波形モニター（waveReads_）
        quint64 histSeq = 0;                       // このコマのヒストグラム（histReads_ の通し番号。0 = 無し）
        quint64 key = 0;                           // 書いた通し番号（commitBack。描き直しも別の番号）
        ShownFrame shown;                          // このコマ（表示の計測）
    };
    quint64 commitSeq_ = 0;
    struct ReadyFrame {                            // 処理済みで、まだ表に入っていないコマ
        Slot    slot;
        quint64 wrote = 0;                         // このコマを engine が書き終えた合図の値（D3D11FrameSync の wrote）
        qint64  releaseAtNs = 0;                   // 出してよい時刻（0 = すぐ）
        quint64 releaseAtGen = 0;                  // 表に入れてよい sync の回数（0 = 数えない）
        bool    heldNotReady = false;              // GPU の処理が終わっておらず見送った sync があった
    };
    struct SpareSlot {                             // 空いている組
        Slot    slot;
        quint64 freeAfter = 0;                     // この描画の値が終われば描画は読み終えている（表から外した sync の
                                                   //   直前の描画。0 = 描画は読んでいない）
    };
    Slot front_;                                   // 表（書くのは syncFront だけ）
    std::deque<ReadyFrame> ready_;                 // 処理済み（出す順）
    std::vector<SpareSlot> spare_;                 // 空き
    int    ringSize_ = 2;                          // 組の数（decideRingSize）
    int    slotsMade_ = 0;                         // 今ある組の数（表・処理済み・裏・空きの合計）
    Slot   back_;                                  // 裏（書く組。tex.valid() でなければ無し）
    qint64 nextReleaseNs_ = 0;         // 次に描くコマの出してよい時刻（setNextRelease）
    quint64 nextReleaseGen_ = 0;       // 同・sync の回数（setNextReleaseGen）
    qint64 nextDueNs_ = 0;             // 同・理想の時刻（setNextDue）
    // 輪の操作（videoengine_ring.cpp。GUI スレッド。syncFront だけは描画の sync）
    Slot   takeBack();                             // 裏の組を外して返す（裏は空になる）
    void   putBack(const Slot& s, quint64 freeAfter);   // 組を裏にする（freeAfter: 書く前に待つ描画の値。0 = 待たない）
    bool   createSlot(Slot& s, const QSize& texSize);   // テクスチャを表示の D3D11 のデバイスに作って CUDA に取り込む
    void   requestSlots(int n);                    // 組を n 個作って裏か空きに入れる（表示の大きさなので軽い）
    void   takeSpareToBack();                       // 空きの組を裏にする（acquireBack）
    void   destroySlot(Slot& s);                   // 組を消す（CUDA の仕事を終えてから。描画が読んでいても D3D11 が実体を残す）
    bool   acquireBack();                          // 書く組を用意する（裏 → 空き → 新しく作る → 一番古い処理済みを上書き）
    void   commitBack(const ShownFrame& shown, qint64 releaseAtNs, quint64 releaseAtGen);   // 書き終えた裏を処理済みへ
    void   dropAllReady();                         // 処理済みのコマを出さずに空きへ（reset）
    void   rebuildRing();                          // ファイルを開いた: 組の数を決めてそろえる
    int    decideRingSize(qint64 bytesPerSlot, qint64 madeBytes) const;   // 表示用 GPU の空きメモリから（2〜4）
    bool   ringDecided_ = false;                   // 今のファイルの組の数を決めた（reset で false）
    bool   ringCompleteSent_ = false;              // ringCompleted を出した（組の数を決め直すと false）
    // ファイルの後始末（releaseFileResources）
    bool   releasing_ = false;
    qint64 releaseStartNs_ = 0;
    int    releaseRenders_ = 0;                    // 後始末の間に画面に入った描画の回数（ログ用）
    Slot   releasedFront_;                         // 後始末で表から外した組（syncFront が外し、continueRelease が消す）
    bool   forceInputReinit_ = false;              // 次の upload で入力テクスチャなどを作り直す
    void   continueRelease();
    qint64 releaseFreedBytes_ = 0;                 // 後始末で消した量（ログ用）
    double releaseDeleteMs_ = 0;                   //   それを消すのにかかった時間（ログ用）
    void   noteRingProgress();                     // そろったら ringCompleted を 1 回出す
    std::atomic<qint64> lastSyncNs_{0};
    qint64 lastTickRecvNs_ = 0;
    qint64 lastTickPostNs_ = 0;
    std::atomic<bool> frontReset_{false};   // reset で表を消す（次の sync で）
    std::atomic<quint64> syncGen_{0};     // vblank の拍の回数（onVblankTick）
    std::atomic<int> plannedEvery_{1};    // 表示の間隔の予定（vblank の数。setPlannedPresentInterval）
    std::atomic<int> notReadyHolds_{0};   // 裏のコマの GPU の処理が終わっておらず入れ替えなかった sync の数（CSV の not_ready）
    QTimer* releaseTimer_ = nullptr;   // 出してよい時刻の 1/4 周期後に、まだ裏に残っていれば kickPresent（拍が止まったときの保険）
    bool   heartbeat_ = false;         // 拍の最中（setHeartbeat）
    bool   inKick_ = false;            // kickPresent が送った UpdateRequest（止めない）
    bool   deferredUpdate_ = false;    // 拍の間に止めた UI の更新がある（holdUiRender・eventFilter）
    bool   lookMoved_ = false;         // 見る向きが変わり、まだ描いていない（requestLookDraw）
    bool   presentInFlight_ = false;   // Present した絵がまだ画面に入っていない（待ち行列は 1 枚）
    int    ticksSinceFrame_ = 0;       // 最後に新しいコマを表に入れてから何 vblank 経ったか
    int    vblanksToNextFrame() const; // 次のコマを描く vblank まで（0 = 今か、分からない）
    int    kicks_ = 0;
    HmdPace hmdPace_;                  // コマを作る拍をどちらに合わせるか（chooseHmdClock）
    bool   uploadFirst_ = false;       // uploadBeforeDraw を出している間（描画を待たずに次のコマを積む）
    bool   awaitingPresent_ = false;   // この vblank の拍で描画を頼み、まだ Present していない（vblankDrawIssued を待たせている）
    qint64 drawKickNs_ = 0;            // 拍で描画を頼んだ時刻（onVblankTick → kickPresent。frameCycleMs の起点）
    qint64 drawReleaseOffNs_ = -1;     // 最後に描いた拍で、描画を頼んでから次のコマを積んでよくなるまで（releaseAfterDraw。frameCycleMs）
    void   releaseAfterDraw();         // この拍の描画の後: 次のコマを積んでよい（vblankDrawIssued）
    int    ticksSinceDraw_ = 0;        // 最後に描画を頼んでから何 vblank 経ったか（UI だけの更新をまとめる。onVblankTick）
    double diagTargetFps_ = 0, diagCapFps_ = 0;
    bool   diagOver_ = false;
    double uploadCpuEmaMs_ = 2.0;
    RecentSamples<32> readyLat_;      // upload → GPU の処理の終わり（readyLatencyMs）
    RecentSamples<32> gpuWork_;       // 1 コマの GPU の仕事（gpuWorkMs）
    RecentSamples<64> renderGpu_;     // 1 回の描画の GPU の時間（renderGpuMs）
    RecentSamples<64> readySpan_;     // 処理に要る時間（readySpanMs）
    RecentSamples<64> frameCycle_;    // 1 コマに要る時間（frameCycleMs）
    quint32 cycleEpoch_ = 0;          // 測り直した回数（restartFrameCycle。その前に upload したコマは数えない）
    quint32 workEpoch_ = 0;           // 1 コマの仕事が変わった回数（restartWorkMeasure。その前に upload したコマは数えない）
    // 表示の実績（自前の表示のときだけ。onPresentShown）
    PresentTimeline* timeline_ = nullptr;
    unsigned shownPresentId_ = 0;      // onPresentShown で受けた present の番号（recordShownFrame が onFrameShown へ渡す）
    int      lateFrames_ = 0;          // 表示側で vblank に遅れたと分かったコマのうち、まだ取りこぼしとして数えていない数
    // GUI スレッドが止まった所の計測（CSV）。前のコマが出てからこのコマが出るまで
    double upWaitMs_ = -1, upMapMs_ = -1;   // 今の upload の分（renderToBack が rendered_ に移す）
    double kickMaxMs_ = 0, kickSumMs_ = 0;  // kickPresent の sync で止まった時間
    double swapToGuiMaxMs_ = 0;             // swap の通知が GUI スレッドに届くまで
    qint64     prevTickNs_ = 0;         // 前に出たフレームの刻み（刻みの間隔）
    qint64     prevVblankIdx_ = -1;     // 前に出たフレームが乗った vblank の番号（DWM。時刻から数える）
    qint64     prevVblankNs_  = 0;      // 前に出たフレームの swap の後の最初の vblank の時刻
    mutable int    loggedGridSrc_ = -2;   // ログに出した格子の出どころ・周期（logGridChange）
    mutable double loggedGridPer_ = 0;
    void logGridChange(int src, double perNs) const;
    mutable int lastGridSrc_ = -1;      // vblankGrid の出どころ（2 = 自分で刻む拍（VRR の間・HMD に合わせている間）、1 = ウィンドウのモニター、0 = DWM、-1 = なし。CSV の vb_src）
    QQuickWindow* presentWindow_ = nullptr;
    // swap の回数と時間（CSV の swaps / swap_ms / swap_max_ms。前に出たコマから今のコマが出るまで）
    std::atomic<qint64> afterRenderNs_{0};   // 描画が書く
    int        swapsSincePresent_ = 0;
    double     swapMaxMsSince_ = -1;
    qint64     pendingUploadNs_ = -1;   // upload の先頭の時刻（renderToBack が rendered_ に移す）
    ShownFrame rendered_;               // 最後に処理したフレーム
    ShownFrame presented_;              // 最後に画面に出たフレーム
    qint64     lastPresentNs_ = -1;     // 前に出た時刻（-1 = 起点なし）
    int        lastPresentFrame_ = -1;
    quint32    lastPresentSeq_ = 0;         // 前に画面に出たコマの decode_seq
    // 安定した順方向の再生が始まるたびに増やす（setSteadyPlayback）。飛ばしたコマ（Skipped）を数えるのは、前に出たコマと今のコマが
    //   同じ区切りの中で描かれたときだけ（逆再生・一時停止・シークの間に描いたコマが、再開した後に画面に出ても比べない）
    quint32    steadySession_ = 0;
    quint32    lastPresentSession_ = 0;   // 前に画面に出たコマの steadySession
    int        overwrittenSince_ = 0;   // 前に出てから、出る前に上書きした枚数
    bool       steady_ = false;
    std::unique_ptr<QFile>       presentLogFile_;
    std::unique_ptr<QTextStream> presentLog_;     // file より後に宣言（先に壊して flush する）
    bool       presentLogTried_ = false;
    int        presentLogLines_ = 0;

    // ---- ヒストグラムの統計（表のコマ。QML の histStats）----
    HistStats  h_hist_stats{};
    std::vector<int> hist_labels_;
    int num_bins = 256;            // 表のコマの段数（8bit 経路 256、10bit 経路 1024 = HIST10_BINS）

    // ---- 画像保存（videoengine_screenshot.cpp）----
    //   写し先・圧縮の作業領域は保存のたびに、VRAM の空きがいちばん多い GPU に作って、終わったら放す（常駐させない）
    std::atomic<bool> screenshotSaving{false};
};

#endif // VIDEOENGINE_H
