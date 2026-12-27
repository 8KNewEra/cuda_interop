#ifndef PERFMETER_H
#define PERFMETER_H

// ==============================================================
// PerfMeter（性能 HUD の計測。HUD が ON のときだけ動く。OFF の間は各フックが即 return する）
//   段: decode / convert（CUDA イベント）/ process（CUDA イベント）/
//   display（表示用の縮小と表示ツール。CUDA イベント）/ histogram・waveform（CUDA イベント）/ upload（CPU）/
//   compress・transfer・expand（マルチ GPU）、受け取り間隔・表示間隔・upload→表示・飛ばしたコマ（画面に出たコマ）。
//   GPU の結果は後から届くのでリングで受ける。take() までの区間の平均と最大を返す
// ==============================================================

#include <QElapsedTimer>
#include <QVariantMap>
#include <cuda_runtime.h>
#include <vector>

class PerfMeter
{
public:
    void setEnabled(bool on);
    bool enabled() const { return on_; }

    // ---- VideoEngine から ----
    void frameBegin();                                              // upload の先頭
    void convertBegin(cudaStream_t s);                              // 変換カーネルの前後
    void convertEnd(cudaStream_t s);
    void filterCudaBegin(cudaStream_t s);                           // 処理パスの前後
    void filterCudaEnd(cudaStream_t s);
    void displayCudaBegin(cudaStream_t s);                          // 表示用の縮小と表示ツールの前後
    void displayCudaEnd(cudaStream_t s);
    void histCudaBegin(cudaStream_t s);                             // ヒストグラムの集計の前後
    void histCudaEnd(cudaStream_t s);
    void waveCudaBegin(cudaStream_t s);                             // 波形モニターの集計の前後
    void waveCudaEnd(cudaStream_t s);
    void frameEnd();                                                // upload の最後
    void destroy();                                                 // 破棄（CUDA のイベント）

    // ---- PlayerController から ----
    void addDecode(double ms);
    // マルチ GPU デコードの転送（別 GPU → メインメモリの時間 ms と速度 GB/s。nvgpudecode::transfer_remote）
    void addTransfer(double ms, double gbps);
    // 圧縮転送（nvCOMP）の圧縮率と、別 GPU での圧縮・表示用 GPU での取り込みと展開の時間（ms）
    void addTransferCodec(double ratio, double compressMs, double expandMs);
    // 展開の内訳（取り込み / nvCOMP の展開 / 差分を戻して書く。ms、-1 = 無し）
    void addExpandParts(double fetchMs, double decompMs, double invMs);
    // デコード（待ち）の内訳（nvgpudecode::decode_breakdown。[{key, label, ms}]）
    void addDecodeBreakdown(const QVariantList& parts);
    // ---- VideoEngine::onFrameShown から（画面に出たコマ）----
    //   intervalMs: 前に出てからの間隔（< 0 = 起点なし）、latencyMs: upload → 表示、
    //   skipped: その間にデコードしたのに出さなかった枚数、srcGap: 素材に元から無い枚数（pts の抜け）、overwritten: その間に出ないまま上書きした枚数
    void addPresent(double intervalMs, double latencyMs, int skipped, int srcGap, int overwritten);
    // 間隔の起点を捨てる（一時停止・シークの明け。受け取り間隔も）
    void resetTiming() { haveLast_ = false; }
    // 前回からの集計（平均・最大）とフレーム間隔の列。呼ぶと区間をリセットする
    QVariantMap take();

private:
    struct Acc {
        double sum = 0, max = 0;
        int    n = 0;
        void add(double v) { sum += v; if (v > max) max = v; ++n; }
        void clear() { sum = 0; max = 0; n = 0; }
        QVariantMap toMap() const;
    };

    static constexpr int kRing = 4;   // GPU の結果待ちを何フレームぶん持つか
    struct Slot {
        bool        used     = false;   // 発行済みで結果待ち
        bool        cuda     = false;   // 変換を測った（ev[0]・ev[1]）
        bool        cudaFilter = false; // 処理パス（CUDA 版）を測った（ev[2]・ev[3]）
        bool        cudaDisplay = false;// 表示用の縮小と表示ツールを測った（ev[4]・ev[5]）
        bool        cudaHist = false;   // ヒストグラムを測った（ev[6]・ev[7]）
        bool        cudaWave = false;   // 波形モニターを測った（ev[8]・ev[9]）
        cudaEvent_t ev[10]   = {};
    };

    bool on_ = false;
    bool created_ = false;
    Slot slots_[kRing];
    int  cur_ = -1;                   // このフレームの slot（-1 = 計測しない）
    int  next_ = 0;

    QElapsedTimer frameCpu_;          // upload の CPU 時間
    QElapsedTimer interval_;          // フレーム間隔
    bool haveLast_ = false;

    Acc decode_, convert_, filter_, display_, hist_, wave_, cpu_, interval_ms_, transfer_, transferGbps_, ratio_, compress_, expand_, fetch_, decomp_, inv_;
    std::vector<float> intervals_;    // take() までのフレーム間隔（ms）
    Acc present_, latency_;           // 表示間隔、upload → 表示
    std::vector<float> presentIntervals_;   // take() までの表示間隔（ms。推移とばらつき用）
    int frameSkips_ = 0, srcGaps_ = 0, overwritten_ = 0;  // take() までの飛ばした枚数・素材の抜け・未表示の上書き
    struct Part { QString key, label; Acc acc; };
    std::vector<Part> parts_;         // デコード（待ち）の内訳（来た順）

    void create();
    void collect();   // 届いた結果を集計する
};

#endif // PERFMETER_H
