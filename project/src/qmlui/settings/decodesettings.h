#ifndef DECODESETTINGS_H
#define DECODESETTINGS_H

#include <QObject>
#include <QString>
#include <QVariantList>
#include <map>
#include "cuda_kernels/chroma_format.h"

// デコード設定（ファイル → デコード設定…。docs/DECODE_CORE.md 8）
//   GPU ごとの重み（0..10）と転送の圧縮を編集し、apply() で g_GPUInfo / g_AppSettings へ反映する。
//   反映は次に開いたとき（apply(true) は今のファイルを開き直す）
class DecodeSettings : public QObject
{
    Q_OBJECT
    // [{id, name, sm, weight, minWeight, canDecode, primary, dec, tiles}]（tiles = 今のファイルで受け持つ本数の見込み、-1 = なし。
    //   minWeight = 重みの下限: 表示用 GPU は 1、ほかは 0）
    Q_PROPERTY(QVariantList gpus     READ gpus     NOTIFY changed)
    Q_PROPERTY(int     fileTiles READ fileTiles NOTIFY changed)   // 0 = GPU デコードのタイル動画を開いていない
    Q_PROPERTY(bool    dirty     READ dirty     NOTIFY changed)
    // 編集中の重みで 2 枚以上の GPU を使うか（1 枚なら転送が無いので圧縮の設定は使わない）
    Q_PROPERTY(bool    multiGpu  READ multiGpu  NOTIFY changed)
    // 重みを変えられるか（GPU が 1 基なら不可）と、不可のときの理由。1 タイルの動画を開いていても変えられる
    //   （その動画は表示用 GPU だけでデコードし、重みは次に開くタイル分割の動画から効く）
    Q_PROPERTY(bool    weightsEnabled READ weightsEnabled NOTIFY changed)
    Q_PROPERTY(QString weightsNote    READ weightsNote    NOTIFY changed)
    // 転送の圧縮: "none" / "cascaded" / "bitcomp" / "ans"、差分
    Q_PROPERTY(QString xferCodec READ xferCodec NOTIFY changed)
    Q_PROPERTY(bool    xferDelta READ xferDelta NOTIFY changed)
    Q_PROPERTY(QVariantList xferCodecOptions READ xferCodecOptions CONSTANT)
    // 連番画像のフレームレート（"24"・"24000/1001" など）と選択肢、今のファイルが連番か
    Q_PROPERTY(QString seqFps READ seqFps NOTIFY changed)
    Q_PROPERTY(QVariantList seqFpsOptions READ seqFpsOptions CONSTANT)
    Q_PROPERTY(bool    fileSeq READ fileSeq NOTIFY changed)
    Q_PROPERTY(bool    seqFpsEnabled READ seqFpsEnabled NOTIFY changed)   // 連番か、何も開いていないときだけ選べる
    // 連番の作業スレッド: 指定するか（false = 自動）、P コア・E コアの本数（P / E に分かれていない CPU は P が全体）、
    //   自動のときの本数、P / E の欄の上限（その種類のコアのスレッド数）、CPU の P / E（cpu_cores.h）
    Q_PROPERTY(bool    seqThreadsManual READ seqThreadsManual NOTIFY changed)
    Q_PROPERTY(int     seqThreadsP      READ seqThreadsP      NOTIFY changed)
    Q_PROPERTY(int     seqThreadsE      READ seqThreadsE      NOTIFY changed)
    Q_PROPERTY(int     seqThreadsAuto   READ seqThreadsAuto   CONSTANT)
    Q_PROPERTY(int     seqThreadsMaxP   READ seqThreadsMaxP   CONSTANT)
    Q_PROPERTY(int     seqThreadsMaxE   READ seqThreadsMaxE   CONSTANT)
    Q_PROPERTY(bool    cpuHybrid        READ cpuHybrid        CONSTANT)
    Q_PROPERTY(int     cpuPCount        READ cpuPCount        CONSTANT)
    Q_PROPERTY(int     cpuECount        READ cpuECount        CONSTANT)

public:
    explicit DecodeSettings(QObject* parent = nullptr);

    QVariantList gpus() const;
    int     fileTiles() const { return fileTiles_; }
    bool    dirty() const;
    bool    multiGpu() const;
    bool    weightsEnabled() const { return weightsNote().isEmpty(); }
    QString weightsNote() const;
    QString xferCodec() const { return xferCodec_; }
    bool    xferDelta() const { return xferDelta_; }
    QVariantList xferCodecOptions() const { return xferCodecOptionList(); }
    static QVariantList xferCodecOptionList();   // [{text, value}]。エンコード設定と共用
    QString seqFps() const { return seqFps_; }
    static QVariantList seqFpsOptions();
    bool    fileSeq() const { return fileSeq_; }
    bool    seqFpsEnabled() const { return fileSeq_ || !fileOpen_; }
    bool    seqThreadsManual() const { return seqManual_; }
    int     seqThreadsP() const { return seqP_; }
    int     seqThreadsE() const { return seqE_; }
    int     seqThreadsAuto() const;
    int     seqThreadsMaxP() const;
    int     seqThreadsMaxE() const;
    bool    cpuHybrid() const;
    int     cpuPCount() const;
    int     cpuECount() const;

    // 開くたびに現在の設定から作り直す。tiles / codec は今のファイル（GPU デコードでなければ 0 / ""）、seq = 今のファイルが連番
    void open(int tiles, const QString& codec, ChromaFmt chroma, bool seq, bool fileOpen);

    Q_INVOKABLE void setWeight(int deviceId, int weight);
    Q_INVOKABLE void setXferCodec(const QString& v);
    Q_INVOKABLE void setXferDelta(bool on);
    Q_INVOKABLE void setSeqFps(const QString& v);
    Q_INVOKABLE void setSeqThreadsManual(bool on);   // 指定にしたとき本数が無ければ自動の本数を P / E に分けて入れる
    Q_INVOKABLE void setSeqThreadsP(int n);
    Q_INVOKABLE void setSeqThreadsE(int n);
    Q_INVOKABLE void apply(bool reopen);   // OK（reopen = 今のファイルを開き直して反映）
    Q_INVOKABLE void cancel();             // キャンセル / Esc

signals:
    void changed();
    void opened();
    void closed();
    void reopenRequested();   // apply(true)。PlayerController が今の位置から開き直す

private:
    std::map<int, int> weights_;   // deviceID → 編集中の重み
    int     fileTiles_ = 0;
    QString xferCodec_ = "none";
    bool    xferDelta_ = true;
    ChromaFmt fileChroma_ = CHROMA_420;   // 今のファイルのタイルの色差（4:2:2 は対応する GPU だけに割り振る）
    QString fileCodec_;            // 今のファイルのコーデック（重みの保存先キー）
    QString seqFps_ = "24";
    bool    fileSeq_ = false;
    bool    seqManual_ = false;
    int     seqP_ = 0;
    int     seqE_ = 0;
    bool    fileOpen_ = false;
};

#endif // DECODESETTINGS_H
