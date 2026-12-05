#pragma once
// 1 コマ 1 行の記録。GPU の時間は数コマ後に届くので、行は覚えておいて終わりにまとめて書く
//   CSV の列は README.md の「CSV の列」

#include <QString>
#include <QVector>

struct FrameRow
{
    double t_ms = 0;            // コマを始めた時刻（steady_clock の ms。本体の CSV と同じ時計）
    qint64 frame = 0;
    int    slot = 0;
    double cuda_cpu_ms = -1;    // CUDA の仕事を出す CPU 時間（map では map / unmap の待ちを含む）
    double gen_gpu_ms = -1;     // 元画像を描く GPU 時間
    double down_gpu_ms = -1;    // 縮小して書く GPU 時間
    double render_cpu_ms = -1;  // Qt Quick の 1 コマの CPU 時間（polish 〜 endFrame）
    double render_gpu_ms = -1;  // D3D11 の GPU 時間（フェンスの待ちの後〜 canvas の写しまで）
    double present_cpu_ms = -1; // canvas → バックバッファの写しと Present の CPU 時間
    double frame_cpu_ms = -1;   // 待機ハンドルで起きてから Present を返すまで
    double interval_ms = -1;    // 前のコマを始めてからの間隔
    int    shown_dv = -1;       // 表示の統計: 前の記録から進んだ vblank の数（-1 = 新しく出たものが無い）
    int    shown_dp = -1;       //             前の記録から進んだ present の数
    int    missed = 0;          // shown_dv - shown_dp のうち、直前に少なく読めた分と相殺しきれない分（> 0 = コマ落ち）
};

class FrameLog
{
public:
    void reserve(int n) { rows_.reserve(n); }
    FrameRow& add(const FrameRow& r) { rows_.push_back(r); return rows_.last(); }
    FrameRow* find(qint64 frame);   // まだ覚えている行（GPU の時間を後から入れる）

    // CSV を書き、まとめ（*_summary.txt と標準出力）を作る。warmupMs = 最初のこの時間はまとめに入れない
    QString finish(const QString& csvPath, const QString& header, double warmupMs) const;

private:
    QVector<FrameRow> rows_;
};
