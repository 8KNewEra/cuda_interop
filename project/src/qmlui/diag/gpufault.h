#ifndef GPUFAULT_H
#define GPUFAULT_H

// ==============================================================
// GpuFault（回復できない GPU のエラーを見つける）
//   責任: CUDA のコンテキストが壊れるエラー（illegal memory access など。以降の CUDA の呼び出しが全部同じエラーを返す）を、
//         GPU ごとに 1 つずつ持つ印（終わったイベント）を問い合わせて見つける。見つけたら呼ぶ側が再生を止めて再起動を促す。
//   壊れたコンテキストはプロセスを終えるまで戻らない（ファイルを開き直しても cuvid が INVALID_DEVICE などで失敗し続ける）。
//   どこで起きたかは各所の [CUDA] のログに出る。ここは「起きたこと」を 1 回だけ確実に拾う口
//
//   印は、その GPU のプライマリコンテキストが動き出してから作る（ドライバ API で状態だけ見る）。
//   こちらが先にコンテキストを作ると、FFmpeg の primary_ctx（フラグを決めて作る）が "incompatible flags" で失敗し、
//   デコード・エンコードの経路が変わる（nvgpudecode / save_encode）
//   使い方: check() を GUI スレッドから定期的に（今の GPU の選択は戻す）
// ==============================================================

#include <QString>
#include <cuda_runtime.h>
#include <vector>

class GpuFault
{
public:
    GpuFault() = default;
    ~GpuFault();
    GpuFault(const GpuFault&) = delete;
    GpuFault& operator=(const GpuFault&) = delete;

    // 壊れた GPU があれば「GPU n: エラー名」、無ければ空。動き出した GPU の印もここで作る
    QString check();

    // コンテキストが壊れる種類のエラーか（CUDA のドキュメントで「プロセスを終えるまで続く」とされるもの）
    static bool isSticky(cudaError_t e);

private:
    struct Probe { cudaStream_t st = nullptr; cudaEvent_t ev = nullptr; };
    std::vector<Probe> probes_;   // CUDA のデバイスの番号ごと（作っていなければ空）
    bool ready_ = false;          // ドライバ API を使えるか
    bool started_ = false;

    void start();
    void makeProbe(int dev);
    static void dropProbe(Probe& p);
};

#endif // GPUFAULT_H
