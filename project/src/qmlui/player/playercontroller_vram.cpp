// PlayerController の VRAM 不足の扱い（vrampolicy.h の残し方）
//   - 開いた後に空きが足りなければ再生せずに閉じる（openVramShortage。DECODE_CORE.md 3.8）
//   - 画像処理の作業用が足りなければ、かけられる数まで畳み込み・ソーベルのパスを切る（onProcVramShortage。IMG_PROCESS_CORE.md 5）
#include "src/qmlui/player/playercontroller.h"
#include "src/qmlui/diag/gpumemlog.h"
#include "src/main/vrampolicy.h"
#include "src/videoprocess/nvgpu/decode_gpu_map.h"
#include <QDebug>
#include <QStringList>
#include <algorithm>
#include <vector>

// 開いた後（デコーダ・転送・全解像度の画像・組を全部確保した後）の VRAM の残り。
//   このファイルで使う GPU（表示用 GPU ＋ タイルをデコードする GPU）のどれかで、空きが全体の 1 割を切っていたら説明を返す。
//   残し方と理由は vrampolicy.h（WDDM は足りなくても確保を失敗させず、メインメモリへ追い出して固まる）
QString PlayerController::openVramShortage() const
{
    std::vector<int> devs{ g_openglDeviceID };
    for (int d : VideoInfo.tile_gpu)
        if (std::find(devs.begin(), devs.end(), d) == devs.end()) devs.push_back(d);
    QStringList shortList;
    bool canMove = false;   // 足りない GPU のタイルを、重みを変えて減らせる
    for (int d : devs) {
        unsigned long long freeB = 0, totalB = 0;
        if (!gpuMemoryInfo(d, freeB, totalB) || totalB == 0) continue;   // 測れない GPU は止めない
        if (double(freeB) >= vramKeepBytes(totalB)) continue;
        canMove = canMove || canMoveDecodeTiles(VideoInfo, d);
        shortList << QString("GPU%1%2: 空き %3 GB（%4 GB 以上必要）")
                         .arg(d).arg(d == g_openglDeviceID ? tr("（表示用）") : QString(), freeGB(double(freeB)), needGB(vramKeepBytes(totalB)));
    }
    if (shortList.isEmpty()) return {};
    return tr("VRAM が不足しているため、このファイルを再生できません。\n\n%1\n\n%2、VRAM の多い GPU を使用してください。")
        .arg(shortList.join("\n"), canMove ? tr("デコード設定で該当 GPU の重みを下げるか") : tr("ほかのアプリを閉じるか"));
}

// 畳み込み・ソーベルのパス（ガウシアン・ソーベル・平均化）を入れた順（VRAM が足りないとき新しい方から切る）
void PlayerController::noteConvPass(ConvPass p, bool on)
{
    convOnOrder_.erase(std::remove(convOnOrder_.begin(), convOnOrder_.end(), p), convOnOrder_.end());
    if (on) convOnOrder_.push_back(p);
}

// 画像処理の作業用の VRAM が足りない: 今の空きでかけられる数（maxConvPasses）まで、畳み込み・ソーベルのパスを切る。
//   切るのは後から入れたものから（開いたときから ON のものは並びの後ろ = 平均化 → ソーベル → ガウシアンから）。
//   補正（画像補正・色補正・トーンカーブ）はバッファを使わないので切らない。まだ足りなければ次のコマでもう一度来る
void PlayerController::onProcVramShortage(const QString& text, int maxConvPasses)
{
    auto isOn = [](ConvPass p) {
        switch (p) {
        case ConvPass::Gaussian:  return g_AppSettings.gaussianfilterEnabled;
        case ConvPass::Sobel:     return g_AppSettings.sobelfilterEnabled;
        case ConvPass::Averaging: return g_AppSettings.averagingfilterEnabled;
        }
        return false;
    };
    // 切る順: 入れた順の新しい方から → 入れた順にないもの（並びの後ろから）
    std::vector<ConvPass> order(convOnOrder_.rbegin(), convOnOrder_.rend());
    for (ConvPass p : { ConvPass::Averaging, ConvPass::Sobel, ConvPass::Gaussian })
        if (std::find(order.begin(), order.end(), p) == order.end()) order.push_back(p);

    int onCount = 0;
    for (ConvPass p : order) onCount += isOn(p) ? 1 : 0;
    QStringList cut;
    for (ConvPass p : order) {
        if (onCount <= maxConvPasses) break;
        if (!isOn(p)) continue;
        switch (p) {
        case ConvPass::Gaussian:  setGaussian(false);  cut << tr("ガウシアン"); break;
        case ConvPass::Sobel:     setSobel(false);     cut << tr("ソーベル");   break;
        case ConvPass::Averaging: setAveraging(false); cut << tr("平均化");     break;
        }
        --onCount;
    }
    qWarning().noquote() << "[VideoEngine] 画像処理の VRAM 不足で切った:" << (cut.isEmpty() ? QString("なし") : cut.join("・"));
    if (cut.isEmpty()) return;   // 切るものが無い（設定が先に変わった）。次のコマで測り直す
    emit alertRequested(QStringLiteral("warning"), tr("VRAM 不足"),
                        tr("VRAM が不足しているため、%1をオフにしました。\n\n%2\n\n同時に使用するには、%3ください。")
                            .arg(cut.join(tr("・")), text,
                                 canMoveDecodeTiles(VideoInfo, g_openglDeviceID) ? tr("デコード設定で表示用 GPU の重みを下げて")
                                                                                : tr("ほかのアプリを閉じて VRAM を空けて")));
}
