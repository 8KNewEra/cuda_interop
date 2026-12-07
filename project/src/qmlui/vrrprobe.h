#ifndef VRRPROBE_H
#define VRRPROBE_H

// ==============================================================
// VrrProbe（モニターが今 可変リフレッシュ（G-SYNC / FreeSync などの VRR）で動いているかを測る）
//   VRR で動いている間は、アプリが出したときにだけモニターが描き換わる（vblank が来るのはアプリの present 次第）。
//   WaitForVBlank の拍が表示のペースの時計にならないので、VblankClock はこれを見て時計を切り替える
//   （docs/RENDER_CORE.md 2.1「VRR のときの拍」）。
//
//   見分け方: vblank の間隔の、モニターのリフレッシュ（表示の構成の値）の整数倍からのずれを、符号つきで平均する。
//     固定リフレッシュなら vblank は格子の上にあり、1 回ごとの起きる時刻の揺れは前後の間隔で打ち消し合うので平均はほぼ 0。
//     VRR では「vblank → こちらが描いて出す → 次の vblank」の一周ぶん毎回同じ向きに延びる（95Hz で約 1.4ms、144Hz で約 1ms）。
//     以前は「周期の 15% より外れた間隔の割合」で見ていたが、延びは周期によらずほぼ一定の時間なので、
//     95Hz（15% = 1.58ms）では延びが許容の内側に入り、全画面でも VRR と分からないことがあった（2026-12-07）。
//     ドライバには聞かない: NVAPI（NvAPI_Disp_GetVRRInfo）は 240Hz・G-SYNC のモニターで NVAPI_ERROR を返し、
//     1 回 17〜52ms かかった（2026-12-07）。測る方法なら GPU の会社にもよらない。
// ==============================================================

#include <QtGlobal>

namespace VrrProbe {

// そのモニターの今のリフレッシュ（Hz。分数のまま正確に。VRR では上限）。取れなければ 0
//   gdiName: DXGI_OUTPUT_DESC::DeviceName（例 \\.\DISPLAY1）
double refreshHz(const wchar_t* gdiName);

// vblank の間隔の整数倍からのずれを 250ms ずつ平均し、VRR で動いているように見えるかを決める
class GridFit
{
public:
    void reset();
    // vblank の間隔を 1 つ足す（nowNs = その vblank の時刻）。区切り（250ms）がたまって判定を更新したら true
    bool add(qint64 nowNs, double intervalNs, double nominalNs);

    bool   vrr() const    { return vrr_; }     // ずれの平均が周期の 3% 以上の区切りが 2 回続いた（1% 以下の区切りで戻る）
    double meanNs() const { return meanNs_; }  // 直近の区切りのずれの平均（ns、符号つき。VRR なら +）
    double ratio() const  { return ratio_; }   // 直近の区切りで周期の 15% より外れた間隔の割合（0〜1。ログ用）
    int    count() const { return count_; }   // 直近の区切りの間隔の数

private:
    qint64 startNs_ = 0;
    int    n_ = 0, off_ = 0;
    double sumRes_ = 0;      // 区切りの中のずれの和（ns）
    int    highRun_ = 0;     // ずれの平均が大きい区切りが続いた回数
    bool   vrr_ = false;
    double meanNs_ = 0;
    double ratio_ = 0;
    int    count_ = 0;
};

}

#endif // VRRPROBE_H
