#ifndef VBLANKMEASURE_H
#define VBLANKMEASURE_H

// ==============================================================
// VblankMeasure（vblank の間隔から周期と VRR を測る。VblankClock が使う。計算だけで OS には触らない（refreshHz を除く））
//   Period: vblank の周期（測り始めは中央値、その後は移動平均）
//   VrrFit: モニターが今 可変リフレッシュ（G-SYNC / FreeSync などの VRR）で動いているか
//   refreshHz: モニターの今のリフレッシュ（表示の構成の値。VRR では上限）
//   docs/RENDER_CORE.md 2.1「ウィンドウのモニターの vblank」「VRR のときの拍」
// ==============================================================

#include <QtGlobal>

namespace VblankMeasure {

// そのモニターの今のリフレッシュ（Hz。QueryDisplayConfig の分数のまま。VRR では上限）。取れなければ 0
//   gdiName: DXGI_OUTPUT_DESC::DeviceName（例 \\.\DISPLAY1）
double refreshHz(const wchar_t* gdiName);

// vblank の周期
//   測り始めの kWarmup 回は、それまでの間隔の中央値。延びた間隔（取りこぼし・全画面の出入り直後）も、
//   起きる時刻の揺れで縮んだ間隔も外れ値として捨てる。
//     最初の 1 回をそのまま使うと、全画面を出た直後の 11.8ms（240Hz）を掴み、本当の 4.17ms は「0 周期ぶん」で平均に入らず戻らなかった。
//     一番短い間隔にすると、揺れで縮んだ 4.04ms を掴んだ（2026-12-07）
//   その後は 1〜3 周期ぶんの間隔を周期の数で割って移動平均（2%）
class Period
{
public:
    static constexpr int kWarmup = 8;   // これだけ測るまで ready() は false（拍も出さない）

    void   reset() { *this = Period(); }
    bool   add(double intervalNs);          // 3〜50ms の間隔だけ数える（数えたら true）
    bool   ready() const { return n_ >= kWarmup; }
    double ns() const { return perNs_; }    // 0 = まだ
    int    count() const { return n_; }

private:
    double first_[kWarmup] = {};
    double perNs_ = 0;
    int    n_ = 0;
};

// VRR で動いているか
//   vblank の間隔の、リフレッシュの整数倍からのずれを符号つきで 250ms ずつ平均する。
//   固定リフレッシュなら vblank は格子の上にあり、起きる時刻の揺れは前後の間隔で打ち消し合うので平均はほぼ 0（実測 -0.3〜0%）。
//   VRR では「vblank → こちらが描いて出す → 次の vblank」の一周ぶん毎回同じ向きに延びる（実測 240Hz で周期の 5〜14%、95Hz で 15〜17%）。
//   平均の大きさが周期の 3% 以上の区切りが 2 回続いたら VRR、1% 以下で固定（間隔が 8 個未満の区切りでは変えない）。
//     以前は「周期の 15% より外れた間隔の割合」で見ていたが、延びは周期によらずほぼ一定の時間なので、
//     95Hz（15% = 1.58ms）では延び（約 1.4ms）が許容の内側に入り、全画面でも VRR と分からないことがあった（2026-12-07）。
//   ドライバには聞かない: NVAPI（NvAPI_Disp_GetVRRInfo）は 240Hz・G-SYNC のモニターで NVAPI_ERROR を返し、
//   1 回 17〜52ms かかった（2026-12-07）。測る方法なら GPU の会社にもよらない
class VrrFit
{
public:
    void reset() { *this = VrrFit(); }
    // vblank の間隔を 1 つ足す（nowNs = その vblank の時刻、nominalNs = リフレッシュの周期）。区切りがたまって判定を更新したら true
    bool add(qint64 nowNs, double intervalNs, double nominalNs);

    bool   vrr() const    { return vrr_; }
    double meanNs() const { return meanNs_; }   // 直近の区切りのずれの平均（ns、符号つき。VRR なら +）
    int    count() const  { return count_; }    // 直近の区切りの間隔の数

private:
    qint64 startNs_ = 0;
    int    n_ = 0;
    double sumNs_ = 0;      // 区切りの中のずれの和
    int    highRun_ = 0;    // ずれの平均が大きい区切りが続いた回数
    bool   vrr_ = false;
    double meanNs_ = 0;
    int    count_ = 0;
};

}

#endif // VBLANKMEASURE_H
