#ifndef HDRDISPLAY_H
#define HDRDISPLAY_H

// ==============================================================
// HdrDisplay（Windows のみ）: 窓があるモニターの HDR の状態（Windows の HDR のオン / オフ、SDR の白、モニターの最大の明るさ）
//   poll() は軽い（窓のモニターと、DXGI の情報が古くなったかを見るだけ）。変わったときだけ読み直す。
//   SDR の白（設定の「SDR コンテンツの明るさ」）だけを変えても DXGI は知らせないので、窓に戻ってきたときに force で読む
// ==============================================================

class HdrDisplay
{
public:
    struct State {
        bool  hdrOn = false;          // Windows の HDR がオン
        float sdrWhiteNit = 0;        // SDR の白の明るさ（HDR がオフ・取れないときは 0）
        float maxNit = 0;             // モニターの最大（小さい面積）
        bool operator==(const State& o) const
        {
            return hdrOn == o.hdrOn && sdrWhiteNit == o.sdrWhiteNit && maxNit == o.maxNit;
        }
    };

    HdrDisplay();
    ~HdrDisplay();
    HdrDisplay(const HdrDisplay&) = delete;
    HdrDisplay& operator=(const HdrDisplay&) = delete;

    // 状態が変わったら true（state() が新しい値）
    bool poll(void* hwnd, bool force);
    const State& state() const { return state_; }

private:
    State state_;
    struct D;
    D* d_;
};

#endif // HDRDISPLAY_H
