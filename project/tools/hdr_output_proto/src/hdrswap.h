#ifndef HDRSWAP_H
#define HDRSWAP_H

// ==============================================================
// HdrSwap: canvas（RGBA16F）→ 画面。本体の DxgiSwapChain の「canvas をバックバッファへコピー」を変換の描画に置き換えたもの
//   canvas の値: sRGB のカーブの値を 0..1 の外まで延ばしたもの（BT.709 の色。1.0 = UI の白）
//     UI（Qt Quick）は今までどおりの色で描く。重ね合わせも今までと同じ空間なので、見た目は変わらない
//     映像だけが 1.0 を超える値（UI の白より明るい所）と負の値（BT.709 の外の色）を持つ
//   HDR: リニアに戻す → × UI の白（nit）→ BT.2020 → PQ。スワップチェーンは R10G10B10A2 のまま、色空間だけ切り替える
//   SDR: 0..1 に切ってそのまま（今の本体と同じ値）
//   Qt に依存しない（単体で動かして値を確かめられる）
// ==============================================================

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d11_1.h>
#include <dxgi1_6.h>
#include <string>
#include <vector>

struct DisplayInfo {
    bool  known = false;
    bool  hdrOn = false;        // Windows の HDR がオン
    float maxNit = 0;           // モニターの最大（小さい面積）
    float maxFullNit = 0;       // 全面の最大
    float minNit = 0;
    float sdrWhiteNit = 0;      // Windows の「SDR コンテンツの明るさ」。0 = 取れない
    int   bits = 0;
    std::wstring name;
    bool operator==(const DisplayInfo& o) const
    {
        return known == o.known && hdrOn == o.hdrOn && maxNit == o.maxNit && maxFullNit == o.maxFullNit
            && sdrWhiteNit == o.sdrWhiteNit && bits == o.bits && name == o.name;
    }
};

struct Rgb10 { int r = -1, g = -1, b = -1; };   // 画面へ出す 10bit の値
struct Px    { int x = 0, y = 0; };

class HdrSwap
{
public:
    HdrSwap() = default;
    ~HdrSwap();
    HdrSwap(const HdrSwap&) = delete;
    HdrSwap& operator=(const HdrSwap&) = delete;

    bool create(HWND hwnd, int w, int h, std::string* error);
    bool resize(int w, int h);                 // canvas も作り直す（描く先にしている側は差し替える）
    // 出力を切り替える。戻り値 = 実際に HDR になったか（使えなければ SDR のまま）
    bool setHdr(bool on);
    bool hdr() const { return hdr_; }
    // canvas を変換して Present。probes があれば、Present の直前に画面へ出す値を読み戻す（GPU を待つので確かめるときだけ）
    bool present(float uiWhiteNit, const std::vector<Px>* probes = nullptr, std::vector<Rgb10>* out = nullptr);
    // 窓があるモニターの今の状態（毎回 DXGI に聞く）
    static DisplayInfo queryDisplay(HWND hwnd);

    ID3D11Device*        device()  const { return dev_; }
    ID3D11DeviceContext* context() const { return ctx_; }
    ID3D11Texture2D*     canvas()  const { return canvas_; }
    HANDLE               waitable() const { return waitable_; }
    int width() const { return w_; }
    int height() const { return h_; }

private:
    bool makeCanvas();
    bool makeShaders(std::string* error);
    void readBack(ID3D11Texture2D* bb, const std::vector<Px>& probes, std::vector<Rgb10>& out);

    ID3D11Device*             dev_ = nullptr;
    ID3D11DeviceContext*      ctx_ = nullptr;
    IDXGISwapChain3*          sc_ = nullptr;
    ID3D11Texture2D*          canvas_ = nullptr;
    ID3D11ShaderResourceView* canvasSrv_ = nullptr;
    ID3D11VertexShader*       vs_ = nullptr;
    ID3D11PixelShader*        ps_ = nullptr;
    ID3D11Buffer*             cb_ = nullptr;
    HANDLE waitable_ = nullptr;
    int  w_ = 0, h_ = 0;
    bool hdr_ = false;
};

#endif // HDRSWAP_H
