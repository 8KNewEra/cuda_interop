#pragma once
// D3D11 のデバイスと、自前のフリップ型スワップチェーン（本体の dxgiswapchain と同じ作り）
//   ・デバイスは窓のモニターをつないでいる GPU に作る（CUDA もこの GPU を使う）
//   ・バッファ 2 枚、待ち行列 1 枚（SetMaximumFrameLatency(1)）、待機ハンドルで次のコマを始める
//   ・Qt Quick は canvas（バックバッファと同じ形式のテクスチャ）へ描き、copyCanvas() でバックバッファへ写して present() で出す

#include <QSize>
#include <QString>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d11_4.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

class D3dSwapChain
{
public:
    // 表示の統計（GetFrameStatistics）。画面に出た present の番号と、そのときの vblank の番号
    struct Stats
    {
        bool   valid = false;
        UINT   shownPresent = 0;
        UINT   shownVblank  = 0;
        qint64 shownQpcNs   = 0;   // そのときの vblank の時刻（steady_clock の ns）
    };

    bool create(HWND hwnd, bool tenBit, const QSize& px, QString* error);
    bool resize(const QSize& px);
    bool copyCanvas();       // canvas → バックバッファ（D3D11 の命令を入れるだけ）
    bool present();          // Present(1, 0)
    void waitIdle();         // これまでに出した D3D11 の仕事が GPU で終わるまで待つ（大きさを変えるときなど）
    Stats stats() const;

    ID3D11Device*         device() const   { return dev_.Get(); }
    ID3D11DeviceContext*  context() const  { return ctx_.Get(); }
    ID3D11Device5*        device5() const  { return dev5_.Get(); }   // 共有フェンス（無ければ null）
    ID3D11DeviceContext4* context4() const { return ctx4_.Get(); }
    IDXGIAdapter1*        adapter() const  { return adapter_.Get(); }
    ID3D11Texture2D*      canvas() const   { return canvas_.Get(); }
    DXGI_FORMAT           format() const   { return fmt_; }
    HANDLE                waitable() const { return waitable_; }
    QSize                 size() const     { return size_; }
    QString               adapterName() const { return adapterName_; }

    ~D3dSwapChain();

private:
    bool createCanvas();

    Microsoft::WRL::ComPtr<IDXGIAdapter1>        adapter_;
    Microsoft::WRL::ComPtr<ID3D11Device>         dev_;
    Microsoft::WRL::ComPtr<ID3D11DeviceContext>  ctx_;
    Microsoft::WRL::ComPtr<ID3D11Device5>        dev5_;
    Microsoft::WRL::ComPtr<ID3D11DeviceContext4> ctx4_;
    Microsoft::WRL::ComPtr<IDXGISwapChain2>      sc_;
    Microsoft::WRL::ComPtr<ID3D11Texture2D>      canvas_;
    HANDLE      waitable_ = nullptr;
    DXGI_FORMAT fmt_ = DXGI_FORMAT_R10G10B10A2_UNORM;
    UINT        flags_ = DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT;
    QSize       size_;
    QString     adapterName_;
};

QString hrText(const char* what, HRESULT hr);
qint64  monoNowNs();                 // std::chrono::steady_clock の ns
qint64  qpcToMonoNs(long long qpc);  // QueryPerformanceCounter の値 → 同じ時計の ns
