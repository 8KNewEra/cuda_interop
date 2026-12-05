#pragma once
// D3D11 の GPU 時間（timestamp クエリ）。begin / end の間の GPU の実行時間を、数コマ後に待たずに読む

#include <QtGlobal>
#include <d3d11.h>
#include <wrl/client.h>

class GpuTimer
{
public:
    bool init(ID3D11Device* dev);
    void begin(ID3D11DeviceContext* ctx, qint64 frame);
    void end(ID3D11DeviceContext* ctx);
    // 終わった分を古い順に 1 つ取る（無ければ false）。ms < 0 は測れなかった（GPU の時計が乱れた）
    bool take(ID3D11DeviceContext* ctx, qint64& frame, double& ms);

private:
    static constexpr int kRing = 6;
    struct Q
    {
        Microsoft::WRL::ComPtr<ID3D11Query> disjoint, t0, t1;
        qint64 frame = -1;
        bool   pending = false;
    };
    Q   q_[kRing];
    int cur_ = -1;
};
