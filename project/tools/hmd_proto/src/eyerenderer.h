// 両目の絵を CUDA で描く。左右を横に並べた D3D11 のテクスチャ（自前）に描き、呼び出し側がランタイムの絵へコピーする
//   ランタイムのテクスチャは CUDA に登録できる形とは限らないので、間に自前の 1 枚を置く
#ifndef EYERENDERER_H
#define EYERENDERER_H

#include <d3d11.h>
#include <dxgi.h>
#include <memory>
#include <string>
#include "eye_render.h"
#include "image.h"

class EyeRenderer
{
public:
    EyeRenderer();
    ~EyeRenderer();
    // linear: RGBA16F（リニア）で描く。false なら RGBA8（sRGB）。戻り値 false なら error に理由
    bool init(ID3D11Device* dev, IDXGIAdapter* adapter, int w, int h, bool linear, std::string& error);
    // 絵を GPU に置く。戻り値 = 番号（失敗なら -1）
    int  addImage(const Image& im, std::string& error);
    // 両目を描く。終わりは待たない（この後の D3D11 の命令は、描き終わった後に動く）
    bool draw(int image, const EyeArgs eyes[2], std::string& error);
    // 描くのにかかった GPU の時間（ms）。まだ終わったものが無ければ負
    double takeGpuMs();
    ID3D11Texture2D* texture() const;
    const std::string& deviceName() const;

private:
    struct D;
    std::unique_ptr<D> d;
};

#endif // EYERENDERER_H
