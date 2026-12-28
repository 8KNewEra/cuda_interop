#include "eyerenderer.h"
#include "eye_kernels.h"
#include <cuda_d3d11_interop.h>
#include <wrl/client.h>
#include <vector>

struct EyeRenderer::D
{
    static constexpr int kTimers = 8;
    struct Picture { cudaArray_t arr = nullptr; cudaTextureObject_t tex = 0; };
    struct Timer { cudaEvent_t a = nullptr, b = nullptr; bool busy = false; };

    int dev = -1;
    std::string name;
    Microsoft::WRL::ComPtr<ID3D11Texture2D> target;
    cudaGraphicsResource_t res = nullptr;
    cudaStream_t stream = nullptr;
    std::vector<Picture> pics;
    Timer timers[kTimers];
    int put = 0, take = 0;
    cudaSurfaceObject_t surfs[4] = {};   // 使い終わってから消すように、4 コマ遅らせる
    int surfAt = 0;
};

namespace {
bool check(cudaError_t e, const char* what, std::string& error)
{
    if (e == cudaSuccess) return true;
    error = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}
}

EyeRenderer::EyeRenderer() : d(new D) {}
EyeRenderer::~EyeRenderer()
{
    if (d->dev < 0) return;
    if (d->stream) cudaStreamSynchronize(d->stream);
    for (cudaSurfaceObject_t s : d->surfs) if (s) cudaDestroySurfaceObject(s);
    for (D::Picture& p : d->pics) {
        if (p.tex) cudaDestroyTextureObject(p.tex);
        if (p.arr) cudaFreeArray(p.arr);
    }
    for (D::Timer& t : d->timers) {
        if (t.a) cudaEventDestroy(t.a);
        if (t.b) cudaEventDestroy(t.b);
    }
    if (d->res) cudaGraphicsUnregisterResource(d->res);
    if (d->stream) cudaStreamDestroy(d->stream);
}

ID3D11Texture2D* EyeRenderer::texture() const { return d->target.Get(); }
const std::string& EyeRenderer::deviceName() const { return d->name; }

bool EyeRenderer::init(ID3D11Device* dev, IDXGIAdapter* adapter, int w, int h, bool linear, std::string& error)
{
    int id = -1;
    if (!check(cudaD3D11GetDevice(&id, adapter), "HMD の GPU が CUDA で使えない", error)) return false;
    if (!check(cudaSetDevice(id), "cudaSetDevice", error)) return false;
    d->dev = id;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, id) == cudaSuccess) d->name = "CUDA " + std::to_string(id) + " " + prop.name;
    if (!check(cudaStreamCreateWithFlags(&d->stream, cudaStreamNonBlocking), "cudaStreamCreate", error)) return false;
    for (D::Timer& t : d->timers)
        if (!check(cudaEventCreate(&t.a), "cudaEventCreate", error) || !check(cudaEventCreate(&t.b), "cudaEventCreate", error)) return false;

    D3D11_TEXTURE2D_DESC td{};
    td.Width = UINT(w);
    td.Height = UINT(h);
    td.MipLevels = td.ArraySize = 1;
    td.Format = linear ? DXGI_FORMAT_R16G16B16A16_FLOAT : DXGI_FORMAT_R8G8B8A8_UNORM;
    td.SampleDesc.Count = 1;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
    if (FAILED(dev->CreateTexture2D(&td, nullptr, &d->target))) { error = "描く先のテクスチャを作れない"; return false; }
    return check(cudaGraphicsD3D11RegisterResource(&d->res, d->target.Get(), cudaGraphicsRegisterFlagsSurfaceLoadStore), "テクスチャの登録", error);
}

int EyeRenderer::addImage(const Image& im, std::string& error)
{
    D::Picture p;
    const cudaChannelFormatDesc fmt = cudaCreateChannelDesc<uchar4>();
    if (!check(cudaMallocArray(&p.arr, &fmt, size_t(im.w), size_t(im.h)), "絵を置く VRAM", error)) return -1;
    d->pics.push_back(p);
    D::Picture& q = d->pics.back();
    if (!check(cudaMemcpy2DToArray(q.arr, 0, 0, im.px.data(), size_t(im.w) * 4, size_t(im.w) * 4, size_t(im.h), cudaMemcpyHostToDevice), "絵の転送", error)) return -1;
    cudaResourceDesc rd{};
    rd.resType = cudaResourceTypeArray;
    rd.res.array.array = q.arr;
    cudaTextureDesc td{};
    td.addressMode[0] = td.addressMode[1] = cudaAddressModeClamp;
    td.filterMode = cudaFilterModeLinear;
    td.readMode = cudaReadModeNormalizedFloat;
    if (!check(cudaCreateTextureObject(&q.tex, &rd, &td, nullptr), "cudaCreateTextureObject", error)) return -1;
    return int(d->pics.size()) - 1;
}

bool EyeRenderer::draw(int image, const EyeArgs eyes[2], std::string& error)
{
    if (image < 0 || image >= int(d->pics.size())) { error = "絵が無い"; return false; }
    if (!check(cudaGraphicsMapResources(1, &d->res, d->stream), "cudaGraphicsMapResources", error)) return false;
    cudaArray_t arr = nullptr;
    cudaSurfaceObject_t surf = 0;
    cudaResourceDesc rd{};
    rd.resType = cudaResourceTypeArray;
    bool ok = check(cudaGraphicsSubResourceGetMappedArray(&arr, d->res, 0, 0), "cudaGraphicsSubResourceGetMappedArray", error);
    rd.res.array.array = arr;
    ok = ok && check(cudaCreateSurfaceObject(&surf, &rd), "cudaCreateSurfaceObject", error);
    if (ok) {
        D::Timer& t = d->timers[d->put];
        const bool timed = !t.busy;   // 前の計測がまだ終わっていなければ、このコマは計らない
        if (timed) ok = check(cudaEventRecord(t.a, d->stream), "cudaEventRecord", error);
        for (int i = 0; ok && i < 2; ++i) ok = check(drawEye(surf, d->pics[size_t(image)].tex, eyes[i], d->stream), "描画", error);
        if (ok && timed && (ok = check(cudaEventRecord(t.b, d->stream), "cudaEventRecord", error))) {
            t.busy = true;
            d->put = (d->put + 1) % D::kTimers;
        }
    }
    std::string more;
    if (!check(cudaGraphicsUnmapResources(1, &d->res, d->stream), "cudaGraphicsUnmapResources", more) && ok) { ok = false; error = more; }
    if (d->surfs[d->surfAt]) cudaDestroySurfaceObject(d->surfs[d->surfAt]);
    d->surfs[d->surfAt] = surf;
    d->surfAt = (d->surfAt + 1) % 4;
    return ok;
}

double EyeRenderer::takeGpuMs()
{
    D::Timer& t = d->timers[d->take];
    if (!t.busy || cudaEventQuery(t.b) != cudaSuccess) return -1;
    float ms = -1;
    if (cudaEventElapsedTime(&ms, t.a, t.b) != cudaSuccess) ms = -1;
    t.busy = false;
    d->take = (d->take + 1) % D::kTimers;
    return ms;
}
