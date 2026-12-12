// ==============================================================
// bench32k: 32K の方式を決めるための計測（README.md の予定 2「3-0 計測」）
//   bench32k xfer [GPU 番号] [コマのフォルダ]  転送の圧縮: 同じコマを NV12 と RGB で送るときの圧縮後の大きさと時間（bench_xfer.cu）
//   bench32k limits            GPU の上限（CUDA の array / surface / texture、NVDEC、D3D11 のテクスチャ）
//   bench32k store [GPU 番号] [回数] [flat|natural|noise|file] [コマのフォルダ]  全解像度の画像の置き場ごとの速さ
//              （変換・処理パス・表示の縮小）。入力の中身で圧縮の効き方が変わるので選べる（既定 natural。file は実際の 16K のコマ）
//
//   置き場（store）:
//     array   : cudaMallocArray（cudaArraySurfaceLoadStore）。今の CUDA_VIEWER_FRAMES=cuda と同じ
//     d3d11   : D3D11 のテクスチャを CUDA に取り込んだもの（今の既定。D3D11Planes と同じ作り方）。
//               1 辺 16384 を超えるときは 16384 以下の枚数に分けて並べる（32K は 2×2 枚）
//     linear  : cudaMallocPitch の普通のメモリ（書きは普通の store、読みは pitch2D の texture）
//     lin+comp: 普通のメモリを圧縮つき（cuMemCreate の CU_MEM_ALLOCATION_COMP_GENERIC）で確保したもの。
//               d3d11 が array より速いのは圧縮のためかを見る（array+ColorAttachment は Windows で作れなかった）
//   仕事（本体のカーネルを簡単にしたもの。読み書きの量と並びは同じ）:
//     変換    : NV12 / P010 のタイル（列×行）→ RGBA8 / RGBA16 を書く（decode_rows.cuh と同じ 1 ブロック = Y 2 行・UV 1 行）
//     処理    : 入力を 1 画素ずつ読んで、もう 1 枚（処理後）へ書く（色補正などの点の処理）
//     縮小    : 5760×3240 へ、区画の中心を線形補間で読んで平均（display_view.cu の filtered と同じ。最大 4×4 回）
//   ビルド: build.bat（VS 2022 を探して nvcc を呼ぶ。CUDA 13.0 は VS 2022 より新しい版を扱えない）
//   出力の文字列は ASCII だけ（nvcc の前処理はソースを日本語の既定のコードページで読むので、UTF-8 の文字列が壊れる。コメントは可）
// ==============================================================

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d11.h>
#include <dxgi1_2.h>

#include <cuda.h>           // 圧縮つきの普通のメモリ（cuMemCreate）
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
#include <algorithm>
#include <type_traits>

#include "bench_common.cuh"

// ==============================================================
// 上限
// ==============================================================
namespace {

struct NvDecCaps {                      // CUVIDDECODECAPS（Video Codec SDK 12 以降）と同じ並び（本体の nvgpudecode.cpp と同じ）
    int            eCodecType;
    int            eChromaFormat;
    unsigned int   nBitDepthMinus8;
    unsigned int   reserved1[3];
    unsigned char  bIsSupported;
    unsigned char  nNumNVDECs;
    unsigned short nOutputFormatMask;
    unsigned int   nMaxWidth, nMaxHeight, nMaxMBCount;
    unsigned short nMinWidth, nMinHeight;
    unsigned char  bIsHistogramSupported, nCounterBitDepth;
    unsigned short nMaxHistogramBins;
    unsigned int   reserved3[10];
};
using GetDecoderCapsFn = int (*)(NvDecCaps*);

ID3D11Device* createD3D11(int cudaDevice)
{
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, cudaDevice) != cudaSuccess) return nullptr;
    IDXGIFactory1* factory = nullptr;
    if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory)))) return nullptr;
    IDXGIAdapter1* found = nullptr;
    for (UINT i = 0;; ++i) {
        IDXGIAdapter1* a = nullptr;
        if (factory->EnumAdapters1(i, &a) == DXGI_ERROR_NOT_FOUND) break;
        DXGI_ADAPTER_DESC1 d{};
        if (SUCCEEDED(a->GetDesc1(&d)) && std::memcmp(&d.AdapterLuid, prop.luid, sizeof(LUID)) == 0) { found = a; break; }
        a->Release();
    }
    factory->Release();
    if (!found) return nullptr;
    const D3D_FEATURE_LEVEL levels[] = { D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0 };
    ID3D11Device* dev = nullptr;
    const HRESULT hr = D3D11CreateDevice(found, D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0, levels, 2, D3D11_SDK_VERSION, &dev, nullptr, nullptr);
    found->Release();
    return SUCCEEDED(hr) ? dev : nullptr;
}

bool d3d11TextureOk(ID3D11Device* dev, UINT w, UINT h)
{
    D3D11_TEXTURE2D_DESC td{};
    td.Width = w; td.Height = h; td.MipLevels = 1; td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET;
    ID3D11Texture2D* t = nullptr;
    const HRESULT hr = dev->CreateTexture2D(&td, nullptr, &t);
    if (t) t->Release();
    return SUCCEEDED(hr);
}

bool cudaArrayOk(int w, int h, unsigned flags)
{
    cudaArray_t a = nullptr;
    const cudaChannelFormatDesc f = cudaCreateChannelDesc<uchar4>();
    const cudaError_t e = cudaMallocArray(&a, &f, size_t(w), size_t(h), flags);
    if (a) cudaFreeArray(a);
    cudaGetLastError();
    return e == cudaSuccess;
}

void printLimits()
{
    int n = 0;
    cudaGetDeviceCount(&n);
    HMODULE cuvid = LoadLibraryA("nvcuvid.dll");
    GetDecoderCapsFn caps = cuvid ? reinterpret_cast<GetDecoderCapsFn>(GetProcAddress(cuvid, "cuvidGetDecoderCaps")) : nullptr;

    for (int d = 0; d < n; ++d) {
        cudaDeviceProp p{};
        cudaGetDeviceProperties(&p, d);
        cudaSetDevice(d);
        cudaFree(nullptr);   // primary context を current に（cuvid はドライバ API の current context を使う）
        size_t freeB = 0, totalB = 0;
        cudaMemGetInfo(&freeB, &totalB);
        std::printf("== CUDA device %d: %s (sm_%d%d, %.1f GB, %d SMs)\n", d, p.name, p.major, p.minor, totalB / 1e9, p.multiProcessorCount);
        std::printf("  maxTexture2D        %d x %d\n", p.maxTexture2D[0], p.maxTexture2D[1]);
        std::printf("  maxTexture2DLinear  %d x %d (max pitch %d)\n", p.maxTexture2DLinear[0], p.maxTexture2DLinear[1], p.maxTexture2DLinear[2]);
        std::printf("  maxSurface2D        %d x %d\n", p.maxSurface2D[0], p.maxSurface2D[1]);
        std::printf("  textureAlignment %zu, texturePitchAlignment %zu\n", p.textureAlignment, p.texturePitchAlignment);
        std::printf("  L2 %.1f MB, memory bus %d bit\n", p.l2CacheSize / 1048576.0, p.memoryBusWidth);
        // 実際に確保できるか（32K = 30720 x 17280。1 枚 RGBA8 で 2.1GB）
        const int tests[][2] = { { 15360, 8640 }, { 16384, 16384 }, { 30720, 17280 }, { 32768, 17280 } };
        for (auto& t : tests) {
            std::printf("  cudaMallocArray %5d x %5d RGBA8: SurfaceLoadStore %s, +ColorAttachment %s\n", t[0], t[1],
                        cudaArrayOk(t[0], t[1], cudaArraySurfaceLoadStore) ? "ok" : "NG",
                        cudaArrayOk(t[0], t[1], cudaArraySurfaceLoadStore | cudaArrayColorAttachment) ? "ok" : "NG");
        }
        // NVDEC
        if (caps) {
            struct { const char* name; int type; } codecs[] = { { "H.264", 4 }, { "HEVC", 8 }, { "AV1", 11 } };
            for (auto& c : codecs) {
                for (int bits = 8; bits <= 10; bits += 2) {
                    NvDecCaps k{};
                    k.eCodecType = c.type;
                    k.eChromaFormat = 1;   // 4:2:0
                    k.nBitDepthMinus8 = unsigned(bits - 8);
                    const int r = caps(&k);
                    if (r != 0 || !k.bIsSupported) { std::printf("  NVDEC %-5s %2dbit: not supported (%d)\n", c.name, bits, r); continue; }
                    std::printf("  NVDEC %-5s %2dbit: max %u x %u, MBs %u (= %.1f Mpx), min %u x %u, engines %u\n", c.name, bits,
                                k.nMaxWidth, k.nMaxHeight, k.nMaxMBCount, k.nMaxMBCount * 256 / 1e6, k.nMinWidth, k.nMinHeight, k.nNumNVDECs);
                }
            }
        } else {
            std::printf("  NVDEC: cannot load nvcuvid.dll\n");
        }
        // D3D11
        if (ID3D11Device* dev = createD3D11(d)) {
            std::printf("  D3D11 texture: 16384 x 1 %s, 16385 x 1 %s, 1 x 16384 %s, 1 x 16385 %s (feature level 0x%x)\n",
                        d3d11TextureOk(dev, 16384, 1) ? "ok" : "NG", d3d11TextureOk(dev, 16385, 1) ? "ok" : "NG",
                        d3d11TextureOk(dev, 1, 16384) ? "ok" : "NG", d3d11TextureOk(dev, 1, 16385) ? "ok" : "NG",
                        unsigned(dev->GetFeatureLevel()));
            dev->Release();
        } else {
            std::printf("  D3D11: no adapter for this device\n");
        }
    }
    if (cuvid) FreeLibrary(cuvid);
}

} // namespace

// ==============================================================
// 置き場
// ==============================================================
namespace {

constexpr int kMaxPieces = 4;   // d3d11 で分ける最大の枚数（2×2）

// カーネルに渡す置き場（どの方式でも同じ形）。座標 (x, y) の画素がどの面のどこかを引く
struct Store {
    int kind = 0;                       // 0 = surface（array 系・d3d11）、1 = linear
    int w = 0, h = 0;
    int pcols = 1, prows = 1;           // 面の並び（d3d11 で 16384 を超えるとき）
    int pw = 0, ph = 0;                 // 1 面の大きさ（右端・下端の面は小さいことがある）
    cudaSurfaceObject_t surf[kMaxPieces] = {};
    cudaTextureObject_t tex[kMaxPieces] = {};      // 点で読む
    cudaTextureObject_t texLin[kMaxPieces] = {};   // 0..1 の float で線形補間
    uint8_t* lin = nullptr;             // linear の先頭
    size_t   pitch = 0;
};

// ホスト側の持ち物（放すため）
struct StoreOwner {
    Store s;
    std::vector<cudaArray_t> arrays;          // 自分で確保した array
    std::vector<cudaExternalMemory_t> mems;   // d3d11
    std::vector<cudaMipmappedArray_t> mips;
    std::vector<ID3D11Texture2D*> texs;
    CUmemGenericAllocationHandle vmm = 0;     // lin+comp
    CUdeviceptr vmmPtr = 0;
    size_t vmmSize = 0;
    void release()
    {
        for (int i = 0; i < kMaxPieces; ++i) {
            if (s.texLin[i]) cudaDestroyTextureObject(s.texLin[i]);
            if (s.tex[i])    cudaDestroyTextureObject(s.tex[i]);
            if (s.surf[i])   cudaDestroySurfaceObject(s.surf[i]);
        }
        for (auto a : arrays) cudaFreeArray(a);
        for (auto m : mips) cudaFreeMipmappedArray(m);
        for (auto m : mems) cudaDestroyExternalMemory(m);
        for (auto t : texs) t->Release();
        if (vmmPtr) {
            cuMemUnmap(vmmPtr, vmmSize);
            cuMemAddressFree(vmmPtr, vmmSize);
            cuMemRelease(vmm);
            vmmPtr = 0; vmm = 0; vmmSize = 0;
        } else if (s.lin) {
            cudaFree(s.lin);
        }
        arrays.clear(); mips.clear(); mems.clear(); texs.clear();
        s = Store{};
    }
};

bool makeObjects(Store& s, int i, cudaArray_t a)
{
    cudaResourceDesc rd{};
    rd.resType = cudaResourceTypeArray;
    rd.res.array.array = a;
    CK(cudaCreateSurfaceObject(&s.surf[i], &rd));
    cudaTextureDesc td{};
    td.addressMode[0] = td.addressMode[1] = cudaAddressModeClamp;
    td.filterMode = cudaFilterModePoint;
    td.readMode = cudaReadModeElementType;
    CK(cudaCreateTextureObject(&s.tex[i], &rd, &td, nullptr));
    td.filterMode = cudaFilterModeLinear;
    td.readMode = cudaReadModeNormalizedFloat;
    CK(cudaCreateTextureObject(&s.texLin[i], &rd, &td, nullptr));
    return true;
}

cudaChannelFormatDesc channel(bool rgba16)
{
    return rgba16 ? cudaCreateChannelDesc<ushort4>() : cudaCreateChannelDesc<uchar4>();
}

bool makeArrayStore(StoreOwner& o, int w, int h, bool rgba16, unsigned flags)
{
    o.s.kind = 0; o.s.w = w; o.s.h = h; o.s.pw = w; o.s.ph = h;
    const cudaChannelFormatDesc f = channel(rgba16);
    cudaArray_t a = nullptr;
    CK(cudaMallocArray(&a, &f, size_t(w), size_t(h), flags));
    o.arrays.push_back(a);
    return makeObjects(o.s, 0, a);
}

bool makeD3D11Store(StoreOwner& o, ID3D11Device* dev, int w, int h, bool rgba16)
{
    if (!dev) { std::printf("  no D3D11 device\n"); return false; }
    Store& s = o.s;
    s.kind = 0; s.w = w; s.h = h;
    s.pcols = (w + 16383) / 16384;
    s.prows = (h + 16383) / 16384;
    if (s.pcols * s.prows > kMaxPieces) { std::printf("  %d x %d needs more than %d pieces\n", w, h, kMaxPieces); return false; }
    s.pw = (w + s.pcols - 1) / s.pcols;
    s.ph = (h + s.prows - 1) / s.prows;
    for (int r = 0; r < s.prows; ++r) {
        for (int c = 0; c < s.pcols; ++c) {
            const int i = r * s.pcols + c;
            const int pw = std::min(s.pw, w - c * s.pw), ph = std::min(s.ph, h - r * s.ph);
            D3D11_TEXTURE2D_DESC td{};
            td.Width = UINT(pw); td.Height = UINT(ph); td.MipLevels = 1; td.ArraySize = 1;
            td.Format = rgba16 ? DXGI_FORMAT_R16G16B16A16_UNORM : DXGI_FORMAT_R8G8B8A8_UNORM;
            td.SampleDesc.Count = 1;
            td.Usage = D3D11_USAGE_DEFAULT;
            td.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET;
            td.MiscFlags = D3D11_RESOURCE_MISC_SHARED_NTHANDLE | D3D11_RESOURCE_MISC_SHARED;
            ID3D11Texture2D* tex = nullptr;
            HRESULT hr = dev->CreateTexture2D(&td, nullptr, &tex);
            if (FAILED(hr)) { std::printf("  CreateTexture2D %d x %d failed 0x%08x\n", pw, ph, unsigned(hr)); return false; }
            o.texs.push_back(tex);
            IDXGIResource1* res = nullptr;
            tex->QueryInterface(__uuidof(IDXGIResource1), reinterpret_cast<void**>(&res));
            HANDLE sh = nullptr;
            hr = res ? res->CreateSharedHandle(nullptr, DXGI_SHARED_RESOURCE_READ | DXGI_SHARED_RESOURCE_WRITE, nullptr, &sh) : E_FAIL;
            if (res) res->Release();
            if (FAILED(hr)) { std::printf("  CreateSharedHandle failed 0x%08x\n", unsigned(hr)); return false; }
            cudaExternalMemoryHandleDesc md{};
            md.type = cudaExternalMemoryHandleTypeD3D11Resource;
            md.handle.win32.handle = sh;
            md.size = (unsigned long long)pw * ph * (rgba16 ? 8 : 4);
            md.flags = cudaExternalMemoryDedicated;
            cudaExternalMemory_t mem = nullptr;
            const cudaError_t e = cudaImportExternalMemory(&mem, &md);
            CloseHandle(sh);
            CK(e);
            o.mems.push_back(mem);
            cudaExternalMemoryMipmappedArrayDesc ad{};
            ad.formatDesc = channel(rgba16);
            ad.extent = make_cudaExtent(size_t(pw), size_t(ph), 0);
            ad.flags = cudaArraySurfaceLoadStore;
            ad.numLevels = 1;
            cudaMipmappedArray_t mip = nullptr;
            CK(cudaExternalMemoryGetMappedMipmappedArray(&mip, mem, &ad));
            o.mips.push_back(mip);
            cudaArray_t a = nullptr;
            CK(cudaGetMipmappedArrayLevel(&a, mip, 0));
            if (!makeObjects(s, i, a)) return false;
        }
    }
    return true;
}

bool makeLinearObjects(Store& s, int w, int h, bool rgba16)
{
    cudaResourceDesc rd{};
    rd.resType = cudaResourceTypePitch2D;
    rd.res.pitch2D.devPtr = s.lin;
    rd.res.pitch2D.desc = channel(rgba16);
    rd.res.pitch2D.width = size_t(w);
    rd.res.pitch2D.height = size_t(h);
    rd.res.pitch2D.pitchInBytes = s.pitch;
    cudaTextureDesc td{};
    td.addressMode[0] = td.addressMode[1] = cudaAddressModeClamp;
    td.filterMode = cudaFilterModePoint;
    td.readMode = cudaReadModeElementType;
    CK(cudaCreateTextureObject(&s.tex[0], &rd, &td, nullptr));
    td.filterMode = cudaFilterModeLinear;
    td.readMode = cudaReadModeNormalizedFloat;
    CK(cudaCreateTextureObject(&s.texLin[0], &rd, &td, nullptr));
    return true;
}

bool makeLinearStore(StoreOwner& o, int w, int h, bool rgba16)
{
    Store& s = o.s;
    s.kind = 1; s.w = w; s.h = h; s.pw = w; s.ph = h;
    const size_t bpp = rgba16 ? 8 : 4;
    CK(cudaMallocPitch(reinterpret_cast<void**>(&s.lin), &s.pitch, size_t(w) * bpp, size_t(h)));
    return makeLinearObjects(s, w, h, rgba16);
}

// 圧縮つきの普通のメモリ。圧縮が付かなかったら作れない扱い（普通の linear と同じになるので）
bool makeLinearCompStore(StoreOwner& o, int w, int h, bool rgba16)
{
    int dev = 0;
    CK(cudaGetDevice(&dev));
    int supported = 0;
    CKD(cuDeviceGetAttribute(&supported, CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED, dev));
    if (!supported) { std::printf("  generic compression is not supported on this device\n"); return false; }
    Store& s = o.s;
    s.kind = 1; s.w = w; s.h = h; s.pw = w; s.ph = h;
    const size_t bpp = rgba16 ? 8 : 4;
    s.pitch = (size_t(w) * bpp + 511) / 512 * 512;
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev;
    prop.allocFlags.compressionType = CU_MEM_ALLOCATION_COMP_GENERIC;
    size_t gran = 0;
    CKD(cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
    o.vmmSize = (s.pitch * size_t(h) + gran - 1) / gran * gran;
    CKD(cuMemCreate(&o.vmm, o.vmmSize, &prop, 0));
    CKD(cuMemAddressReserve(&o.vmmPtr, o.vmmSize, 0, 0, 0));
    CKD(cuMemMap(o.vmmPtr, o.vmmSize, 0, o.vmm, 0));
    CUmemAccessDesc ad{};
    ad.location = prop.location;
    ad.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    CKD(cuMemSetAccess(o.vmmPtr, o.vmmSize, &ad, 1));
    CUmemAllocationProp got{};
    CKD(cuMemGetAllocationPropertiesFromHandle(&got, o.vmm));
    if (got.allocFlags.compressionType != CU_MEM_ALLOCATION_COMP_GENERIC) {
        std::printf("  allocated without compression\n");
        return false;
    }
    s.lin = reinterpret_cast<uint8_t*>(o.vmmPtr);
    return makeLinearObjects(s, w, h, rgba16);
}

// ---- 1 画素の読み書き（面を引く）----
template <typename P>
__device__ __forceinline__ void storeWrite(const Store& s, P v, int x, int y)
{
    if (s.kind == 1) {
        reinterpret_cast<P*>(s.lin + size_t(y) * s.pitch)[x] = v;
        return;
    }
    const int c = x / s.pw, r = y / s.ph;
    surf2Dwrite(v, s.surf[r * s.pcols + c], (x - c * s.pw) * int(sizeof(P)), y - r * s.ph);
}

template <typename P>
__device__ __forceinline__ P storeRead(const Store& s, int x, int y)
{
    const int c = x / s.pw, r = y / s.ph;
    return tex2D<P>(s.tex[r * s.pcols + c], float(x - c * s.pw) + 0.5f, float(y - r * s.ph) + 0.5f);
}

// 線形補間（面の中だけ。面の境目は伸ばす: 計測用）
__device__ __forceinline__ float4 storeLinear(const Store& s, float x, float y)
{
    const int c = min(int(x) / s.pw, s.pcols - 1), r = min(int(y) / s.ph, s.prows - 1);
    return tex2D<float4>(s.texLin[r * s.pcols + c], x - float(c * s.pw), y - float(r * s.ph));
}

} // namespace

// ==============================================================
// カーネル
// ==============================================================
namespace {

constexpr int kMaxTiles = 32;
struct Tiles {
    const uint8_t* y[kMaxTiles];
    const uint8_t* uv[kMaxTiles];
    int pitch;          // Y と UV で同じ（バイト）
    int cols, count, tw, th;
};

constexpr int kRowThreads = 256;

__device__ __forceinline__ uchar4 toRgba8(int Y, int U, int V)
{
    const float y = 1.164f * (Y - 16), u = float(U - 128), v = float(V - 128);
    auto c = [](float f) { return (unsigned char)fminf(fmaxf(f, 0.f), 255.f); };
    return make_uchar4(c(y + 1.793f * v), c(y - 0.213f * u - 0.533f * v), c(y + 2.112f * u), 255);
}
__device__ __forceinline__ ushort4 toRgba16(int Y, int U, int V)   // 10bit の値
{
    const float y = 1.164f * (Y - 64), u = float(U - 512), v = float(V - 512);
    auto c = [](float f) { return (unsigned short)(fminf(fmaxf(f, 0.f), 1023.f) * 64.f); };
    return make_ushort4(c(y + 1.793f * v), c(y - 0.213f * u - 0.533f * v), c(y + 2.112f * u), 65535);
}

// 変換: decode_rows.cuh と同じ並び（1 ブロック = タイルの Y 2 行と UV 1 行、1 スレッド 16 バイト読み、共有メモリを通して書く）
template <bool TEN>
__global__ void __launch_bounds__(kRowThreads) convertKernel(Tiles t, Store s)
{
    using T = typename std::conditional<TEN, uint16_t, uint8_t>::type;
    constexpr int V = 16 / int(sizeof(T));
    const int q = blockIdx.y, r = blockIdx.x;
    if (q >= t.count || 2 * r >= t.th) return;
    const int ox0 = (q % t.cols) * t.tw, oy0 = (q / t.cols) * t.th + 2 * r;
    const uint4* ya = reinterpret_cast<const uint4*>(t.y[q] + size_t(2 * r) * t.pitch);
    const uint4* yb = reinterpret_cast<const uint4*>(t.y[q] + size_t(2 * r + 1) * t.pitch);
    const uint4* uv = reinterpret_cast<const uint4*>(t.uv[q] + size_t(r) * t.pitch);
    const int vecs = (t.tw + V - 1) / V;
    __shared__ T sYa[kRowThreads * V], sYb[kRowThreads * V], sUV[kRowThreads * V];
    for (int base = 0; base < vecs; base += kRowThreads) {
        const int i = base + threadIdx.x;
        uint4 wa = make_uint4(0, 0, 0, 0), wb = wa, wc = wa;
        if (i < vecs) { wa = ya[i]; wb = yb[i]; wc = uv[i]; }
        const T* ea = reinterpret_cast<const T*>(&wa);
        const T* eb = reinterpret_cast<const T*>(&wb);
        const T* ec = reinterpret_cast<const T*>(&wc);
        #pragma unroll
        for (int j = 0; j < V; j++) {
            sYa[threadIdx.x * V + j] = TEN ? T(ea[j] >> 6) : ea[j];
            sYb[threadIdx.x * V + j] = TEN ? T(eb[j] >> 6) : eb[j];
            sUV[threadIdx.x * V + j] = TEN ? T(ec[j] >> 6) : ec[j];
        }
        __syncthreads();
        const int px = min(kRowThreads * V, t.tw - V * base);
        for (int p = threadIdx.x; p < px; p += kRowThreads) {
            const int ox = ox0 + V * base + p;
            const int u = sUV[p & ~1], v = sUV[(p & ~1) + 1];
            if (TEN) {
                storeWrite(s, toRgba16(sYa[p], u, v), ox, oy0);
                storeWrite(s, toRgba16(sYb[p], u, v), ox, oy0 + 1);
            } else {
                storeWrite(s, toRgba8(sYa[p], u, v), ox, oy0);
                storeWrite(s, toRgba8(sYb[p], u, v), ox, oy0 + 1);
            }
        }
        __syncthreads();
    }
}

// 処理: 入力を 1 画素読んで少し変えて処理後へ書く（点の処理）
template <bool TEN>
__global__ void processKernel(Store in, Store out)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= in.w || y >= in.h) return;
    if (TEN) {
        ushort4 p = storeRead<ushort4>(in, x, y);
        p.x = (unsigned short)min(65535, p.x + 64);
        storeWrite(out, p, x, y);
    } else {
        uchar4 p = storeRead<uchar4>(in, x, y);
        p.x = (unsigned char)min(255, p.x + 1);
        storeWrite(out, p, x, y);
    }
}

// 表示の縮小: display_view.cu の filtered と同じ（区画を n×n に分けて中心を線形補間で読む。n は最大 maxTaps）
__global__ void downscaleKernel(Store in, uchar4* dst, int dw, int dh, int maxTaps)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dw || y >= dh) return;
    const float sxr = float(in.w) / dw, syr = float(in.h) / dh;
    const float x0 = x * sxr, y0 = y * syr;
    const int nx = min(maxTaps, max(1, int(ceilf(sxr * 0.5f))));
    const int ny = min(maxTaps, max(1, int(ceilf(syr * 0.5f))));
    const float sx = sxr / nx, sy = syr / ny;
    float r = 0, g = 0, b = 0;
    for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i) {
            const float4 c = storeLinear(in, x0 + (i + 0.5f) * sx, y0 + (j + 0.5f) * sy);
            r += c.x; g += c.y; b += c.z;
        }
    const float k = 255.f / (nx * ny);
    dst[size_t(y) * dw + x] = make_uchar4((unsigned char)(r * k), (unsigned char)(g * k), (unsigned char)(b * k), 255);
}

} // namespace

// 入力のタイルを埋める（圧縮の効き方は中身で変わるので、中身を選べる）
//   pattern 0 = flat（全部同じ値。圧縮が一番効く）、1 = natural（なだらかな模様 ＋ 小さい揺れ。実際の映像に近い）、
//   2 = noise（乱数。圧縮が効かない一番悪い場合）、3 = file（実際の 16K のコマ。32K は同じコマを 2×2 に並べる）
__device__ __forceinline__ unsigned hash3(unsigned x, unsigned y, unsigned z)
{
    unsigned h = x * 0x8da6b343u ^ y * 0xd8163841u ^ z * 0xcb1ab31fu;
    h ^= h >> 13; h *= 0x5bd1e995u; h ^= h >> 15;
    return h;
}

template <bool TEN>
__global__ void fillTile(uint8_t* base, int pitch, int tw, int th, int ox, int oy, int q, int pattern, const uint8_t* frame)
{
    using T = typename std::conditional<TEN, uint16_t, uint8_t>::type;
    const int x = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y;   // row: Y は 0..th-1、UV は th..th+th/2-1
    if (x >= tw || row >= th + th / 2) return;
    const bool isUV = row >= th;
    const int gx = ox + x, gy = oy + (isUV ? 2 * (row - th) : row);
    int v;
    if (pattern == 0) {
        v = 128;
    } else if (pattern == 3) {
        // gx は UV の行でも「バイトの位置」（U と V が交互）。幅が偶数なので折り返しても U / V はずれない
        const int fx = gx % kFrameW;
        v = isUV ? frame[size_t(kFrameW) * kFrameH + size_t((gy / 2) % (kFrameH / 2)) * kFrameW + fx]
                 : frame[size_t(gy % kFrameH) * kFrameW + fx];
    } else if (pattern == 2) {
        v = int(hash3(unsigned(gx), unsigned(gy), unsigned(q * 2 + isUV)) & 255u);
    } else {
        const int wave = ((gx * 3 + gy * 2) >> 7) % 160;
        const int n = int(hash3(unsigned(gx), unsigned(gy), 7u) & 7u);
        v = isUV ? 112 + ((gx >> 9) + (x & 1) * 17 + (gy >> 9)) % 32 + (n >> 1) : 40 + wave + n;
    }
    T* line = reinterpret_cast<T*>(base + size_t(row) * pitch);
    line[x] = TEN ? T((v << 2) << 6) : T(v);   // P010 は上位 10bit
}

// ==============================================================
// 実際のコマ（bench_common.cuh。xfer でも使う）
// ==============================================================
// 実際の 16K のコマを読む: dir の tile0.nv12 〜 tile7.nv12（3840×4320 の NV12 が 8 本、4×2 を左上から行ごと。dump_16k_frame.bat が作る）
bool loadFrame(const std::string& dir, uint8_t*& frame)
{
    const int tw = 3840, th = 4320, cols = 4, count = 8;
    std::vector<uint8_t> host(size_t(kFrameW) * kFrameH * 3 / 2);
    std::vector<uint8_t> tile(size_t(tw) * th * 3 / 2);
    for (int q = 0; q < count; ++q) {
        const std::string path = dir + "\\tile" + std::to_string(q) + ".nv12";
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) { std::printf("cannot open %s\n", path.c_str()); return false; }
        const size_t got = std::fread(tile.data(), 1, tile.size(), f);
        std::fclose(f);
        if (got != tile.size()) { std::printf("%s: %zu bytes (expected %zu)\n", path.c_str(), got, tile.size()); return false; }
        const int ox = (q % cols) * tw, oy = (q / cols) * th;
        for (int y = 0; y < th; ++y)
            std::memcpy(&host[size_t(oy + y) * kFrameW + ox], &tile[size_t(y) * tw], tw);
        for (int y = 0; y < th / 2; ++y)
            std::memcpy(&host[size_t(kFrameW) * kFrameH + size_t(oy / 2 + y) * kFrameW + ox], &tile[size_t(tw) * th + size_t(y) * tw], tw);
    }
    CK(cudaMalloc(&frame, host.size()));
    CK(cudaMemcpy(frame, host.data(), host.size(), cudaMemcpyHostToDevice));
    return true;
}

// ==============================================================
// 計測
// ==============================================================
namespace {

struct Case {
    const char* name;
    int w, h, cols, rows;   // 全体の大きさ・タイルの並び
    bool ten;
};

struct Times { float conv = -1, proc = -1, down = -1; };

template <typename F>
float timeIt(F f, int iters)
{
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    for (int i = 0; i < 3; ++i) f();                 // 温める
    cudaEventRecord(a);
    for (int i = 0; i < iters; ++i) f();
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a); cudaEventDestroy(b);
    return cudaGetLastError() == cudaSuccess ? ms / iters : -1.f;
}

bool makeStore(const std::string& kind, StoreOwner& o, ID3D11Device* dev, int w, int h, bool ten)
{
    if (kind == "array")   return makeArrayStore(o, w, h, ten, cudaArraySurfaceLoadStore);
    if (kind == "array+c") return makeArrayStore(o, w, h, ten, cudaArraySurfaceLoadStore | cudaArrayColorAttachment);
    if (kind == "d3d11")   return makeD3D11Store(o, dev, w, h, ten);
    if (kind == "linear")  return makeLinearStore(o, w, h, ten);
    if (kind == "lin+comp") return makeLinearCompStore(o, w, h, ten);
    return false;
}

bool runCase(const Case& c, const std::string& kind, ID3D11Device* dev, int iters, int pattern, const uint8_t* frame, Times& t)
{
    // 入力のタイル（NV12 / P010。同じ pitch で Y と UV）
    const int tw = c.w / c.cols, th = c.h / c.rows, count = c.cols * c.rows;
    if (count > kMaxTiles) return false;
    const int bpe = c.ten ? 2 : 1;
    const int pitch = ((tw * bpe + 255) / 256) * 256;
    Tiles tiles{};
    tiles.pitch = pitch; tiles.cols = c.cols; tiles.count = count; tiles.tw = tw; tiles.th = th;
    uint8_t* src = nullptr;
    const size_t tileBytes = size_t(pitch) * (th + th / 2);
    CK(cudaMalloc(&src, tileBytes * count));
    CK(cudaMemset(src, 0, tileBytes * count));
    for (int q = 0; q < count; ++q) {
        tiles.y[q] = src + tileBytes * q;
        tiles.uv[q] = tiles.y[q] + size_t(pitch) * th;
        const dim3 fb(256), fg((tw + 255) / 256, th + th / 2);
        const int ox = (q % c.cols) * tw, oy = (q / c.cols) * th;
        if (c.ten) fillTile<true><<<fg, fb>>>(src + tileBytes * q, pitch, tw, th, ox, oy, q, pattern, frame);
        else       fillTile<false><<<fg, fb>>>(src + tileBytes * q, pitch, tw, th, ox, oy, q, pattern, frame);
    }
    CK(cudaDeviceSynchronize());
    StoreOwner in, out;
    uchar4* disp = nullptr;
    const int dw = 5760, dh = 3240;
    bool ok = makeStore(kind, in, dev, c.w, c.h, c.ten) && makeStore(kind, out, dev, c.w, c.h, c.ten);
    if (ok) ok = cudaMalloc(&disp, size_t(dw) * dh * 4) == cudaSuccess;
    if (ok) {
        const dim3 cg((th + 1) / 2, count), cb(kRowThreads);
        const dim3 pb(32, 8), pg((c.w + 31) / 32, (c.h + 7) / 8);
        const dim3 db(32, 8), dg((dw + 31) / 32, (dh + 7) / 8);
        const Store si = in.s, so = out.s;
        t.conv = timeIt([&] {
            if (c.ten) convertKernel<true><<<cg, cb>>>(tiles, si);
            else       convertKernel<false><<<cg, cb>>>(tiles, si);
        }, iters);
        t.proc = timeIt([&] {
            if (c.ten) processKernel<true><<<pg, pb>>>(si, so);
            else       processKernel<false><<<pg, pb>>>(si, so);
        }, iters);
        t.down = timeIt([&] { downscaleKernel<<<dg, db>>>(so, disp, dw, dh, 4); }, iters);
    }
    if (disp) cudaFree(disp);
    in.release(); out.release();
    cudaFree(src);
    cudaGetLastError();
    return ok;
}

void runStore(int gpu, int iters, int pattern, const std::string& frameDir)
{
    cudaSetDevice(gpu);
    cudaDeviceProp p{};
    cudaGetDeviceProperties(&p, gpu);
    const char* patName[] = { "flat", "natural", "noise", "file" };
    uint8_t* frame = nullptr;
    if (pattern == 3 && !loadFrame(frameDir, frame)) return;
    std::printf("== Full-res store speed (CUDA device %d: %s, input %s, average ms of %d runs. conv = tiles -> full-res, proc = read full-res and write another plane, "
                "down = to 5760x3240 with up to 4x4 linear taps)\n", gpu, p.name, patName[pattern], iters);
    ID3D11Device* dev = createD3D11(gpu);
    const Case cases[] = {
        { "16K  8bit 4x2 tiles",  15360,  8640, 4, 2, false },
        { "16K 10bit 4x2 tiles",  15360,  8640, 4, 2, true  },
        { "32K  8bit 4x4 tiles",  30720, 17280, 4, 4, false },
        { "32K  8bit 8x4 tiles",  30720, 17280, 8, 4, false },
        { "32K 10bit 4x4 tiles",  30720, 17280, 4, 4, true  },
    };
    const char* kinds[] = { "array", "d3d11", "linear", "lin+comp" };
    std::printf("%-22s %-8s %8s %8s %8s %8s\n", "case", "store", "conv", "proc", "down", "total");
    std::printf("csv,input,case,store,conv_ms,proc_ms,down_ms\n");
    std::vector<std::string> csv;
    for (const Case& c : cases) {
        for (const char* k : kinds) {
            Times t;
            const bool ok = runCase(c, k, dev, iters, pattern, frame, t);
            if (ok && t.conv >= 0)
                std::printf("%-22s %-8s %8.3f %8.3f %8.3f %8.3f\n", c.name, k, t.conv, t.proc, t.down, t.conv + t.proc + t.down);
            else
                std::printf("%-22s %-8s %8s\n", c.name, k, "(cannot create)");
            char line[256];
            std::snprintf(line, sizeof(line), "csv,%s,%s,%s,%.4f,%.4f,%.4f", patName[pattern], c.name, k, t.conv, t.proc, t.down);
            csv.push_back(line);
        }
    }
    for (auto& l : csv) std::printf("%s\n", l.c_str());
    if (dev) dev->Release();
    if (frame) cudaFree(frame);
}

} // namespace

int main(int argc, char** argv)
{
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "limits") { printLimits(); return 0; }
    if (mode == "xfer") {
        const int gpu = argc > 2 ? std::atoi(argv[2]) : 0;
        const std::string dir = argc > 3 ? argv[3] : "frame";
        return runXfer(gpu, dir) ? 0 : 1;
    }
    if (mode == "store") {
        const int gpu = argc > 2 ? std::atoi(argv[2]) : 0;
        const int iters = argc > 3 ? std::max(1, std::atoi(argv[3])) : 20;
        const std::string pat = argc > 4 ? argv[4] : "natural";
        const int pattern = pat == "flat" ? 0 : pat == "noise" ? 2 : pat == "file" ? 3 : 1;
        const std::string dir = argc > 5 ? argv[5] : "frame";
        runStore(gpu, iters, pattern, dir);
        return 0;
    }
    std::printf("usage: bench32k limits | bench32k store [cuda device] [runs] [flat|natural|noise|file] [frame dir] | bench32k xfer [cuda device] [frame dir]\n");
    return 1;
}
