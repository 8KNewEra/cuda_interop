// RTX Video SDK（超解像 VSR・AI HDR TrueHDR）を CUDA の配列で使う薄い包み。
//   NGX の準備はプロセスに 1 回、機能（ハンドル）は GPU ごとに作る。NGX はスレッドセーフではないので、呼ぶのは 1 本のスレッドだけ。
#pragma once
#include <cuda.h>
#include <string>

struct NVSDK_NGX_Handle;
struct NVSDK_NGX_Parameter;

// 4 要素の画素の持ち方
enum class Pix { Rgba8, Rgb10a2, Rgba16, Rgba16f };
const char* pixName(Pix p);
inline int  pixBytes(Pix p) { return (p == Pix::Rgba8 || p == Pix::Rgb10a2) ? 4 : 8; }

// GPU の画像（配列 ＋ 読む口 ＋ 書く口）
struct GpuImage {
    CUarray      arr = nullptr;
    CUtexObject  tex = 0;
    CUsurfObject surf = 0;
    int w = 0, h = 0;
    Pix pix = Pix::Rgba8;

    GpuImage() = default;
    GpuImage(const GpuImage&) = delete;
    GpuImage& operator=(const GpuImage&) = delete;
    ~GpuImage() { release(); }

    CUresult create(int width, int height, Pix p);     // 同じ大きさ・形式なら何もしない
    void     release();
    CUresult upload(const void* px);                   // px は詰めて並べた画素（w * pixBytes）
    CUresult download(void* px) const;
};

// 絵の中の範囲
struct Box { int x = 0, y = 0, w = 0, h = 0; };

struct HdrParams { int contrast = 100, saturation = 100, middleGray = 50, maxNits = 1000; };

class RtxVideo {
public:
    ~RtxVideo() { close(); }

    // CUDA のコンテキストを current にしてから。log には NGX の記録が 1 行ずつ来る（どのスレッドからでも）
    static bool initNgx(const std::wstring& dataDir, void (*log)(const char*), std::string& err);
    static void shutdownNgx();

    // current のコンテキストの GPU に作る。片方しか使えないときは、使えたほうだけ true になる。
    // ctx と stream は、どちらか一方だけを渡す（もう一方は null。公式のサンプルもそうしている）
    void open(CUcontext ctx, CUstream stream);
    void close();
    bool hasVsr() const { return m_vsr != nullptr; }
    bool hasHdr() const { return m_hdr != nullptr; }
    const std::string& vsrError() const { return m_vsrErr; }
    const std::string& hdrError() const { return m_hdrErr; }

    // 成功なら空、失敗なら理由。範囲の幅が 0 なら全体
    std::string vsr(const GpuImage& in, const GpuImage& out, int quality, Box inBox = {}, Box outBox = {});
    std::string trueHdr(const GpuImage& in, const GpuImage& out, const HdrParams& p);

private:
    NVSDK_NGX_Parameter* m_vsrPar = nullptr;
    NVSDK_NGX_Parameter* m_hdrPar = nullptr;
    NVSDK_NGX_Handle*    m_vsr = nullptr;
    NVSDK_NGX_Handle*    m_hdr = nullptr;
    std::string m_vsrErr, m_hdrErr;
};

std::string cuError(CUresult r);
