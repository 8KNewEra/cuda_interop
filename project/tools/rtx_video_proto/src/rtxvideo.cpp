#include "rtxvideo.h"

#include <nvsdk_ngx_defs.h>
#include <nvsdk_ngx_helpers_truehdr.h>
#include <nvsdk_ngx_helpers_vsr.h>
#include <cstdio>

const char* pixName(Pix p)
{
    switch (p) {
    case Pix::Rgba8:   return "RGBA8";
    case Pix::Rgb10a2: return "RGB10A2";
    case Pix::Rgba16:  return "RGBA16";
    case Pix::Rgba16f: return "RGBA16F";
    }
    return "?";
}

std::string cuError(CUresult r)
{
    if (r == CUDA_SUCCESS) return {};
    const char* s = nullptr;
    cuGetErrorName(r, &s);
    return s ? s : "CUDA error " + std::to_string(int(r));
}

// ---- GPU の画像 ----

static CUarray_format cuFormat(Pix p)
{
    switch (p) {
    case Pix::Rgba8:   return CU_AD_FORMAT_UNSIGNED_INT8;
    case Pix::Rgb10a2: return CU_AD_FORMAT_UNORM_INT_101010_2;
    case Pix::Rgba16:  return CU_AD_FORMAT_UNSIGNED_INT16;
    case Pix::Rgba16f: return CU_AD_FORMAT_HALF;
    }
    return CU_AD_FORMAT_UNSIGNED_INT8;
}

CUresult GpuImage::create(int width, int height, Pix p)
{
    if (arr && w == width && h == height && pix == p) return CUDA_SUCCESS;
    release();

    CUDA_ARRAY3D_DESCRIPTOR d = {};
    d.Width = size_t(width);
    d.Height = size_t(height);
    d.Format = cuFormat(p);
    d.NumChannels = 4;
    d.Flags = CUDA_ARRAY3D_SURFACE_LDST;
    CUresult r = cuArray3DCreate(&arr, &d);
    if (r != CUDA_SUCCESS) { arr = nullptr; return r; }

    CUDA_RESOURCE_DESC res = {};
    res.resType = CU_RESOURCE_TYPE_ARRAY;
    res.res.array.hArray = arr;
    CUDA_TEXTURE_DESC td = {};
    for (auto& m : td.addressMode) m = CU_TR_ADDRESS_MODE_CLAMP;
    td.filterMode = CU_TR_FILTER_MODE_LINEAR;
    td.flags = CU_TRSF_NORMALIZED_COORDINATES;
    r = cuTexObjectCreate(&tex, &res, &td, nullptr);
    if (r == CUDA_SUCCESS) r = cuSurfObjectCreate(&surf, &res);
    if (r != CUDA_SUCCESS) { release(); return r; }
    w = width; h = height; pix = p;
    return CUDA_SUCCESS;
}

void GpuImage::release()
{
    if (surf) cuSurfObjectDestroy(surf);
    if (tex) cuTexObjectDestroy(tex);
    if (arr) cuArrayDestroy(arr);
    arr = nullptr; tex = 0; surf = 0; w = h = 0;
}

CUresult GpuImage::upload(const void* px)
{
    CUDA_MEMCPY2D c = {};
    c.srcMemoryType = CU_MEMORYTYPE_HOST;
    c.srcHost = px;
    c.srcPitch = c.WidthInBytes = size_t(w) * pixBytes(pix);
    c.dstMemoryType = CU_MEMORYTYPE_ARRAY;
    c.dstArray = arr;
    c.Height = size_t(h);
    return cuMemcpy2D(&c);
}

CUresult GpuImage::download(void* px) const
{
    CUDA_MEMCPY2D c = {};
    c.srcMemoryType = CU_MEMORYTYPE_ARRAY;
    c.srcArray = arr;
    c.dstMemoryType = CU_MEMORYTYPE_HOST;
    c.dstHost = px;
    c.dstPitch = c.WidthInBytes = size_t(w) * pixBytes(pix);
    c.Height = size_t(h);
    return cuMemcpy2D(&c);
}

// ---- NGX ----

static std::string ngxError(NVSDK_NGX_Result r)
{
    if (NVSDK_NGX_SUCCEED(r)) return {};
    static const char* names[] = {
        "", "FeatureNotSupported", "PlatformError", "FeatureAlreadyExists", "FeatureNotFound", "InvalidParameter",
        "ScratchBufferTooSmall", "NotInitialized", "UnsupportedInputFormat", "RWFlagMissing", "MissingInput",
        "UnableToInitializeFeature", "OutOfDate", "OutOfGPUMemory", "UnsupportedFormat", "UnableToWriteToAppDataPath",
        "UnsupportedParameter", "Denied", "NotImplemented" };
    const unsigned code = unsigned(r) & 0xFFFFF;
    char hex[32];
    snprintf(hex, sizeof hex, "0x%08X", unsigned(r));
    return code > 0 && code < sizeof names / sizeof names[0] ? std::string(names[code]) + " (" + hex + ")" : hex;
}

static void (*g_log)(const char*) = nullptr;

static void NVSDK_CONV ngxLog(const char* message, NVSDK_NGX_Logging_Level, NVSDK_NGX_Feature)
{
    if (g_log && message) g_log(message);
}

bool RtxVideo::initNgx(const std::wstring& dataDir, void (*log)(const char*), std::string& err)
{
    g_log = log;
    NVSDK_NGX_FeatureCommonInfo info = {};
    info.LoggingInfo.LoggingCallback = ngxLog;
    info.LoggingInfo.MinimumLoggingLevel = NVSDK_NGX_LOGGING_LEVEL_VERBOSE;
    info.LoggingInfo.DisableOtherLoggingSinks = true;
    err = ngxError(NVSDK_NGX_CUDA_Init(0, dataDir.c_str(), &info));
    return err.empty();
}

void RtxVideo::shutdownNgx() { NVSDK_NGX_CUDA_Shutdown(); }

// 使えるかを調べる。使えなければ理由を返す
static std::string checkFeature(NVSDK_NGX_Parameter* par, NVSDK_NGX_Feature id, const std::string& name)
{
    int ok = 0;
    const auto r = par->Get((name + ".Available").c_str(), &ok);
    if (NVSDK_NGX_FAILED(r)) return "Available: " + ngxError(r) + "（DLL が exe の隣に無い？）";
    if (!ok) {
        int old = 0, init = 0;
        unsigned major = 0, minor = 0;
        par->Get((name + ".NeedsUpdatedDriver").c_str(), &old);
        par->Get((name + ".MinDriverVersionMajor").c_str(), &major);
        par->Get((name + ".MinDriverVersionMinor").c_str(), &minor);
        par->Get((name + ".FeatureInitResult").c_str(), &init);
        std::string s = "使えない（" + ngxError(NVSDK_NGX_Result(init)) + "）";
        if (old) s += "。ドライバ " + std::to_string(major) + "." + std::to_string(minor) + " 以降が必要";
        return s;
    }
    size_t scratch = 0;
    const auto rs = NVSDK_NGX_CUDA_GetScratchBufferSize(id, par, &scratch);
    if (NVSDK_NGX_FAILED(rs)) return "GetScratchBufferSize: " + ngxError(rs);
    if (scratch) return "作業用メモリの要求（" + std::to_string(scratch) + " バイト）には未対応";
    return {};
}

void RtxVideo::open(CUcontext ctx, CUstream stream)
{
    close();
    m_vsrErr = ngxError(NVSDK_NGX_CUDA_GetCapabilityParameters(&m_vsrPar));
    if (m_vsrErr.empty()) m_vsrErr = checkFeature(m_vsrPar, NVSDK_NGX_Feature_VSR, "VSR");
    if (m_vsrErr.empty()) {
        NVSDK_NGX_CUDA_VSR_Create_Params c = {};
        c.InCUContext = ctx;
        c.InCUStream = stream;
        m_vsrErr = ngxError(NGX_CUDA_CREATE_VSR(&m_vsr, m_vsrPar, &c));
        if (!m_vsrErr.empty()) m_vsr = nullptr;
    }
    m_hdrErr = ngxError(NVSDK_NGX_CUDA_GetCapabilityParameters(&m_hdrPar));
    if (m_hdrErr.empty()) m_hdrErr = checkFeature(m_hdrPar, NVSDK_NGX_Feature_TrueHDR, "TrueHDR");
    if (m_hdrErr.empty()) {
        NVSDK_NGX_CUDA_TRUEHDR_Create_Params c = {};
        c.InCUContext = ctx;
        c.InCUStream = stream;
        m_hdrErr = ngxError(NGX_CUDA_CREATE_TRUEHDR(&m_hdr, m_hdrPar, &c));
        if (!m_hdrErr.empty()) m_hdr = nullptr;
    }
}

void RtxVideo::close()
{
    if (m_vsr) NVSDK_NGX_CUDA_ReleaseFeature(m_vsr);
    if (m_hdr) NVSDK_NGX_CUDA_ReleaseFeature(m_hdr);
    if (m_vsrPar) NVSDK_NGX_CUDA_DestroyParameters(m_vsrPar);
    if (m_hdrPar) NVSDK_NGX_CUDA_DestroyParameters(m_hdrPar);
    m_vsr = m_hdr = nullptr;
    m_vsrPar = m_hdrPar = nullptr;
}

std::string RtxVideo::vsr(const GpuImage& in, const GpuImage& out, int quality, Box i, Box o)
{
    if (!m_vsr) return "VSR が無い";
    if (!i.w) i = { 0, 0, in.w, in.h };
    if (!o.w) o = { 0, 0, out.w, out.h };
    // 渡すのはハンドルの置き場所（ポインタ）。呼び出しの間だけ残っていればよい
    CUtexObject  src = in.tex;
    CUsurfObject dst = out.surf;
    NVSDK_NGX_CUDA_VSR_Eval_Params e = {};
    e.pInput = &src;
    e.pOutput = &dst;
    e.InputSubrectBase = { unsigned(i.x), unsigned(i.y) };
    e.InputSubrectSize = { unsigned(i.w), unsigned(i.h) };
    e.OutputSubrectBase = { unsigned(o.x), unsigned(o.y) };
    e.OutputSubrectSize = { unsigned(o.w), unsigned(o.h) };
    e.QualityLevel = NVSDK_NGX_VSR_QualityLevel(quality);
    return ngxError(NGX_CUDA_EVALUATE_VSR(m_vsr, m_vsrPar, &e));
}

std::string RtxVideo::trueHdr(const GpuImage& in, const GpuImage& out, const HdrParams& p)
{
    if (!m_hdr) return "TrueHDR が無い";
    CUtexObject  src = in.tex;
    CUsurfObject dst = out.surf;
    NVSDK_NGX_CUDA_TRUEHDR_Eval_Params e = {};
    e.pInput = &src;
    e.pOutput = &dst;
    e.InputSubrectBR = { unsigned(in.w), unsigned(in.h) };       // こちらは大きさではなく右下の位置（左上は 0, 0）
    e.OutputSubrectBR = { unsigned(out.w), unsigned(out.h) };
    e.Contrast = unsigned(p.contrast);
    e.Saturation = unsigned(p.saturation);
    e.MiddleGray = unsigned(p.middleGray);
    e.MaxLuminance = unsigned(p.maxNits);
    return ngxError(NGX_CUDA_EVALUATE_TRUEHDR(m_hdr, m_hdrPar, &e));
}
