// RTX Video SDK の試作。超解像（VSR）と AI HDR（TrueHDR）の時間・VRAM・画質・性質を測り、結果を exe の隣の result に書く。
// 使い方は README.md
#include "media.h"
#include "rtxvideo.h"
#include "sdr2hdr.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwctype>
#include <filesystem>
#include <functional>
#include <memory>
#include <thread>

#include <exception>
#include <mutex>

#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#include <dbghelp.h>
#endif

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

static double msSince(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

static FILE* g_report = nullptr;

// 画面へ。Qt Creator などに取り込まれているときは、日本語 Windows の文字コードに直す
static void show(const char* utf8)
{
#ifdef _WIN32
    if (GetFileType(GetStdHandle(STD_OUTPUT_HANDLE)) != FILE_TYPE_CHAR) {
        std::vector<wchar_t> w(strlen(utf8) + 1);
        MultiByteToWideChar(CP_UTF8, 0, utf8, -1, w.data(), int(w.size()));
        std::vector<char> a(w.size() * 2 + 1);
        WideCharToMultiByte(CP_ACP, 0, w.data(), -1, a.data(), int(a.size()), nullptr, nullptr);
        fputs(a.data(), stdout);
        fflush(stdout);
        return;
    }
#endif
    fputs(utf8, stdout);
    fflush(stdout);
}

static void say(const char* f, ...)
{
    char b[2048];
    va_list a;
    va_start(a, f);
    vsnprintf(b, sizeof b, f, a);
    va_end(a);
    show(b);
    if (g_report) { fputs(b, g_report); fflush(g_report); }
}

// ---- 落ちたときの記録 ----

static const char* g_step = "";             // 今していること
static FILE*       g_ngxLog = nullptr;

static void logNgx(const char* s)
{
    static std::mutex m;
    std::lock_guard<std::mutex> lock(m);
    if (!g_ngxLog) return;
    fputs(s, g_ngxLog);
    if (const size_t n = strlen(s); n && s[n - 1] != '\n') fputc('\n', g_ngxLog);
    fflush(g_ngxLog);
}

#ifdef _WIN32
static LONG WINAPI onCrash(EXCEPTION_POINTERS* x)
{
    static bool busy = false;
    if (busy) TerminateProcess(GetCurrentProcess(), 99);
    busy = true;
    say("  ** 落ちた: コード 0x%08lX、していたこと: %s\n", x->ExceptionRecord->ExceptionCode, g_step);
    if (x->ExceptionRecord->ExceptionCode == EXCEPTION_ACCESS_VIOLATION)
        say("     番地 0x%llX を%s\n", (unsigned long long)x->ExceptionRecord->ExceptionInformation[1],
            x->ExceptionRecord->ExceptionInformation[0] == 1 ? "書こうとした" : "読もうとした（または実行）");
    const HANDLE p = GetCurrentProcess();
    SymSetOptions(SYMOPT_UNDNAME | SYMOPT_LOAD_LINES);
    SymInitialize(p, nullptr, TRUE);
    CONTEXT c = *x->ContextRecord;
    STACKFRAME64 f = {};
    f.AddrPC.Offset = c.Rip;
    f.AddrFrame.Offset = c.Rbp;
    f.AddrStack.Offset = c.Rsp;
    f.AddrPC.Mode = f.AddrFrame.Mode = f.AddrStack.Mode = AddrModeFlat;
    for (int i = 0; i < 30 && StackWalk64(IMAGE_FILE_MACHINE_AMD64, p, GetCurrentThread(), &f, &c, nullptr,
                                          SymFunctionTableAccess64, SymGetModuleBase64, nullptr); ++i) {
        const DWORD64 a = f.AddrPC.Offset, base = SymGetModuleBase64(p, a);
        char mod[MAX_PATH] = "?";
        if (base) GetModuleFileNameA(HMODULE(base), mod, MAX_PATH);
        const char* s = strrchr(mod, '\\');
        alignas(SYMBOL_INFO) char buf[sizeof(SYMBOL_INFO) + 256] = {};
        auto* sym = reinterpret_cast<SYMBOL_INFO*>(buf);
        sym->SizeOfStruct = sizeof(SYMBOL_INFO);
        sym->MaxNameLen = 255;
        DWORD64 off = 0;
        const bool named = SymFromAddr(p, a, &off, sym);
        say("     %2d %s+0x%llX %s\n", i, s ? s + 1 : mod, (unsigned long long)(a - base), named ? sym->Name : "");
    }
    TerminateProcess(p, 99);
    return EXCEPTION_EXECUTE_HANDLER;
}
#endif

static void onTerminate()
{
    std::string what = "?";
    try { if (auto e = std::current_exception()) std::rethrow_exception(e); }
    catch (const std::exception& e) { what = e.what(); }
    catch (...) {}
    say("  ** 例外で止まった: %s、していたこと: %s\n", what.c_str(), g_step);
    std::_Exit(98);
}

// ---- GPU 1 台分 ----

// SDK に渡すもの。どれが動くかは、はじめに子プロセスで試して決める（落ちても本体の計測に響かないように）
enum class Pass { PrimaryCtx, Stream, OwnCtx, Both, Count };
static const char* const kPassName[] = { "主コンテキスト", "ストリーム", "自分で作ったコンテキスト", "主コンテキストとストリーム" };


struct Gpu {
    CUdevice  dev = 0;
    CUcontext ctx = nullptr;
    CUstream  stream = nullptr;         // SDK に渡したストリーム。渡していなければ null（既定のストリーム）
    bool      own = false;              // ctx を自分で作った
    RtxVideo  rtx;
    std::string name;

    void use() const { cuCtxSetCurrent(ctx); }
    static double usedMB()
    {
        size_t f = 0, t = 0;
        cuMemGetInfo(&f, &t);
        return double(t - f) / 1048576.0;
    }
};

struct Timing {
    std::string err;
    double gpuAvg = 0, gpuMax = 0;      // ストリームに積んだ仕事の時間
    double callAvg = 0;                 // 呼び出しが戻るまで（CPU）
    double allAvg = 0;                  // 呼んでから GPU が終わるまで
};

// 1 回ずつ終わりを待って測る。はじめの warm 回は数えない（GPU のクロックが上がるまで）
static Timing measure(const Gpu& g, const std::function<std::string()>& run, int warm = 20, int count = 60)
{
    Timing t;
    CUevent a = nullptr, b = nullptr;
    cuEventCreate(&a, CU_EVENT_DEFAULT);
    cuEventCreate(&b, CU_EVENT_DEFAULT);
    for (int i = 0; i < warm + count; ++i) {
        const auto t0 = Clock::now();
        cuEventRecord(a, g.stream);
        t.err = run();
        const double call = msSince(t0);
        cuEventRecord(b, g.stream);
        const CUresult r = cuCtxSynchronize();
        const double all = msSince(t0);
        if (t.err.empty() && r != CUDA_SUCCESS) t.err = cuError(r);
        if (!t.err.empty()) break;
        if (i < warm) continue;
        float ms = 0;
        cuEventElapsedTime(&ms, a, b);
        t.gpuAvg += double(ms) / count;
        t.gpuMax = std::max(t.gpuMax, double(ms));
        t.callAvg += call / count;
        t.allAvg += all / count;
    }
    cuEventDestroy(a);
    cuEventDestroy(b);
    return t;
}

// ---- 画像 ----

// 細かい線・階調・文字のような形の入った絵（動画を渡さないとき、性質を調べるとき）
static void makePattern(Image& im, int w, int h, int seed)
{
    im.resize(w, h);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            uint8_t* p = &im.px[(size_t(y) * w + x) * 4];
            const double u = double(x) / w, v = double(y) / h;
            const double dx = x - w * (0.3 + 0.1 * seed), dy = y - h * 0.5;
            const double ring = 0.5 + 0.5 * std::sin((dx * dx + dy * dy) / (w * 1.5));
            const bool cell = ((x / 24 + y / 24 + seed) & 1) != 0;
            p[0] = uint8_t(255 * (u < 0.6 ? ring : v));
            p[1] = uint8_t(255 * (u < 0.6 ? ring * v : u));
            p[2] = uint8_t(u < 0.6 ? 255 * u : (cell ? 210 : 60));
            p[3] = 255;
        }
}

static uint16_t toHalf(float f)
{
    if (f <= 0) return 0;
    int e = 0;
    const float m = std::frexp(f, &e);              // f = m * 2^e、m は 0.5〜1
    if (e < -13) return uint16_t(std::lround(std::ldexp(f, 24)));
    return uint16_t(((e + 14) << 10) + std::lround((m * 2 - 1) * 1024));
}

static float fromHalf(uint16_t h)
{
    const int e = (h >> 10) & 31, m = h & 1023;
    const float v = e ? std::ldexp(float(1024 + m), e - 25) : std::ldexp(float(m), -24);
    return h & 0x8000 ? -v : v;
}

// RGBA8 → 別の形式の画素
static std::vector<uint8_t> packAs(const Image& im, Pix p)
{
    const size_t n = size_t(im.w) * im.h;
    std::vector<uint8_t> o(n * pixBytes(p));
    if (p == Pix::Rgba8) return im.px;
    auto* o32 = reinterpret_cast<uint32_t*>(o.data());
    auto* o16 = reinterpret_cast<uint16_t*>(o.data());
    for (size_t i = 0; i < n; ++i) {
        const uint8_t* s = &im.px[i * 4];
        if (p == Pix::Rgb10a2) {
            const auto t = [](int v) { return uint32_t((v * 1023 + 127) / 255); };
            o32[i] = t(s[0]) | t(s[1]) << 10 | t(s[2]) << 20 | 3u << 30;
        } else {
            for (int c = 0; c < 4; ++c) o16[i * 4 + c] = p == Pix::Rgba16 ? uint16_t(s[c] * 257) : toHalf(s[c] / 255.0f);
        }
    }
    return o;
}

// 画素 1 つを 0〜1 の RGB で（RGBA16F はそのままの値）
static void pixelAt(const std::vector<uint8_t>& d, int w, Pix p, int x, int y, float rgb[3])
{
    const size_t i = size_t(y) * w + x;
    if (p == Pix::Rgba8) {
        for (int c = 0; c < 3; ++c) rgb[c] = d[i * 4 + c] / 255.0f;
    } else if (p == Pix::Rgb10a2) {
        uint32_t v;
        memcpy(&v, &d[i * 4], 4);
        for (int c = 0; c < 3; ++c) rgb[c] = float((v >> (10 * c)) & 1023) / 1023.0f;
    } else {
        uint16_t v[4];
        memcpy(v, &d[i * 8], 8);
        for (int c = 0; c < 3; ++c) rgb[c] = p == Pix::Rgba16 ? v[c] / 65535.0f : fromHalf(v[c]);
    }
}

static double pqToNits(double v)
{
    const double p = std::pow(std::clamp(v, 0.0, 1.0), 1.0 / 78.84375);
    return 10000.0 * std::pow(std::max(p - 0.8359375, 0.0) / (18.8515625 - 18.6875 * p), 1.0 / 0.1593017578125);
}

struct Diff { double avg = 0; double max = 0; };

// 範囲の中の RGB の差（8bit の段で）
static Diff diffIn(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, int w, Pix pa, Pix pb, Box r)
{
    Diff d;
    for (int y = r.y; y < r.y + r.h; ++y)
        for (int x = r.x; x < r.x + r.w; ++x) {
            float p[3], q[3];
            pixelAt(a, w, pa, x, y, p);
            pixelAt(b, w, pb, x, y, q);
            for (int c = 0; c < 3; ++c) {
                const double e = std::fabs(p[c] - q[c]) * 255.0;
                d.avg += e;
                d.max = std::max(d.max, e);
            }
        }
    d.avg /= std::max(1.0, 3.0 * r.w * r.h);
    return d;
}

// ---- 1. 環境 ----

static void showModules()
{
#ifdef _WIN32
    HMODULE m[1024];
    DWORD need = 0;
    if (!EnumProcessModules(GetCurrentProcess(), m, sizeof m, &need)) return;
    for (DWORD i = 0; i < std::min<DWORD>(need / sizeof(HMODULE), 1024); ++i) {
        wchar_t path[MAX_PATH * 2] = {};
        GetModuleFileNameW(m[i], path, MAX_PATH * 2);
        std::wstring low = path;
        std::transform(low.begin(), low.end(), low.begin(), towlower);
        // NGX が更新版を使うときは、別の名前（.bin など）・別の場所になる
        if (low.find(L"ngx") == std::wstring::npos) continue;
        std::string ver = "?";
        DWORD dummy = 0;
        if (const DWORD n = GetFileVersionInfoSizeW(path, &dummy)) {
            std::vector<uint8_t> buf(n);
            VS_FIXEDFILEINFO* f = nullptr;
            UINT len = 0;
            if (GetFileVersionInfoW(path, 0, n, buf.data()) && VerQueryValueW(buf.data(), L"\\", reinterpret_cast<void**>(&f), &len) && f)
                ver = std::to_string(HIWORD(f->dwFileVersionMS)) + "." + std::to_string(LOWORD(f->dwFileVersionMS)) + "." +
                      std::to_string(HIWORD(f->dwFileVersionLS)) + "." + std::to_string(LOWORD(f->dwFileVersionLS));
        }
        say("  DLL %s（%s）\n", fs::path(path).u8string().c_str(), ver.c_str());
    }
#endif
}

static bool openGpus(std::vector<std::unique_ptr<Gpu>>& gpus, const fs::path& dir, Pass pass)
{
    g_step = "GPU を開く";
    int count = 0;
    cuInit(0);
    cuDeviceGetCount(&count);
    for (int i = 0; i < count; ++i) {
        auto g = std::make_unique<Gpu>();
        char n[200] = {};
        cuDeviceGet(&g->dev, i);
        cuDeviceGetName(n, sizeof n, g->dev);
        g->name = n;
        g->own = pass == Pass::OwnCtx;
        const CUresult r = g->own ? cuCtxCreate(&g->ctx, nullptr, 0, g->dev) : cuDevicePrimaryCtxRetain(&g->ctx, g->dev);
        if (r != CUDA_SUCCESS) { say("  GPU%d %s: %s\n", i, n, cuError(r).c_str()); continue; }
        g->use();
        if (pass == Pass::Stream || pass == Pass::Both) cuStreamCreate(&g->stream, CU_STREAM_DEFAULT);
        gpus.push_back(std::move(g));
    }
    if (gpus.empty()) return false;

    gpus[0]->use();
    std::error_code ec;
    fs::create_directories(dir / "ngx", ec);
    std::string err;
    g_step = "NGX の初期化";
    if (!RtxVideo::initNgx((dir / "ngx").wstring(), logNgx, err)) { say("  NGX を始められない: %s\n", err.c_str()); return false; }

    // 全部の GPU で同時に開いたままにする（本体ではマルチ GPU で使うため）
    for (size_t i = 0; i < gpus.size(); ++i) {
        Gpu& g = *gpus[i];
        g.use();
        const double m0 = Gpu::usedMB();
        const auto t0 = Clock::now();
        g_step = i ? "2 台目以降の GPU で機能を作る" : "1 台目の GPU で機能を作る";
        g.rtx.open(pass == Pass::Stream ? nullptr : g.ctx, g.stream);
        const double ms = msSince(t0);
        say("  GPU%zu %s: VSR %s / TrueHDR %s（作成 %.0f ms、VRAM %+.0f MB）\n", i, g.name.c_str(),
            g.rtx.hasVsr() ? "OK" : g.rtx.vsrError().c_str(), g.rtx.hasHdr() ? "OK" : g.rtx.hdrError().c_str(),
            ms, Gpu::usedMB() - m0);
    }
    return gpus[0]->rtx.hasVsr() || gpus[0]->rtx.hasHdr();
}

static void closeGpus(std::vector<std::unique_ptr<Gpu>>& gpus)
{
    g_step = "片付け";
    for (auto& g : gpus) { g->use(); g->rtx.close(); }
    if (!gpus.empty()) RtxVideo::shutdownNgx();
    for (auto& g : gpus) {
        g->use();
        if (g->stream) cuStreamDestroy(g->stream);
        if (g->own) cuCtxDestroy(g->ctx);
        else cuDevicePrimaryCtxRelease(g->dev);
    }
    gpus.clear();
}

// 子プロセス: この渡し方で、全部の GPU で 1 回ずつ動くか
static int probe(const fs::path& dir, Pass pass)
{
    say("  ・%sを渡す\n", kPassName[int(pass)]);
    std::vector<std::unique_ptr<Gpu>> gpus;
    bool ok = openGpus(gpus, dir, pass);
    for (size_t i = 0; ok && i < gpus.size(); ++i) {
        Gpu& g = *gpus[i];
        g.use();
        Image im;
        makePattern(im, 640, 360, 0);
        GpuImage in, big, hdr;
        std::string e = cuError(in.create(im.w, im.h, Pix::Rgba8));
        if (e.empty()) e = cuError(in.upload(im.px.data()));
        if (e.empty()) e = cuError(big.create(im.w * 2, im.h * 2, Pix::Rgba8));
        if (e.empty() && g.rtx.hasVsr()) {
            g_step = "VSR を 1 回動かす";
            e = g.rtx.vsr(in, big, 4);
            if (e.empty()) e = cuError(cuCtxSynchronize());
            say("    GPU%zu VSR: %s\n", i, e.empty() ? "動いた" : e.c_str());
            ok = ok && e.empty();
        }
        e = cuError(hdr.create(im.w, im.h, Pix::Rgb10a2));
        if (e.empty() && g.rtx.hasHdr()) {
            g_step = "TrueHDR を 1 回動かす";
            e = g.rtx.trueHdr(in, hdr, {});
            if (e.empty()) e = cuError(cuCtxSynchronize());
        }
        if (g.rtx.hasHdr()) say("    GPU%zu TrueHDR: %s\n", i, e.empty() ? "動いた" : e.c_str());
        ok = ok && e.empty();
    }
    closeGpus(gpus);
    return ok ? 0 : 1;
}

// 自分をもう 1 つ起動して待つ。戻り値は終了コード
static int runSelf(const fs::path& exe, const std::string& arg)
{
#ifdef _WIN32
    std::wstring cmd = L"\"" + exe.wstring() + L"\" " + std::wstring(arg.begin(), arg.end());
    STARTUPINFOW si = {};
    si.cb = sizeof si;
    PROCESS_INFORMATION pi = {};
    if (!CreateProcessW(exe.c_str(), cmd.data(), nullptr, nullptr, TRUE, 0, nullptr, nullptr, &si, &pi)) return -1;
    DWORD code = 1;
    WaitForSingleObject(pi.hProcess, INFINITE);
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return int(code);
#else
    return std::system((exe.string() + " " + arg).c_str());
#endif
}

// 動く渡し方を探す。無ければ Count
static Pass findPass(const fs::path& exe)
{
    say("== 1. 環境\n");
    int ver = 0, count = 0;
    const CUresult r = cuInit(0);
    if (r != CUDA_SUCCESS) { say("  CUDA が使えない: %s\n", cuError(r).c_str()); return Pass::Count; }
    cuDriverGetVersion(&ver);
    cuDeviceGetCount(&count);
    say("  CUDA ドライバ %d.%d、GPU %d 台\n", ver / 1000, ver % 1000 / 10, count);
    Pass found = Pass::Count;
    for (int i = 0; i < int(Pass::Count); ++i) {
        const int code = runSelf(exe, "--probe " + std::to_string(i));
        if (code) say("    だめ（終了コード 0x%X）\n", unsigned(code));
        else if (found == Pass::Count) found = Pass(i);
    }
    if (found == Pass::Count) say("  動く渡し方が無い\n");
    else say("  この後は「%s」で測る\n", kPassName[int(found)]);
    return found;
}

// ---- 2. 使える画素の形式 ----

static void testFormats(Gpu& g)
{
    say("== 2. 画素の形式（RGBA8 → RGBA8 の結果との差。8bit の段で 平均 / 最大）\n");
    g.use();
    const Pix all[] = { Pix::Rgba8, Pix::Rgb10a2, Pix::Rgba16, Pix::Rgba16f };
    Image im;
    makePattern(im, 960, 540, 0);
    const int W = 1920, H = 1080;
    std::vector<uint8_t> base;
    if (g.rtx.hasVsr())
        for (Pix pi : all)
            for (Pix po : all) {
                GpuImage in, out;
                CUresult r = in.create(im.w, im.h, pi);
                if (r == CUDA_SUCCESS) r = out.create(W, H, po);
                if (r == CUDA_SUCCESS) r = in.upload(packAs(im, pi).data());
                if (r != CUDA_SUCCESS) { say("  VSR %-7s → %-7s: %s\n", pixName(pi), pixName(po), cuError(r).c_str()); continue; }
                const std::string e = g.rtx.vsr(in, out, 4);
                const CUresult s = cuCtxSynchronize();
                std::vector<uint8_t> d(size_t(W) * H * pixBytes(po));
                if (e.empty() && s == CUDA_SUCCESS) r = out.download(d.data());
                if (!e.empty() || s != CUDA_SUCCESS || r != CUDA_SUCCESS) {
                    say("  VSR %-7s → %-7s: %s\n", pixName(pi), pixName(po), !e.empty() ? e.c_str() : cuError(s ? s : r).c_str());
                    continue;
                }
                if (base.empty()) base = d;
                const Diff v = diffIn(base, d, W, Pix::Rgba8, po, { 0, 0, W, H });
                say("  VSR %-7s → %-7s: OK  %.2f / %.1f\n", pixName(pi), pixName(po), v.avg, v.max);
            }
    if (g.rtx.hasHdr())
        for (Pix pi : all)
            for (Pix po : { Pix::Rgb10a2, Pix::Rgba16, Pix::Rgba16f }) {
                GpuImage in, out;
                CUresult r = in.create(im.w, im.h, pi);
                if (r == CUDA_SUCCESS) r = out.create(im.w, im.h, po);
                if (r == CUDA_SUCCESS) r = in.upload(packAs(im, pi).data());
                std::string e = cuError(r);
                if (e.empty()) e = g.rtx.trueHdr(in, out, {});
                if (e.empty()) e = cuError(cuCtxSynchronize());
                std::vector<uint8_t> d(size_t(im.w) * im.h * pixBytes(po));
                if (e.empty()) e = cuError(out.download(d.data()));
                float hi = 0;
                for (int y = 0; e.empty() && y < im.h; y += 3)
                    for (int x = 0; x < im.w; x += 3) {
                        float c[3];
                        pixelAt(d, im.w, po, x, y, c);
                        hi = std::max({ hi, c[0], c[1], c[2] });
                    }
                if (e.empty()) say("  HDR %-7s → %-7s: OK  いちばん大きい値 %.3f\n", pixName(pi), pixName(po), hi);
                else           say("  HDR %-7s → %-7s: %s\n", pixName(pi), pixName(po), e.c_str());
            }
    say("\n");
}

// ---- 3. 時間と VRAM ----

struct Size { int w, h; };

static void printTiming(const Timing& t, double mb)
{
    if (!t.err.empty()) say("%s\n", t.err.c_str());
    else say("GPU %6.2f ms（最大 %6.2f）  全体 %6.2f ms  呼び出し %5.2f ms  VRAM %+.0f MB\n", t.gpuAvg, t.gpuMax, t.allAvg, t.callAvg, mb);
}

static void testSpeed(Gpu& g, size_t index, bool brief)
{
    say("== 3. 時間と VRAM（GPU%zu。VRAM は入出力の画像を除いた増え方）\n", index);
    g.use();
    struct Case { Size in, out; };
    std::vector<Case> cs = {
        { { 1280, 720 }, { 3840, 2160 } },   { { 1920, 1080 }, { 3840, 2160 } },   { { 1920, 1080 }, { 7680, 4320 } },
        { { 3840, 2160 }, { 3840, 2160 } },  { { 3840, 2160 }, { 7680, 4320 } },   { { 3840, 2160 }, { 11520, 6480 } },
        { { 7680, 4320 }, { 7680, 4320 } },  { { 7680, 4320 }, { 15360, 8640 } } };
    if (brief) cs = { { { 1920, 1080 }, { 3840, 2160 } }, { { 3840, 2160 }, { 7680, 4320 } } };

    const auto fill = [](GpuImage& to) {                       // 絵の中身で時間が変わるかもしれないので、細かい絵を入れる
        Image s;
        makePattern(s, to.w, to.h, 0);
        return to.upload(packAs(s, to.pix).data());
    };
    if (g.rtx.hasVsr())
        for (const Case& c : cs) {
            GpuImage in, out;
            CUresult r = in.create(c.in.w, c.in.h, Pix::Rgba8);
            if (r == CUDA_SUCCESS) r = out.create(c.out.w, c.out.h, Pix::Rgba8);
            if (r == CUDA_SUCCESS) r = fill(in);
            if (r != CUDA_SUCCESS) { say("  VSR %dx%d → %dx%d: %s\n", c.in.w, c.in.h, c.out.w, c.out.h, cuError(r).c_str()); continue; }
            for (int q : brief ? std::vector<int>{ 4 } : std::vector<int>{ 1, 2, 3, 4 }) {
                const double m0 = Gpu::usedMB();
                const Timing t = measure(g, [&] { return g.rtx.vsr(in, out, q); });
                say("  VSR %5dx%-4d → %5dx%-4d 品質 %d: ", c.in.w, c.in.h, c.out.w, c.out.h, q);
                printTiming(t, Gpu::usedMB() - m0);
                if (!t.err.empty()) break;
            }
        }
    if (g.rtx.hasHdr())
        for (const Size s : brief ? std::vector<Size>{ { 3840, 2160 } }
                                  : std::vector<Size>{ { 1920, 1080 }, { 3840, 2160 }, { 7680, 4320 }, { 11520, 6480 }, { 15360, 8640 } }) {
            GpuImage in, out;
            CUresult r = in.create(s.w, s.h, Pix::Rgba8);
            if (r == CUDA_SUCCESS) r = out.create(s.w, s.h, Pix::Rgb10a2);
            if (r == CUDA_SUCCESS) r = fill(in);
            say("  HDR %5dx%-4d                      : ", s.w, s.h);
            if (r != CUDA_SUCCESS) { say("%s\n", cuError(r).c_str()); continue; }
            const double m0 = Gpu::usedMB();
            const Timing t = measure(g, [&] { return g.rtx.trueHdr(in, out, {}); });
            printTiming(t, Gpu::usedMB() - m0);
        }
    say("\n");
}

// ---- 4. 性質（本体への組み込み方を決めるため）----

static void testNature(Gpu& g)
{
    say("== 4. 性質\n");
    g.use();
    const int w = 1920, h = 1080, W = w * 2, H = h * 2;
    Image a, b;
    makePattern(a, w, h, 0);
    makePattern(b, w, h, 3);
    const Box whole = { 0, 0, W, H };

    if (g.rtx.hasVsr()) {
        GpuImage ia, ib, o;
        std::string e = cuError(ia.create(w, h, Pix::Rgba8));
        if (e.empty()) e = cuError(ib.create(w, h, Pix::Rgba8));
        if (e.empty()) e = cuError(o.create(W, H, Pix::Rgba8));
        if (e.empty()) { ia.upload(a.px.data()); ib.upload(b.px.data()); }
        std::vector<uint8_t> first(size_t(W) * H * 4), again(first.size()), part(first.size());
        const auto run = [&](const GpuImage& i, std::vector<uint8_t>* d, Box bi, Box bo) {
            if (!e.empty()) return;
            e = g.rtx.vsr(i, o, 4, bi, bo);
            if (e.empty()) e = cuError(cuCtxSynchronize());
            if (e.empty() && d) e = cuError(o.download(d->data()));
        };
        // 前のコマの影響があるか（あるとシーク・逆再生・タイルごとの処理で困る）
        run(ia, &first, {}, {});
        for (int i = 0; i < 5; ++i) run(ib, nullptr, {}, {});
        run(ia, &again, {}, {});
        if (e.empty()) {
            const Diff d = diffIn(first, again, W, Pix::Rgba8, Pix::Rgba8, whole);
            say("  VSR 同じ絵を、別の絵の後にもう一度: 差 %.3f / %.0f（0 なら前のコマに影響されない）\n", d.avg, d.max);
        }
        // 一部だけを処理したとき、全体を処理した結果と同じか（見えている所だけ処理できるか）
        const Box bi = { 480, 270, 960, 540 }, bo = { 960, 540, 1920, 1080 };
        run(ia, &part, bi, bo);
        for (int m : { 0, 8, 32, 64 }) {
            if (!e.empty()) break;
            const Diff d = diffIn(first, part, W, Pix::Rgba8, Pix::Rgba8, { bo.x + m, bo.y + m, bo.w - 2 * m, bo.h - 2 * m });
            say("  VSR 一部だけ処理した結果と全体の結果: 端から %2d 画素を除いて 差 %.3f / %.0f\n", m, d.avg, d.max);
        }
        // 倍率が整数でないとき・縮小
        for (const Size s : { Size{ 2500, 1406 }, Size{ 1440, 810 } }) {
            GpuImage o2;
            std::string e2 = cuError(o2.create(s.w, s.h, Pix::Rgba8));
            if (e2.empty()) e2 = g.rtx.vsr(ia, o2, 4);
            if (e2.empty()) e2 = cuError(cuCtxSynchronize());
            say("  VSR 1920x1080 → %dx%d: %s\n", s.w, s.h, e2.empty() ? "OK" : e2.c_str());
        }
        if (!e.empty()) say("  VSR: %s\n", e.c_str());
    }

    if (g.rtx.hasHdr()) {
        // 灰色と原色の升目 → 出てくる明るさ
        Image c;
        c.resize(w, h);
        const int grays[] = { 0, 16, 32, 64, 96, 128, 160, 192, 224, 240, 255 };
        const int cols[][3] = { { 255, 0, 0 }, { 0, 255, 0 }, { 0, 0, 255 }, { 255, 255, 0 }, { 0, 255, 255 }, { 255, 0, 255 },
                                { 200, 140, 110 }, { 128, 0, 0 }, { 0, 128, 0 }, { 0, 0, 128 }, { 255, 128, 128 } };
        const int n = 11, cw = w / n;
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                const int k = std::min(x / cw, n - 1);
                uint8_t* p = &c.px[(size_t(y) * w + x) * 4];
                for (int i = 0; i < 3; ++i) p[i] = uint8_t(y < h / 2 ? grays[k] : cols[k][i]);
                p[3] = 255;
            }
        GpuImage in, o10, o16;
        std::string e = cuError(in.create(w, h, Pix::Rgba8));
        if (e.empty()) e = cuError(o10.create(w, h, Pix::Rgb10a2));
        if (e.empty()) e = cuError(o16.create(w, h, Pix::Rgba16f));
        if (e.empty()) e = cuError(in.upload(c.px.data()));
        for (int nits : { 1000, 400 }) {
            HdrParams p;
            p.maxNits = nits;
            std::vector<uint8_t> d10(size_t(w) * h * 4), d16(size_t(w) * h * 8);
            if (e.empty()) e = g.rtx.trueHdr(in, o10, p);
            if (e.empty()) e = g.rtx.trueHdr(in, o16, p);
            if (e.empty()) e = cuError(cuCtxSynchronize());
            if (e.empty()) e = cuError(o10.download(d10.data()));
            if (e.empty()) e = cuError(o16.download(d16.data()));
            if (!e.empty()) break;
            say("  HDR 最大 %d nit のときの出力（升目の真ん中。10bit は PQ とみなした nit、16F は値そのまま）\n", nits);
            for (int row = 0; row < 2; ++row)
                for (int k = 0; k < n; ++k) {
                    float t[3], f[3];
                    const int x = k * cw + cw / 2, y = row * h / 2 + h / 4;
                    pixelAt(d10, w, Pix::Rgb10a2, x, y, t);
                    pixelAt(d16, w, Pix::Rgba16f, x, y, f);
                    const int* s = row ? cols[k] : nullptr;
                    say("    %3d %3d %3d → 10bit %7.1f %7.1f %7.1f   16F %8.3f %8.3f %8.3f\n", s ? s[0] : grays[k], s ? s[1] : grays[k],
                        s ? s[2] : grays[k], pqToNits(t[0]), pqToNits(t[1]), pqToNits(t[2]), f[0], f[1], f[2]);
                }
        }
        // 前のコマの影響
        GpuImage ia, ib, o;
        if (e.empty()) e = cuError(ia.create(w, h, Pix::Rgba8));
        if (e.empty()) e = cuError(ib.create(w, h, Pix::Rgba8));
        if (e.empty()) e = cuError(o.create(w, h, Pix::Rgb10a2));
        if (e.empty()) { ia.upload(a.px.data()); ib.upload(b.px.data()); }
        std::vector<uint8_t> d1(size_t(w) * h * 4), d2(d1.size());
        if (e.empty()) e = g.rtx.trueHdr(ia, o, {});
        if (e.empty()) e = cuError(cuCtxSynchronize());
        if (e.empty()) e = cuError(o.download(d1.data()));
        for (int i = 0; i < 5 && e.empty(); ++i) e = g.rtx.trueHdr(ib, o, {});
        if (e.empty()) e = g.rtx.trueHdr(ia, o, {});
        if (e.empty()) e = cuError(cuCtxSynchronize());
        if (e.empty()) e = cuError(o.download(d2.data()));
        if (e.empty()) {
            const Diff d = diffIn(d1, d2, w, Pix::Rgb10a2, Pix::Rgb10a2, { 0, 0, w, h });
            say("  HDR 同じ絵を、別の絵の後にもう一度: 差 %.3f / %.1f（0 なら前のコマに影響されない）\n", d.avg, d.max);
        } else {
            say("  HDR: %s\n", e.c_str());
        }
    }
    say("\n");
}

// ---- 5. 画質 ----

using Luma = std::vector<uint8_t>;

static Luma lumaOf(const Image& im)
{
    Luma o(size_t(im.w) * im.h);
    for (size_t i = 0; i < o.size(); ++i) {
        const uint8_t* p = &im.px[i * 4];
        o[i] = uint8_t((p[0] * 54 + p[1] * 183 + p[2] * 19 + 128) >> 8);
    }
    return o;
}

// 正解との近さ。ちらつきは、前のコマからの変わり方が正解とどれだけ違うか
struct Score {
    double mse = 0, ssim = 0, flicker = 0;
    int frames = 0, pairs = 0;
    Luma prev;

    void add(const Luma& t, const Luma& tPrev, Luma v, int w, int h)
    {
        double e = 0, s = 0;
        int blocks = 0;
        for (int y = 0; y + 8 <= h; y += 8)
            for (int x = 0; x + 8 <= w; x += 8) {
                int sa = 0, sb = 0, aa = 0, bb = 0, ab = 0;
                for (int j = 0; j < 8; ++j)
                    for (int i = 0; i < 8; ++i) {
                        const size_t k = size_t(y + j) * w + x + i;
                        const int p = t[k], q = v[k];
                        sa += p; sb += q; aa += p * p; bb += q * q; ab += p * q;
                    }
                e += aa + bb - 2 * ab;
                const double ma = sa / 64.0, mb = sb / 64.0;
                const double va = aa / 64.0 - ma * ma, vb = bb / 64.0 - mb * mb, c = ab / 64.0 - ma * mb;
                s += (2 * ma * mb + 6.5025) * (2 * c + 58.5225) / ((ma * ma + mb * mb + 6.5025) * (va + vb + 58.5225));
                ++blocks;
            }
        mse += e / (blocks * 64.0);
        ssim += s / blocks;
        ++frames;
        if (!prev.empty() && !tPrev.empty()) {
            double f = 0;
            for (size_t k = 0; k < v.size(); ++k) f += std::abs((v[k] - prev[k]) - (t[k] - tPrev[k]));
            flicker += f / double(v.size());
            ++pairs;
        }
        prev = std::move(v);
    }
};

static double detail(const Image& im, int x0, int y0, int n)
{
    double s = 0;
    for (int y = y0; y < y0 + n; y += 2)
        for (int x = x0; x < x0 + n - 1; x += 2) {
            const uint8_t* p = &im.px[(size_t(y) * im.w + x) * 4];
            s += std::abs(p[1] - p[5]) + std::abs(p[0] - p[4]);
        }
    return s;
}

// 同じ場所を切り出して横に並べる（上: いちばん細かい所、下: 真ん中）
static std::string saveStrip(const fs::path& path, const std::vector<const Image*>& v, const Image& ref)
{
    const int n = std::min({ 480, ref.w, ref.h }), gap = 8;
    int bx = 0, by = 0;
    double best = -1;
    for (int y = 0; y + n <= ref.h; y += n / 2)
        for (int x = 0; x + n <= ref.w; x += n / 2)
            if (const double d = detail(ref, x, y, n); d > best) { best = d; bx = x; by = y; }
    const int px[2] = { bx, (ref.w - n) / 2 }, py[2] = { by, (ref.h - n) / 2 };
    Image o;
    o.resize(int(v.size()) * (n + gap) - gap, n * 2 + gap);
    for (size_t k = 0; k < v.size(); ++k)
        for (int r = 0; r < 2; ++r)
            for (int y = 0; y < n; ++y)
                memcpy(&o.px[(size_t(r * (n + gap) + y) * o.w + k * (n + gap)) * 4],
                       &v[k]->px[(size_t(py[r] + y) * v[k]->w + px[r]) * 4], size_t(n) * 4);
    return writePng(path.u8string(), o);
}

struct Clip { std::string path; int frames = 72; HdrParams hdr; HdrStyle style; double start = -1; };

// 出だしは黒いことが多いので、長さの 1/4・1/2・3/4 の 3 か所から同じ数ずつ取る（--start なら 1 か所）
struct Parts {
    std::vector<double> starts;
    int per = 1, total = 1;
    Parts(const Clip& c, const VideoReader& v)
    {
        const double s = v.seconds();
        if (c.start >= 0) starts = { c.start };
        else if (s > 8) starts = { s * 0.25, s * 0.5, s * 0.75 };
        else starts = { 0.0 };
        per = std::max(1, c.frames / int(starts.size()));
        total = per * int(starts.size());
    }
    bool read(VideoReader& v, int n) const
    {
        const double at = starts[size_t(n / per)];
        return n % per == 0 && at > 0 ? v.seek(at) : v.next();
    }
};

// lowFrom が空なら、正解を縮めたものを入力にする（lowTo があれば、それを低いビットレートで書いておく）。空でなければその動画を入力にする
static bool qualityPass(Gpu& g, const Clip& clip, const fs::path& dir, const std::string& tag, const std::string& lowFrom,
                        const std::string& lowTo)
{
    VideoReader src, low;
    std::string e = src.open(clip.path);
    if (!e.empty()) { say("  %s\n", e.c_str()); return false; }
    if (src.isHdr()) { say("  HDR の動画。SDR の動画を渡してください\n"); return false; }
    if (!lowFrom.empty()) {
        e = low.open(lowFrom);
        if (!e.empty()) { say("  %s\n", e.c_str()); return false; }
    }

    // 幅 2560 以上なら、半分に縮めたものを入力にして元の絵（正解）と比べる。小さければ、そのまま 2 倍にする（正解は無い）
    const bool hasTruth = src.width() >= 2560;
    int W, H;
    if (hasTruth) {
        const double s = std::min({ 1.0, 3840.0 / src.width(), 2160.0 / src.height() });
        W = int(src.width() * s) / 8 * 8;
        H = int(src.height() * s) / 8 * 8;
    } else {
        W = src.width() / 2 * 4;
        H = src.height() / 2 * 4;
    }
    const int w = W / 2, h = H / 2;
    if (tag.empty())
        say("  %s\n  入力 %dx%d → %dx%d、%s\n", src.info().c_str(), w, h, W, H, hasTruth ? "正解あり（元の絵を縮めたものが入力）" : "正解なし");

    GpuImage gi, go;
    e = cuError(gi.create(w, h, Pix::Rgba8));
    if (e.empty()) e = cuError(go.create(W, H, Pix::Rgba8));
    if (!e.empty()) { say("  %s\n", e.c_str()); return false; }

    enum { Lanczos, Q0, Count = Q0 + 5 };                       // Q0 + 品質（0 はバイキュービック）
    static const char* names[Count] = { "Lanczos", "SDK のバイキュービック", "VSR 1", "VSR 2", "VSR 3", "VSR 4" };
    Image truth, in, out[Count];
    for (Image& i : out) i.resize(W, H);
    Score score[Count];
    Luma tPrev;
    VideoWriter wl, w1, w4, wlow;
    const auto start = [&](VideoWriter& v, const std::string& name, int vw, int vh, VideoWriter::Kind k, int64_t rate = 0) {
        const std::string r = v.open((dir / name).u8string(), vw, vh, src.fps(), k, rate);
        if (!r.empty()) say("  %s を書けない: %s\n", name.c_str(), r.c_str());
        return r.empty();
    };
    const bool sr = g.rtx.hasVsr();
    const bool okL = start(wl, tag + "lanczos.mp4", W, H, VideoWriter::Sdr);
    const bool ok1 = sr && start(w1, tag + "vsr1.mp4", W, H, VideoWriter::Sdr);
    const bool ok4 = sr && start(w4, tag + "vsr4.mp4", W, H, VideoWriter::Sdr);
    // 1080p で 2.5 Mbps ほど
    const bool okLow = !lowTo.empty() && start(wlow, lowTo, w, h, VideoWriter::Sdr, int64_t(w) * h * 5 / 4);

    const Parts parts(clip, src);
    const int per = parts.per, total = parts.total;
    int n = 0;
    double bright = 0;
    for (; n < total; ++n) {
        const int part = n / per;
        if (!parts.read(src, n)) break;
        if (hasTruth) e = src.get(truth, W, H);
        if (!e.empty()) break;
        if (lowFrom.empty()) e = src.get(in, w, h);
        else if (low.next()) e = low.get(in, w, h);
        else break;
        if (!e.empty()) break;
        if (okLow) wlow.write(in.px.data());

        resizeLanczos(in, out[Lanczos]);
        e = cuError(gi.upload(in.px.data()));
        for (int q = 0; q <= 4 && sr && e.empty(); ++q) {
            e = g.rtx.vsr(gi, go, q);
            if (e.empty()) e = cuError(cuCtxSynchronize());
            if (e.empty()) e = cuError(go.download(out[Q0 + q].px.data()));
        }
        if (!e.empty()) break;
        if (okL) wl.write(out[Lanczos].px.data());
        if (ok1) w1.write(out[Q0 + 1].px.data());
        if (ok4) w4.write(out[Q0 + 4].px.data());

        const int kinds = sr ? int(Count) : 1;
        for (size_t i = 0; i < in.px.size(); i += 4 * 97) bright += in.px[i + 1] / (double(in.px.size()) / (4 * 97));
        if (hasTruth) {
            Luma t = lumaOf(truth);
            std::vector<std::thread> th;
            for (int k = 0; k < kinds; ++k) th.emplace_back([&, k] { score[k].add(t, tPrev, lumaOf(out[k]), W, H); });
            for (auto& x : th) x.join();
            tPrev = std::move(t);
        }
        if (n % per == per / 2) {
            std::vector<const Image*> v;
            if (hasTruth) v.push_back(&truth);
            for (int k = 0; k < kinds; ++k) v.push_back(&out[k]);
            const std::string r = saveStrip(dir / (tag + "compare" + std::to_string(part + 1) + ".png"), v, hasTruth ? truth : out[Lanczos]);
            if (!r.empty()) say("  compare.png: %s\n", r.c_str());
        }
        if ((n + 1) % 12 == 0) show(("  " + std::to_string(n + 1) + " / " + std::to_string(total) + "\n").c_str());
    }
    for (VideoWriter* v : { &wl, &w1, &w4, &wlow }) {
        const std::string r = v->close();
        if (!r.empty()) say("  動画を締められない: %s\n", r.c_str());
    }
    if (!e.empty()) { say("  %d コマ目で止めた: %s\n", n, e.c_str()); return false; }

    say("  %s（%d コマ、平均の明るさ %.0f / 255）\n", tag.empty() ? "きれいな入力" : "低いビットレートの入力", n, bright / std::max(1, n));
    for (int k = 0; k < Count && hasTruth; ++k) {
        const Score& s = score[k];
        if (!s.frames) continue;
        say("    PSNR %5.2f dB  SSIM %.4f  ちらつき %.3f  %s\n", 10 * std::log10(65025.0 / std::max(1e-9, s.mse / s.frames)),
            s.ssim / s.frames, s.flicker / std::max(1, s.pairs), names[k]);
    }
    return n > 0;
}

static void testQuality(Gpu& g, const Clip& clip, const fs::path& dir)
{
    say("== 5. 超解像の画質\n");
    g.use();
    const std::string low = "input_low.mp4";
    if (qualityPass(g, clip, dir, "", "", low)) qualityPass(g, clip, dir, "low_", (dir / low).u8string(), "");
    say("\n");
}

// ---- 6. HDR 化の見比べ ----

static void forRows(int h, const std::function<void(int, int)>& run)
{
    const int n = std::max(1, int(std::thread::hardware_concurrency()));
    std::vector<std::thread> th;
    for (int i = 0; i < n; ++i) th.emplace_back(run, int(int64_t(h) * i / n), int(int64_t(h) * (i + 1) / n));
    for (auto& t : th) t.join();
}

using Px10 = std::vector<uint32_t>;             // R10G10B10A2 の PQ

static uint32_t pack10(Rgbf c, float dither)    // dither は 0〜1（0.5 なら四捨五入）
{
    const auto q = [&](float v) { return uint32_t(s2hClamp(std::floor(v * 1023 + dither), 0, 1023)); };
    return q(c.r) | q(c.g) << 10 | q(c.b) << 20 | 3u << 30;
}

enum class Own { Bt2446, Expand, ExpandDeband };

static void makeOwn(const Image& im, Px10& out, Own kind, const HdrStyle& st)
{
    const int w = im.w, h = im.h;
    // 縞をならすのは 2 回（遠く → 近く）。1 回目の結果を 2 回目が読む
    std::vector<Rgbf> a(size_t(w) * h), b;
    forRows(h, [&](int y0, int y1) {
        for (size_t i = size_t(y0) * w; i < size_t(y1) * w; ++i)
            a[i] = { im.px[i * 4] / 255.0f, im.px[i * 4 + 1] / 255.0f, im.px[i * 4 + 2] / 255.0f };
    });
    const bool smooth = kind == Own::ExpandDeband;
    if (smooth) {
        const float scale = float(w) / 3840;
        for (const float radius : { 48.0f, 16.0f }) {
            b.resize(a.size());
            forRows(h, [&](int y0, int y1) {
                const auto at = [&](int x, int y) { return a[size_t(std::clamp(y, 0, h - 1)) * w + std::clamp(x, 0, w - 1)]; };
                for (int y = y0; y < y1; ++y)
                    for (int x = 0; x < w; ++x)
                        b[size_t(y) * w + x] = deband(at, x, y, at(x, y), std::max(2.0f, radius * scale), 4.0f / 255, uint32_t(radius));
            });
            a.swap(b);
        }
    }
    out.resize(a.size());
    forRows(h, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y)
            for (int x = 0; x < w; ++x) {
                const size_t i = size_t(y) * w + x;
                const Rgbf l = kind == Own::Bt2446 ? bt2446a(a[i], st) : expandHighlights(a[i], st);
                out[i] = pack10(toPq2020(l), smooth ? pixelNoise(x, y, 7) : 0.5f);
            }
    });
}

// 4 枚を半分に縮めて 1 枚に並べる
static void tile4(const Px10* const v[4], Px10& out, int w, int h)
{
    out.assign(size_t(w) * h, 3u << 30);
    const int hw = w / 2, hh = h / 2;
    for (int k = 0; k < 4; ++k)
        for (int y = 0; y < hh; ++y)
            for (int x = 0; x < hw; ++x) {
                const uint32_t* p = &(*v[k])[size_t(y) * 2 * w + x * 2];
                uint32_t o = 3u << 30;
                for (int s = 0; s < 30; s += 10)
                    o |= ((((p[0] >> s) & 1023) + ((p[1] >> s) & 1023) + ((p[w] >> s) & 1023) + ((p[w + 1] >> s) & 1023) + 2) / 4) << s;
                if (x >= hw - 2 || y >= hh - 2) o = 3u << 30;       // 境目
                out[size_t(y + (k / 2) * hh) * w + x + (k % 2) * hw] = o;
            }
}

static void testHdr(Gpu& g, const Clip& clip, const fs::path& dir)
{
    say("== 6. HDR 化の見比べ（最大 %.0f nit）\n", clip.style.peak);
    g.use();
    VideoReader src;
    std::string e = src.open(clip.path);
    if (!e.empty()) { say("  %s\n\n", e.c_str()); return; }
    if (src.isHdr()) { say("  HDR の動画。SDR の動画を渡してください\n\n"); return; }
    const double s = std::min({ 1.0, 3840.0 / src.width(), 2160.0 / src.height() });
    const int W = int(src.width() * s) / 4 * 4, H = int(src.height() * s) / 4 * 4;
    say("  %s → %dx%d\n", src.info().c_str(), W, H);

    GpuImage in, out;
    e = cuError(in.create(W, H, Pix::Rgba8));
    if (e.empty()) e = cuError(out.create(W, H, Pix::Rgb10a2));
    enum { Ai, Std, Plain, Smooth, Four, Count };
    static const char* const files[Count] = { "hdr_1_ai.mp4", "hdr_2_bt2446.mp4", "hdr_3_own.mp4", "hdr_4_own_deband.mp4", "hdr_4way.mp4" };
    VideoWriter w[Count], sdr;
    bool ok[Count] = {};
    const Parts parts(clip, src);
    for (int k = 0; k < Count && e.empty(); ++k) {
        const std::string r = w[k].open((dir / files[k]).u8string(), W, H, src.fps(), VideoWriter::Pq);
        ok[k] = r.empty();
        if (!ok[k]) say("  %s を書けない: %s\n", files[k], r.c_str());
    }
    const bool okS = e.empty() && sdr.open((dir / "hdr_0_sdr.mp4").u8string(), W, H, src.fps(), VideoWriter::Sdr).empty();

    HdrParams hp = clip.hdr;
    hp.maxNits = int(clip.style.peak);
    Image im;
    Px10 px[Count];
    px[Ai].assign(size_t(W) * H, 3u << 30);
    int n = 0;
    for (; n < parts.total && e.empty(); ++n) {
        if (!parts.read(src, n)) break;
        e = src.get(im, W, H);
        if (e.empty()) e = cuError(in.upload(im.px.data()));
        if (e.empty() && g.rtx.hasHdr()) {
            e = g.rtx.trueHdr(in, out, hp);
            if (e.empty()) e = cuError(cuCtxSynchronize());
            if (e.empty()) e = cuError(out.download(px[Ai].data()));
        }
        if (!e.empty()) break;
        makeOwn(im, px[Std], Own::Bt2446, clip.style);
        makeOwn(im, px[Plain], Own::Expand, clip.style);
        makeOwn(im, px[Smooth], Own::ExpandDeband, clip.style);
        const Px10* const four[4] = { &px[Ai], &px[Std], &px[Plain], &px[Smooth] };
        tile4(four, px[Four], W, H);
        if (okS) sdr.write(im.px.data());
        for (int k = 0; k < Count; ++k)
            if (ok[k]) w[k].write(px[k].data());
        if ((n + 1) % 12 == 0) show(("  " + std::to_string(n + 1) + " / " + std::to_string(parts.total) + "\n").c_str());
    }
    for (auto& v : w) v.close();
    sdr.close();
    if (!e.empty()) say("  %d コマ目で止めた: %s\n", n, e.c_str());
    else say("  %d コマ。hdr_4way.mp4 は 左上 AI、右上 BT.2446、左下 自前、右下 自前＋縞をならす\n", n);
    say("\n");
}

// ---- 入口 ----

static FILE* openFile(const fs::path& p, bool fresh)
{
    std::error_code ec;
    if (fresh) fs::remove(p, ec);
#ifdef _WIN32
    return _wfopen(p.c_str(), L"ab");           // 追記。子プロセスも同じファイルに書く
#else
    return fopen(p.c_str(), "ab");
#endif
}

static int run(const std::vector<std::string>& args, const fs::path& exe)
{
    Clip clip;
    bool all = false, vsr = false;
    int probing = -1;
    for (size_t i = 0; i < args.size(); ++i) {
        const auto num = [&](int& v) { if (i + 1 < args.size()) v = std::atoi(args[++i].c_str()); };
        const auto real = [&](float& v) { if (i + 1 < args.size()) v = float(std::atof(args[++i].c_str())); };
        if (args[i] == "--frames") num(clip.frames);
        else if (args[i] == "--nits") real(clip.style.peak);
        else if (args[i] == "--strength") real(clip.style.strength);
        else if (args[i] == "--knee") real(clip.style.knee);
        else if (args[i] == "--vsr") vsr = true;
        else if (args[i] == "--contrast") num(clip.hdr.contrast);
        else if (args[i] == "--saturation") num(clip.hdr.saturation);
        else if (args[i] == "--gray") num(clip.hdr.middleGray);
        else if (args[i] == "--probe") num(probing);
        else if (args[i] == "--start") { if (i + 1 < args.size()) clip.start = std::atof(args[++i].c_str()); }
        else if (args[i] == "--all") all = true;
        else clip.path = args[i];
    }
    clip.frames = std::max(1, clip.frames);
    clip.style.peak = std::clamp(clip.style.peak, 400.0f, 2000.0f);

    const fs::path dir = exe.parent_path() / "result";
    std::error_code ec;
    fs::create_directories(dir, ec);
    g_report = openFile(dir / "report.txt", probing < 0);
    g_ngxLog = openFile(dir / "ngx.log", probing < 0);
    if (probing >= 0) {
        logNgx(("---- " + std::string(kPassName[probing % int(Pass::Count)])).c_str());
        return probe(dir, Pass(probing % int(Pass::Count)));
    }

    int code = 1;
    const Pass pass = findPass(exe);
    std::vector<std::unique_ptr<Gpu>> gpus;
    logNgx("---- 計測");
    if (pass != Pass::Count && openGpus(gpus, dir, pass)) {
        showModules();
        say("\n");
        if (all || clip.path.empty()) {
            g_step = "2. 画素の形式";
            testFormats(*gpus[0]);
            g_step = "3. 時間と VRAM";
            testSpeed(*gpus[0], 0, false);
            for (size_t i = 1; i < gpus.size(); ++i) testSpeed(*gpus[i], i, true);
            g_step = "4. 性質";
            testNature(*gpus[0]);
        }
        if (!clip.path.empty() && (all || vsr)) {
            g_step = "5. 超解像の画質";
            testQuality(*gpus[0], clip, dir);
        }
        if (!clip.path.empty() && (all || !vsr)) {
            g_step = "6. HDR 化の見比べ";
            testHdr(*gpus[0], clip, dir);
        }
        code = 0;
    }
    closeGpus(gpus);
    say("結果: %s\n", dir.u8string().c_str());
    return code;
}

#ifdef _WIN32
int wmain(int argc, wchar_t** argv)
{
    SetConsoleOutputCP(CP_UTF8);
    SetUnhandledExceptionFilter(onCrash);
    std::set_terminate(onTerminate);
    std::vector<std::string> args;
    for (int i = 1; i < argc; ++i) {
        char b[4096] = {};
        WideCharToMultiByte(CP_UTF8, 0, argv[i], -1, b, sizeof b - 1, nullptr, nullptr);
        args.push_back(b);
    }
    wchar_t exe[MAX_PATH * 2] = {};
    GetModuleFileNameW(nullptr, exe, MAX_PATH * 2);
    const int r = run(args, fs::path(exe));
    if (!args.empty() && args[0] == "--probe") return r;
    show("Enter で閉じる\n");
    getchar();
    return r;
}
#else
int main(int argc, char** argv)
{
    std::set_terminate(onTerminate);
    return run({ argv + 1, argv + argc }, fs::path(argv[0]));
}
#endif
