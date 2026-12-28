// HMD（OpenXR）で VR 映像と平らな映像を映す試作。使い方は README.md
#include "eyerenderer.h"
#include "log.h"
#include "xrapp.h"
#include <algorithm>
#include <cmath>
#include <conio.h>
#include <cwctype>
#include <shellapi.h>
#include <string>
#include <thread>
#include <vector>

namespace {
struct Options
{
    std::wstring file;
    std::wstring vr, stereo;   // --vr 360 / 180 / flat、--stereo mono / sbs / tb（空 = 名前から決める）
    float scale = 1.0f;
    bool  force8 = false;
    int   seconds = 0;         // 場面を自動で進める間隔（0 = 手で進める）
};

struct Scene
{
    std::string name;
    int      image = -1;
    int      w = 0, h = 0;
    int      kind = EYE_SPHERE;
    VrSource src;
    bool     byRuntime = false;   // スクリーンをランタイムに描いてもらう
};

// 1 場面の計測
struct Stats
{
    int    frames = 0, late = 0, gpuN = 0;
    double cpu = 0, cpuMax = 0, gpu = 0, gpuMax = 0, wait = 0;
    double locate = 0, draw = 0, acquire = 0, copy = 0, end = 0;   // CPU の内訳（合計）
    XrDuration period = 0;
    void report(const std::string& name) const
    {
        if (frames < 2 || !period) return;
        logLine("  %s: %.0f Hz で %d コマ、間に合わなかった %d（%.1f%%）。描画 GPU 平均 %.2f / 最大 %.2f ms、CPU 平均 %.2f / 最大 %.2f ms、待ち 平均 %.2f ms",
                name.c_str(), 1e9 / double(period), frames, late, 100.0 * late / (frames + late), gpuN ? gpu / gpuN : 0.0, gpuMax, cpu / frames, cpuMax, wait / frames);
        logLine("    CPU の内訳: 頭の位置 %.2f（CPU の合計の外）、描画の指示 %.2f、絵を借りる %.2f、コピー %.2f、渡す %.2f ms",
                locate / frames, draw / frames, acquire / frames, copy / frames, end / frames);
    }
};

double nowMs()
{
    static const double f = [] { LARGE_INTEGER q; QueryPerformanceFrequency(&q); return 1000.0 / double(q.QuadPart); }();
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    return double(c.QuadPart) * f;
}

bool parse(Options& o)
{
    int n = 0;
    wchar_t** v = CommandLineToArgvW(GetCommandLineW(), &n);
    if (!v) return true;
    bool good = true;
    for (int i = 1; i < n; ++i) {
        const std::wstring a = v[i];
        const bool more = i + 1 < n;
        if      (a == L"--vr" && more)      o.vr = v[++i];
        else if (a == L"--stereo" && more)  o.stereo = v[++i];
        else if (a == L"--scale" && more)   o.scale = std::min(std::max(float(_wtof(v[++i])), 0.25f), 2.0f);
        else if (a == L"--auto" && more)    o.seconds = std::max(0, _wtoi(v[++i]));
        else if (a == L"--8bit")            o.force8 = true;
        else if (a.rfind(L"--", 0) == 0)    { logLine("分からない引数: %s", toUtf8(a).c_str()); good = false; }
        else                                o.file = a;
    }
    LocalFree(v);
    return good;
}

// 形式を引数かファイルの名前から決める（名前の目印は本体の vrsource.cpp の一部だけ。名前は記号で区切って見る）
VrSource sourceOf(const Options& o, int w, int h, bool& flat)
{
    std::wstring name = o.file.substr(o.file.find_last_of(L"\\/") + 1);
    std::vector<std::wstring> words(1);
    for (wchar_t c : name) {
        if (iswalnum(c)) words.back() += wchar_t(towlower(c));
        else words.emplace_back();
    }
    auto has = [&](std::initializer_list<const wchar_t*> list) {
        for (const wchar_t* k : list) if (std::find(words.begin(), words.end(), k) != words.end()) return true;
        return false;
    };
    VrSource s;
    if      (o.stereo == L"sbs") s.stereo = VR_SBS;
    else if (o.stereo == L"tb")  s.stereo = VR_TB;
    else if (o.stereo.empty())   s.stereo = has({ L"lr", L"sbs", L"3dh" }) ? VR_SBS : has({ L"tb", L"ou", L"3dv" }) ? VR_TB : VR_MONO;
    const bool is180 = o.vr == L"180" || (o.vr.empty() && has({ L"180", L"vr180" }));
    const bool is360 = o.vr == L"360" || (o.vr.empty() && !is180 && (has({ L"360", L"vr360" }) || w == h * 2));
    flat = !is180 && !is360;
    if (flat) return s;
    s.proj = VR_EQUIRECT;
    if (is180) { s.lonLeft = -0.5f * kVrPi; s.lonSpan = kVrPi; }
    return s;
}

int run(const Options& o, const std::wstring& dir)
{
    std::string error;
    auto fail = [&](const char* what) { logLine("[NG] %s: %s", what, error.c_str()); return 1; };

    XrApp xr;
    if (!xr.open(o.scale, o.force8, error)) return fail("HMD を開けない");
    EyeRenderer draw;
    if (!draw.init(xr.device(), xr.adapter(), xr.eyeW() * 2, xr.eyeH(), xr.linear(), error)) return fail("描く準備");
    logLine("描画: %s", draw.deviceName().c_str());

    // 場面
    std::vector<Scene> scenes;
    auto add = [&](const std::string& name, const Image& im, int kind, const VrSource& src) {
        Scene s;
        s.name = name;
        s.w = im.w;
        s.h = im.h;
        s.kind = kind;
        s.src = src;
        s.image = draw.addImage(im, error);
        if (s.image < 0) return false;
        scenes.push_back(s);
        return true;
    };
    if (!o.file.empty()) {
        const Image im = loadImage(o.file, error);
        if (!im.ok()) return fail("画像（動画はまだ開けません。jpg・png を渡してください）");
        bool flat = false;
        const VrSource src = sourceOf(o, im.w, im.h, flat);
        logLine("ファイル: %d×%d、%s%s", im.w, im.h, flat ? "平ら" : src.fullTurn() ? "360°" : "180°", src.stereo == VR_SBS ? "・左右" : src.stereo == VR_TB ? "・上下" : "");
        if (!add("ファイル", im, flat ? EYE_SCREEN : EYE_SPHERE, src)) return fail("ファイル");
    }
    VrSource s360, s180;
    s360.proj = s180.proj = VR_EQUIRECT;
    s180.stereo = VR_SBS;
    s180.lonLeft = -0.5f * kVrPi;
    s180.lonSpan = kVrPi;
    if (!add("360° の部屋", makeRoom360(8192), EYE_SPHERE, s360) || !add("180° の部屋・立体", makeRoom180(8192), EYE_SPHERE, s180)) return fail("絵");
    const Image chart = makeChart(3840);
    if (!add("スクリーン（CUDA で描く）", chart, EYE_SCREEN, VrSource())) return fail("絵");
    if (xr.setScreen(chart, error)) {
        Scene s = scenes.back();
        s.name = "スクリーン（ランタイムが描く。縮めた絵 " + std::to_string(xr.screenMips()) + " 枚）";
        s.kind = EYE_EMPTY;
        s.byRuntime = true;
        scenes.push_back(s);
    } else logLine("ランタイムに描いてもらうスクリーンは使えない: %s", error.c_str());

    logLine("操作: 次の場面 = トリガー / スペース、正面を合わせる = A・X・メニュー / R、絵の上下を逆にする = V、終了 = Esc");
    constexpr float kDist = 2.0f, kWidth = 2.6f;   // スクリーンまで 2 m、幅 2.6 m（約 66°）
    size_t at = 0;
    Stats st;
    XrTime last = 0;
    double sceneFrom = nowMs(), quitAt = 0;
    float yaw = 0;
    XrVector3f center{};
    bool centered = false, told = false;
    int errors = 0;
    bool flip = false;
    std::vector<bool> saved(scenes.size());   // 渡した絵を保存したか（場面ごとに 1 回）
    std::vector<std::thread> savers;
    struct Join { std::vector<std::thread>& t; ~Join() { for (std::thread& x : t) x.join(); } } join{ savers };
    logLine("[場面] %s", scenes[at].name.c_str());

    while (xr.poll()) {
        bool next = false, recenter = false;
        while (_kbhit()) {
            const int k = _getch();
            if (k == 0 || k == 0xE0) { _getch(); continue; }   // 矢印などは 2 つに分けて来る
            if (k == ' ' || k == 'n') next = true;
            else if (k == 'r' || k == 'R') recenter = true;
            else if (k == 'v' || k == 'V') { flip = !flip; logLine("絵の上下: %s", flip ? "逆" : "そのまま"); }
            else if (k == 27 && quitAt <= 0) { xr.requestExit(); quitAt = nowMs() + 5000; }
        }
        if (quitAt > 0 && nowMs() > quitAt) break;   // ランタイムが返事をしない
        if (!xr.running()) { Sleep(20); last = 0; continue; }

        XrApp::Frame f;
        if (!xr.beginFrame(f, error)) return fail("コマ");
        const double t0 = nowMs();
        next = next || xr.nextPressed();
        recenter = recenter || xr.recenterPressed();
        if (o.seconds > 0 && f.draw && nowMs() - sceneFrom > o.seconds * 1000.0) {
            if (at + 1 == scenes.size() && quitAt <= 0) { xr.requestExit(); quitAt = nowMs() + 5000; }
            else next = true;
        }
        if (f.tracked && (recenter || !centered)) {   // 今の頭の位置と、水平の向きを正面にする
            const XrQuaternionf& q = f.eye[0].pose.orientation;
            const VrAxes a = eyeAxes(q.x, q.y, q.z, q.w, 0);
            yaw = std::atan2(a.fx, a.fz);
            const XrVector3f &l = f.eye[0].pose.position, &r = f.eye[1].pose.position;
            center = { 0.5f * (l.x + r.x), 0.5f * (l.y + r.y), 0.5f * (l.z + r.z) };
            centered = true;
        }
        if (f.tracked && !told) {
            told = true;
            const XrVector3f &l = f.eye[0].pose.position, &r = f.eye[1].pose.position;
            logLine("目の間隔 %.1f mm。画角 左目 %.1f〜%.1f° × %.1f〜%.1f°、右目 %.1f〜%.1f°", 1000.0f * std::sqrt((l.x - r.x) * (l.x - r.x) + (l.y - r.y) * (l.y - r.y) + (l.z - r.z) * (l.z - r.z)),
                    f.eye[0].fov.angleLeft * 57.29578f, f.eye[0].fov.angleRight * 57.29578f, f.eye[0].fov.angleDown * 57.29578f, f.eye[0].fov.angleUp * 57.29578f,
                    f.eye[1].fov.angleLeft * 57.29578f, f.eye[1].fov.angleRight * 57.29578f);
        }
        if (next && scenes.size() > 1) {
            st.report(scenes[at].name);
            st = Stats();
            at = (at + 1) % scenes.size();
            sceneFrom = nowMs();
            logLine("[場面] %s", scenes[at].name.c_str());
        }

        const Scene& sc = scenes[at];
        XrApp::Screen screen;
        bool drawn = false;
        double drawMs = 0;
        if (f.draw) {
            EyeArgs e[2];
            for (int i = 0; i < 2; ++i) {
                const XrEye& v = f.eye[i];
                e[i].kind = sc.kind;
                e[i].outX = i * xr.eyeW();
                e[i].outW = xr.eyeW();
                e[i].outH = xr.eyeH();
                e[i].linear = xr.linear();
                VrSource src = sc.src;
                src.eye = i;
                if (src.on()) e[i].vr = vrArgs(src, float(sc.w), float(sc.h), float(sc.w), float(sc.h));
                else { e[i].vr.ew = float(sc.w); e[i].vr.eh = float(sc.h); }
                eyeAim(e[i].vr, eyeAxes(v.pose.orientation.x, v.pose.orientation.y, v.pose.orientation.z, v.pose.orientation.w, yaw),
                       std::tan(v.fov.angleLeft), std::tan(v.fov.angleRight), std::tan(flip ? v.fov.angleDown : v.fov.angleUp), std::tan(flip ? v.fov.angleUp : v.fov.angleDown), float(xr.eyeW()), float(xr.eyeH()));
                // 正面から見た目の位置（スクリーン用）
                const float dx = v.pose.position.x - center.x, dz = -(v.pose.position.z - center.z), c = std::cos(yaw), s = std::sin(yaw);
                e[i].px = c * dx - s * dz;
                e[i].py = v.pose.position.y - center.y;
                e[i].pz = s * dx + c * dz;
                e[i].dist = kDist;
                e[i].halfW = 0.5f * kWidth;
                e[i].halfH = e[i].halfW * e[i].vr.eh / e[i].vr.ew;
            }
            screen = { sc.byRuntime, kDist, kWidth, yaw, center };
            const double d0 = nowMs();
            drawn = draw.draw(sc.image, e, error);
            drawMs = nowMs() - d0;
            if (!drawn) logLine("[NG] 描画: %s", error.c_str());
        }
        const bool sent = xr.endFrame(f, drawn ? draw.texture() : nullptr, screen, error);
        if (!sent) logLine("[NG] %s", error.c_str());
        errors = sent && (drawn || !f.draw) ? 0 : errors + 1;
        if (errors >= 10) { logLine("続けて失敗したので終わる"); return 1; }

        const double cpu = nowMs() - t0;
        for (double ms; (ms = draw.takeGpuMs()) >= 0; ) { st.gpu += ms; st.gpuMax = std::max(st.gpuMax, ms); ++st.gpuN; }
        if (f.draw && f.period > 0) {
            if (last) st.late += std::max(0, int(std::lround(double(f.time - last) / double(f.period))) - 1);   // 飛んだコマ
            last = f.time;
            st.period = f.period;
            st.wait += f.waitMs;
            st.cpu += cpu;
            st.cpuMax = std::max(st.cpuMax, cpu);
            st.locate += xr.times().locate;
            st.draw += drawMs;
            st.acquire += xr.times().acquire;
            st.copy += xr.times().copy;
            st.end += xr.times().end;
            ++st.frames;
        } else last = 0;
        if (drawn && !saved[at] && xr.visible() && nowMs() - sceneFrom > 1500) {   // 渡した絵と、そのときの頭の向き
            saved[at] = true;
            const XrQuaternionf& q = f.eye[0].pose.orientation;
            const VrAxes a = eyeAxes(q.x, q.y, q.z, q.w, yaw);
            const std::wstring name = L"view_" + std::to_wstring(at + 1) + L".png";
            logLine("  頭の向き: 前 (%.2f, %.2f, %.2f)、上 (%.2f, %.2f, %.2f)。渡した絵 → %s", a.fx, a.fy, a.fz, -a.dx, -a.dy, -a.dz, toUtf8(name).c_str());
            savers.emplace_back([im = xr.readBack(draw.texture()), path = dir + name] {
                if (FAILED(CoInitializeEx(nullptr, COINIT_MULTITHREADED))) return;
                if (im.ok() && !savePng(im, path)) logLine("[NG] 絵を保存できない");
                CoUninitialize();
            });
            last = 0;   // 読み戻しで遅れた分は、間に合わなかったコマに数えない
        }
    }
    st.report(scenes[at].name);
    logLine("終了");
    return 0;
}
} // namespace

int main()
{
    wchar_t exe[1024] = {};
    GetModuleFileNameW(nullptr, exe, 1024);
    std::wstring dir = exe;
    dir.resize(dir.find_last_of(L"\\/") + 1);
    logOpen((dir + L"report.txt").c_str());
    if (FAILED(CoInitializeEx(nullptr, COINIT_MULTITHREADED))) logLine("COM を使えない（画像ファイルは開けない）");
    Options o;
    const int r = parse(o) ? run(o, dir) : 1;
    CoUninitialize();
    if (r) {
        logLine("何かキーを押すと閉じます");
        _getch();
    }
    return r;
}
