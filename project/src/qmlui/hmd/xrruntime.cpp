#include "src/qmlui/hmd/xrruntime.h"
#include <openxr_loader_negotiation.h>
#include <tlhelp32.h>
#include <cstdio>
#include <cstring>

std::string toUtf8(const std::wstring& s)
{
    const int n = WideCharToMultiByte(CP_UTF8, 0, s.data(), int(s.size()), nullptr, 0, nullptr, nullptr);
    std::string o(size_t(n), '\0');
    WideCharToMultiByte(CP_UTF8, 0, s.data(), int(s.size()), &o[0], n, nullptr, nullptr);
    return o;
}
std::wstring toWide(const std::string& s)
{
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), nullptr, 0);
    std::wstring o(size_t(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), &o[0], n);
    return o;
}

namespace {
std::wstring activeRuntime()
{
    wchar_t s[1024] = {};
    const DWORD n = GetEnvironmentVariableW(L"XR_RUNTIME_JSON", s, 1024);
    if (n > 0 && n < 1024) return s;
    DWORD size = sizeof(s);
    if (RegGetValueW(HKEY_LOCAL_MACHINE, L"SOFTWARE\\Khronos\\OpenXR\\1", L"ActiveRuntime", RRF_RT_REG_SZ, nullptr, s, &size) != ERROR_SUCCESS) return {};
    return s;
}

std::string readFile(const std::wstring& path)
{
    std::string s;
    FILE* f = _wfopen(path.c_str(), L"rb");
    if (!f) return s;
    char b[4096];
    size_t n;
    while ((n = fread(b, 1, sizeof(b), f)) > 0) s.append(b, n);
    fclose(f);
    return s;
}

// "key": "値" の値（この JSON は小さく形が決まっているので、これだけで足りる）
std::string jsonString(const std::string& s, const char* key)
{
    size_t i = s.find(std::string("\"") + key + "\"");
    if (i == std::string::npos) return {};
    i = s.find(':', i);
    if (i == std::string::npos) return {};
    i = s.find_first_not_of(" \t\r\n", i + 1);
    if (i == std::string::npos || s[i] != '"') return {};
    std::string o;
    for (++i; i < s.size() && s[i] != '"'; ++i) {
        if (s[i] == '\\' && i + 1 < s.size()) ++i;   // \\ と \/
        o += s[i];
    }
    return o;
}
} // namespace

bool SteamVr::isRuntime() { return activeRuntime().find(L"steamxr") != std::wstring::npos; }

SteamVr SteamVr::find()
{
    SteamVr s;
    const HANDLE h = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (h == INVALID_HANDLE_VALUE) return s;
    PROCESSENTRY32W e{};
    e.dwSize = sizeof(e);
    for (BOOL more = Process32FirstW(h, &e); more; more = Process32NextW(h, &e)) {
        if      (!_wcsicmp(e.szExeFile, L"vrserver.exe"))     s.server = e.th32ProcessID;
        else if (!_wcsicmp(e.szExeFile, L"vrcompositor.exe")) s.compositor = e.th32ProcessID;
    }
    CloseHandle(h);
    return s;
}

bool XrRuntime::load(std::string& error)
{
    const std::wstring path = activeRuntime();
    if (path.empty()) { error = "OpenXR のランタイムが登録されていない（SteamVR の設定 → OpenXR で「SteamVR を OpenXR ランタイムに設定」）"; return false; }
    json = toUtf8(path);
    const std::string text = readFile(path);
    std::wstring lib = toWide(jsonString(text, "library_path"));
    if (lib.empty()) { error = "ランタイムの JSON が読めない: " + json; return false; }
    const bool absolute = lib.size() > 1 && (lib[1] == L':' || (lib[0] == L'\\' && lib[1] == L'\\'));
    if (!absolute && lib.find_first_of(L"\\/") != std::wstring::npos) {   // JSON からの相対
        const size_t cut = path.find_last_of(L"\\/");
        lib = (cut == std::wstring::npos ? std::wstring() : path.substr(0, cut + 1)) + lib;
    }
    wchar_t full[1024];
    const DWORD n = GetFullPathNameW(lib.c_str(), 1024, full, nullptr);
    if (n > 0 && n < 1024 && lib.find_first_of(L"\\/") != std::wstring::npos) lib = full;
    // 読み込んだ DLL は放さない（ランタイムのスレッドが残っていることがある。2 回目からは同じものが返る）
    const HMODULE m = lib.find_first_of(L"\\/") != std::wstring::npos ? LoadLibraryExW(lib.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH)
                                                                      : LoadLibraryW(lib.c_str());
    if (!m) { error = "ランタイムの DLL を読み込めない（" + std::to_string(GetLastError()) + "）: " + toUtf8(lib); return false; }

    std::string entry = jsonString(text, "xrNegotiateLoaderRuntimeInterface");   // 名前を変えているランタイムがある
    if (entry.empty()) entry = "xrNegotiateLoaderRuntimeInterface";
    const auto negotiate = PFN_xrNegotiateLoaderRuntimeInterface(reinterpret_cast<void*>(GetProcAddress(m, entry.c_str())));
    if (!negotiate) { error = "ランタイムの入口が無い: " + entry; return false; }
    XrNegotiateLoaderInfo info{};
    info.structType = XR_LOADER_INTERFACE_STRUCT_LOADER_INFO;
    info.structVersion = XR_LOADER_INFO_STRUCT_VERSION;
    info.structSize = sizeof(info);
    info.minInterfaceVersion = 1;
    info.maxInterfaceVersion = XR_CURRENT_LOADER_RUNTIME_VERSION;
    info.minApiVersion = XR_MAKE_VERSION(1, 0, 0);
    info.maxApiVersion = XR_MAKE_VERSION(1, 0x3ff, 0xfff);
    XrNegotiateRuntimeRequest req{};
    req.structType = XR_LOADER_INTERFACE_STRUCT_RUNTIME_REQUEST;
    req.structVersion = XR_RUNTIME_INFO_STRUCT_VERSION;
    req.structSize = sizeof(req);
    const XrResult r = negotiate(&info, &req);
    if (XR_FAILED(r) || !req.getInstanceProcAddr) { error = "ランタイムとの取り決めに失敗（" + std::to_string(r) + "）"; return false; }
    getProc_ = req.getInstanceProcAddr;
    getProc_(XR_NULL_HANDLE, "xrEnumerateInstanceExtensionProperties", reinterpret_cast<PFN_xrVoidFunction*>(&EnumerateInstanceExtensionProperties));
    getProc_(XR_NULL_HANDLE, "xrCreateInstance", reinterpret_cast<PFN_xrVoidFunction*>(&CreateInstance));
    if (!EnumerateInstanceExtensionProperties || !CreateInstance) { error = "ランタイムから関数を取れない"; return false; }
    return true;
}

bool XrRuntime::loadInstance(XrInstance instance, std::string& error)
{
#define X(n) \
    if (XR_FAILED(getProc_(instance, "xr" #n, reinterpret_cast<PFN_xrVoidFunction*>(&n))) || !n) { error = "関数が無い: xr" #n; return false; }
    XR_FUNCTIONS(X)
#undef X
    return true;
}
