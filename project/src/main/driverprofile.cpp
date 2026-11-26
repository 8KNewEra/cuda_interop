#include "src/main/driverprofile.h"

#include <QCoreApplication>
#include <QFileInfo>
#include <QMessageBox>
#include <QPushButton>
#include <QStringList>
#include <QDebug>
#include <vector>
#include <cstring>
#include <string>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shellapi.h>
#pragma comment(lib, "shell32.lib")
#include "nvapi.h"                 // 3rdparty/nvapi（NVIDIA 公開の NVAPI SDK。MIT）
#include "NvApiDriverSettings.h"

namespace {

const wchar_t kProfileName[] = L"CUDA Master VideoViewer";   // このアプリ用に作るプロファイルの名前

// 確かめる設定 1 つ分
struct Wanted {
    NvU32   id;
    NvU32   value;          // 望ましい値
    NvU32   defaultValue;   // 誰も設定していないときの値
    QString label;          // コントロールパネルでの名前
    QString (*valueName)(NvU32);
};

QString pstateName(NvU32 v)
{
    switch (v) {
    case PREFERRED_PSTATE_ADAPTIVE:                      return QStringLiteral("アダプティブ");
    case PREFERRED_PSTATE_PREFER_MAX:                    return QStringLiteral("パフォーマンス最大化を優先");
    case PREFERRED_PSTATE_DRIVER_CONTROLLED:             return QStringLiteral("ドライバに任せる");
    case PREFERRED_PSTATE_PREFER_CONSISTENT_PERFORMANCE: return QStringLiteral("一定のパフォーマンスを優先");
    case PREFERRED_PSTATE_PREFER_MIN:                    return QStringLiteral("最小電力を優先");
    case PREFERRED_PSTATE_OPTIMAL_POWER:                 return QStringLiteral("最適電力");
    default:                                             return QStringLiteral("不明（%1）").arg(v);
    }
}

std::vector<Wanted> wantedSettings()
{
    return {
        { PREFERRED_PSTATE_ID, PREFERRED_PSTATE_PREFER_MAX, PREFERRED_PSTATE_DEFAULT,
          QStringLiteral("電源管理モード"), &pstateName },
    };
}

void toNvString(const QString& s, NvAPI_UnicodeString& out)
{
    const std::u16string u = s.toStdU16String();
    size_t i = 0;
    for (; i < u.size() && i < NVAPI_UNICODE_STRING_MAX - 1; ++i) out[i] = NvU16(u[i]);
    out[i] = 0;
}

// NVAPI の DRS のセッション（作って読み込む。壊すのはデストラクタ）
class DrsSession
{
public:
    DrsSession()
    {
        if (NvAPI_Initialize() != NVAPI_OK) return;
        if (NvAPI_DRS_CreateSession(&h_) != NVAPI_OK) { h_ = nullptr; return; }
        if (NvAPI_DRS_LoadSettings(h_) != NVAPI_OK) { NvAPI_DRS_DestroySession(h_); h_ = nullptr; }
    }
    ~DrsSession() { if (h_) NvAPI_DRS_DestroySession(h_); }
    DrsSession(const DrsSession&) = delete;
    DrsSession& operator=(const DrsSession&) = delete;
    NvDRSSessionHandle handle() const { return h_; }
    bool ok() const { return h_ != nullptr; }
private:
    NvDRSSessionHandle h_ = nullptr;
};

// このアプリの exe が載っているプロファイル（無ければ nullptr）
NvDRSProfileHandle findAppProfile(NvDRSSessionHandle s)
{
    NvAPI_UnicodeString exe = {};
    toNvString(QCoreApplication::applicationFilePath().replace('/', '\\'), exe);
    NvDRSProfileHandle p = nullptr;
    NVDRS_APPLICATION app = {};
    app.version = NVDRS_APPLICATION_VER;
    if (NvAPI_DRS_FindApplicationByName(s, exe, &p, &app) != NVAPI_OK) return nullptr;
    return p;
}

bool readSetting(NvDRSSessionHandle s, NvDRSProfileHandle p, NvU32 id, NvU32& value)
{
    if (!p) return false;
    NVDRS_SETTING st = {};
    st.version = NVDRS_SETTING_VER;
    if (NvAPI_DRS_GetSetting(s, p, id, &st) != NVAPI_OK) return false;
    value = st.u32CurrentValue;
    return true;
}

// 効いている値（このアプリ → 全体 → 既定）
NvU32 effectiveValue(NvDRSSessionHandle s, NvDRSProfileHandle appProfile, const Wanted& w)
{
    NvU32 v = w.defaultValue;
    if (readSetting(s, appProfile, w.id, v)) return v;
    NvDRSProfileHandle base = nullptr;
    if (NvAPI_DRS_GetBaseProfile(s, &base) == NVAPI_OK && readSetting(s, base, w.id, v)) return v;
    return w.defaultValue;
}

// このアプリのプロファイル。無ければ作って exe（ファイル名。どのフォルダのビルドにも効く）を載せる
NvDRSProfileHandle ensureAppProfile(NvDRSSessionHandle s, QString* error)
{
    if (NvDRSProfileHandle p = findAppProfile(s)) return p;

    NvAPI_UnicodeString name = {};
    toNvString(QString::fromWCharArray(kProfileName), name);
    NvDRSProfileHandle p = nullptr;
    if (NvAPI_DRS_FindProfileByName(s, name, &p) != NVAPI_OK) {
        NVDRS_PROFILE prof = {};
        prof.version = NVDRS_PROFILE_VER;
        toNvString(QString::fromWCharArray(kProfileName), prof.profileName);
        const NvAPI_Status st = NvAPI_DRS_CreateProfile(s, &prof, &p);
        if (st != NVAPI_OK) { if (error) *error = QString("プロファイルを作れない（NVAPI %1）").arg(int(st)); return nullptr; }
    }
    NVDRS_APPLICATION app = {};
    app.version = NVDRS_APPLICATION_VER;
    toNvString(QFileInfo(QCoreApplication::applicationFilePath()).fileName(), app.appName);
    const NvAPI_Status st = NvAPI_DRS_CreateApplication(s, p, &app);
    if (st != NVAPI_OK) { if (error) *error = QString("プロファイルに exe を載せられない（NVAPI %1）").arg(int(st)); return nullptr; }
    return p;
}

// 望ましい値と違う設定（lines: ダイアログに出す「名前: 今 → 望ましい値」）。読めなければ ok = false
std::vector<Wanted> pendingSettings(QStringList* lines, bool* ok)
{
    std::vector<Wanted> todo;
    DrsSession s;
    if (ok) *ok = s.ok();
    if (!s.ok()) return todo;
    const NvDRSProfileHandle appProfile = findAppProfile(s.handle());
    for (const Wanted& w : wantedSettings()) {
        const NvU32 now = effectiveValue(s.handle(), appProfile, w);
        if (now == w.value) continue;
        todo.push_back(w);
        if (lines) *lines << QString("・%1: %2 → %3").arg(w.label, w.valueName(now), w.valueName(w.value));
    }
    return todo;
}

// needsAdmin: 保存に管理者の権限が要った
bool writeSettings(const std::vector<Wanted>& todo, QString* error, bool* needsAdmin = nullptr)
{
    if (needsAdmin) *needsAdmin = false;
    DrsSession s;
    if (!s.ok()) { if (error) *error = "ドライバの設定を開けない"; return false; }
    NvDRSProfileHandle p = ensureAppProfile(s.handle(), error);
    if (!p) return false;
    for (const Wanted& w : todo) {
        NVDRS_SETTING st = {};
        st.version = NVDRS_SETTING_VER;
        st.settingId = w.id;
        st.settingType = NVDRS_DWORD_TYPE;
        st.u32CurrentValue = w.value;
        const NvAPI_Status r = NvAPI_DRS_SetSetting(s.handle(), p, &st);
        if (r != NVAPI_OK) { if (error) *error = QString("%1 を書けない（NVAPI %2）").arg(w.label).arg(int(r)); return false; }
    }
    const NvAPI_Status r = NvAPI_DRS_SaveSettings(s.handle());
    if (r != NVAPI_OK) {
        if (needsAdmin) *needsAdmin = r == NVAPI_INVALID_USER_PRIVILEGE;
        if (error) *error = r == NVAPI_INVALID_USER_PRIVILEGE ? QStringLiteral("保存する権限が無い（管理者として起動すると保存できる）")
                                                              : QString("保存できない（NVAPI %1）").arg(int(r));
        return false;
    }
    return true;
}

// 管理者の権限で自分自身を --apply-driver-profile で起動して書き込ませる（UAC の確認が出る）
enum class Elevated { Done, Cancelled, Failed };
Elevated writeElevated()
{
    const std::wstring exe = QCoreApplication::applicationFilePath().replace('/', '\\').toStdWString();
    SHELLEXECUTEINFOW sei = {};
    sei.cbSize = sizeof(sei);
    sei.fMask = SEE_MASK_NOCLOSEPROCESS | SEE_MASK_NOASYNC;
    sei.lpVerb = L"runas";
    sei.lpFile = exe.c_str();
    sei.lpParameters = L"--apply-driver-profile";
    sei.nShow = SW_HIDE;
    if (!ShellExecuteExW(&sei)) return GetLastError() == ERROR_CANCELLED ? Elevated::Cancelled : Elevated::Failed;
    if (!sei.hProcess) return Elevated::Failed;
    const DWORD w = WaitForSingleObject(sei.hProcess, 60000);
    DWORD code = 2;
    if (w == WAIT_OBJECT_0) GetExitCodeProcess(sei.hProcess, &code);
    CloseHandle(sei.hProcess);
    return code == 0 ? Elevated::Done : Elevated::Failed;
}

} // namespace

bool DriverProfile::isApplyCommand(int argc, char* argv[])
{
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--apply-driver-profile") == 0) return true;
    return false;
}

int DriverProfile::applyFromCommandLine()
{
    bool ok = false;
    const std::vector<Wanted> todo = pendingSettings(nullptr, &ok);
    if (!ok) return 2;
    if (todo.empty()) return 0;
    QString err;
    if (!writeSettings(todo, &err)) {
        qWarning().noquote() << "[driver] 設定を書き込めない（コマンドライン）:" << err;
        return 2;
    }
    return 0;
}

bool DriverProfile::offerOptimization()
{
    QStringList lines;
    bool readable = false;
    const std::vector<Wanted> todo = pendingSettings(&lines, &readable);
    if (!readable) {
        qDebug() << "[driver] NVIDIA ドライバの設定を読めないので、性能にかかわる設定の確認をしない";
        return false;
    }
    if (todo.empty()) {
        qDebug() << "[driver] 性能にかかわるドライバの設定: このアプリ向けになっている";
        return false;
    }
    qDebug().noquote() << "[driver] 性能にかかわるドライバの設定が違う:" << lines.join(" ");

    const QString exe = QCoreApplication::applicationFilePath().replace('/', '\\');
    QMessageBox box(QMessageBox::Question, QStringLiteral("ドライバの設定"),
                    QStringLiteral("性能にかかわる NVIDIA ドライバの設定が、このアプリ向けになっていません。\n"
                                   "最適化しますか？\n\n%1\n\n"
                                   "このアプリのプロファイルにだけ書き込みます（ほかのアプリには影響しません）。\n"
                                   "反映にはアプリの再起動が必要なため、「はい」を押すとアプリを終了します。")
                        .arg(lines.join('\n')));
    QPushButton* yes = box.addButton(QStringLiteral("はい（最適化して終了）"), QMessageBox::AcceptRole);
    box.addButton(QStringLiteral("いいえ"), QMessageBox::RejectRole);
    box.setDefaultButton(yes);
    box.exec();
    if (box.clickedButton() != yes) {
        qDebug() << "[driver] 最適化しない（ユーザーが選んだ）";
        return false;
    }

    QString err;
    bool needsAdmin = false;
    bool written = writeSettings(todo, &err, &needsAdmin);
    if (!written && needsAdmin) {
        // 保存に管理者の権限が要る: UAC の確認を出し、許可されたら管理者の権限の自分自身に書かせる
        qDebug() << "[driver] 保存に管理者の権限が要るので、管理者の権限で書き込む";
        switch (writeElevated()) {
        case Elevated::Done:      written = true; break;
        case Elevated::Cancelled: err = QStringLiteral("管理者の権限の確認でキャンセルされた"); break;
        case Elevated::Failed:    err = QStringLiteral("管理者の権限でも書き込めなかった"); break;
        }
    }
    if (!written) {
        qWarning().noquote() << "[driver] 設定を書き込めない:" << err;
        QMessageBox::warning(nullptr, QStringLiteral("ドライバの設定"),
                             QStringLiteral("設定を書き込めませんでした（%1）。\n\n"
                                            "NVIDIA コントロールパネル →「3D 設定の管理」→「プログラム設定」で、次の exe を追加して設定してください。\n"
                                            "%2\n\n%3")
                                 .arg(err, exe, lines.join('\n')));
        return false;
    }
    qDebug() << "[driver] 設定を書き込んだ。反映のため終了する";
    QMessageBox::information(nullptr, QStringLiteral("ドライバの設定"),
                             QStringLiteral("設定を書き込みました。反映のためアプリを終了します。\nもう一度起動してください。"));
    return true;
}

#else
bool DriverProfile::offerOptimization() { return false; }
bool DriverProfile::isApplyCommand(int, char*[]) { return false; }
int DriverProfile::applyFromCommandLine() { return 0; }
#endif
