#ifndef OPENREQUEST_H
#define OPENREQUEST_H
// ==============================================================
// エクスプローラーから開いたファイルを、もう動いている窓へ渡す（docs/QML_UI_CORE.md 4.1）
//   窓ごとに VRAM を数 GB 使うので、ファイルを開くたびに窓を増やさない。exe をファイルなしで起動したときは、いつも新しい窓。
//   渡す側（起動した直後のプロセス）: sendOpenRequest。受けた窓があれば何も作らずに終わる
//   受ける側: 窓に印を付け（markOpenRequestWindow）、WM_COPYDATA を readOpenRequest で読む。書き出し中などは断る（→ 新しい窓）
//   Windows だけに依存する（Qt に依存しない）
// ==============================================================
#include <string>

// path を、最後に使っていた窓から順に渡してみる。true = どれかが受けた。
//   受ける窓が無ければ false（このまま起動する）。同時に起動したほかのプロセスは openRequestStartupDone まで待たせる
//   （いくつも選んで開いたときに、全部が「窓が無い」と見て窓が増えないように）
bool sendOpenRequest(const std::wstring& path);
// path の代わりに渡すと「HMD に表示する」（--hmd で起動したとき。窓を増やさない）
inline constexpr wchar_t kOpenRequestHmd[] = L"--hmd";
// 起動が終わった（窓に印を付けた後）・起動をやめた。sendOpenRequest が待たせている分を進める
void openRequestStartupDone();

bool openRequestWindowExists();   // 印の付いた窓（ほかのプロセス）がもうある
void markOpenRequestWindow(void* hwnd);
// msg（MSG*）がこの窓へのファイルの受け渡しなら true。path に入れる
bool readOpenRequest(const void* msg, void* hwnd, std::wstring& path);
// 窓を前に出す（最小化していれば戻す）
void bringToFront(void* hwnd);

#endif // OPENREQUEST_H
