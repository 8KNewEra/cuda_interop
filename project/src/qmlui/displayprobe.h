#ifndef DISPLAYPROBE_H
#define DISPLAYPROBE_H

// ==============================================================
// 表示経路の色深度を調べる（動画情報の Process/Render Depth の「→ 8bit」判定用）
//
//   画面に出るまでの 3 段のうち、アプリの外の 2 段を Windows（DXGI）から読んで PlayerController に渡す
//     画面合成  : Windows（DWM）が合成に使っている形式。DuplicateOutput1 の形式で分かる
//                 通常の SDR デスクトップ = 8bit、HDR / 自動カラー管理（ACM）が有効 = FP16（16bit）
//                 → setCompositionBits(8 / 10 / 16。0 = 取れない)
//     合成を通るか: 全画面にしたときだけ調べる。描き直しても Desktop Duplication に新しいフレームが
//                 来なければ、合成を通らずに直接モニターへ出している（独立フリップ）
//                 → setComposed(1 = 通る / 0 = 通らない / -1 = 不明)。ウィンドウ表示は常に 1
//     モニター出力: DXGI_OUTPUT_DESC1::BitsPerColor（NVIDIA の 8bpc / 10bpc 設定）→ setOutputBits
//     NVIDIA Deep color: ドライバ設定「Deep color for 3D applications」（OGL_DEEP_COLOR_SCANOUT。NVAPI の DRS で読む）
//                 有効なら 10bit のウィンドウはドライバが合成の外で 10bit のまま出す（OpenGL 向けの名前だが、
//                 自前の DXGI スワップチェーン（D3D11）にも効く。実機 RTX 5000 Ada・SDR・ウィンドウ表示で確認済み）→ setDeepColorScanout
//
//   調べるのは 起動時・別モニターへの移動・アプリに戻ったとき・全画面の切り替え のときだけ（続けて来たきっかけは
//   50ms まとめて 1 回）。Desktop Duplication には表示の D3D11 のデバイス（swapchain のもの）を使い回す
//   （調べるたびにデバイスを作って捨てると、ドライバの中で 30〜70ms GUI スレッドが止まり、再生が数コマ飛んでいた）。
//   窓が別の GPU のモニターにあるときだけ、その GPU にデバイスを作る
//   限界: Deep color は「設定が有効か」までしか分からない（そのウィンドウが実際にその経路で出ているかは
//         公開 API では取れない）。設定が有効で色バッファが 10bit なら、その経路で出ているとみなす
// ==============================================================

#include <QString>

class QWindow;
class PlayerController;
struct ID3D11Device;

namespace DisplayProbe {
// device: 表示の D3D11 のデバイス（窓が出ている間ずっとあるもの）。nullptr なら調べるたびに作る
void install(QWindow* window, PlayerController* player, ID3D11Device* device);

// vsync の方針（NVIDIA ドライバの「垂直同期」= DRS の VSYNCMODE から決める。起動時に 1 回）
//   このアプリのプロファイルに設定があればそれ、なければ全体（ベース）プロファイル、それもなければ既定（アプリに任せる）
//     アプリに任せる / 強制オン / フリップ間隔 2〜4 → オン（swap interval 1、表示のペースを使う）
//     強制オフ                                    → オフ（swap interval 0、届いたらすぐ描く）
//     高速（Fast Sync）                            → 高速（swap interval 0、すぐ描く。ドライバが最新のコマを vblank で出す）
//     読めない（NVIDIA 以外・古いドライバ）          → オン
//   G-SYNC（VRR_MODE / VRR_APP_OVERRIDE）は表示（text）とログに出すだけ。実際に VRR で動いているときの拍の切り替えは
//   VblankClock が vblank の間隔を測って決める（VblankMeasure::VrrFit）（docs/RENDER_CORE.md 2.1「VRR のときの拍」）
struct VsyncPolicy {
    int     swapInterval = 1;
    bool    paced = true;
    QString text;
};
VsyncPolicy vsyncPolicy();
// 電源管理モード（ドライバの「電源管理モード」= DRS の PREFERRED_PSTATE）をログへ。表示用 GPU のクロックが下がる問題の切り分け用
void logPowerPolicy();
}

#endif // DISPLAYPROBE_H
