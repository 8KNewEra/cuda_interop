#ifndef QUICKINPUTFORWARDER_H
#define QUICKINPUTFORWARDER_H

// ==============================================================
// QuickInputForwarder
//
//   責任: 見える窓（PresentHost）に来た入力を、画面に出さない QQuickWindow（QQuickRenderControl で描く）へ渡すこと。
//   座標は同じ（見えない QQuickWindow は見える窓と同じ大きさ）。
//     ・マウス・ホイール・キー・ファイルのドロップ: 渡して、見える窓ではそれ以上処理しない（true）
//     ・フォーカス・カーソルの出入り: 渡すが、見える窓の既定の処理も続ける（false）
//   文字入力（IME）とショートカットは Qt が focusObject へ直接送るので、ここでは扱わない（PresentHost::focusObject）
// ==============================================================

class QEvent;
class QQuickWindow;

namespace QuickInputForwarder {
// 渡して処理を終えたら true
bool forward(QEvent* e, QQuickWindow* to);
}

#endif // QUICKINPUTFORWARDER_H
