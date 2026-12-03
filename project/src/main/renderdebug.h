#ifndef RENDERDEBUG_H
#define RENDERDEBUG_H

// ==============================================================
// RenderDebug（描画の診断。docs/RENDER_CORE.md「診断」）
//   RENDER_DEBUG=1 のときだけ、描画まわりのログ（RENDER_LOG）と CSV を出す。エラー・警告は常に出す（qWarning）。
//   CSV は CUDA_VIEWER_LOG_FILE と同じフォルダ（無ければカレント）に書く: render_frames.csv / render_present.csv / render_gpu.csv
// ==============================================================

#include <QDebug>
#include <QString>

namespace RenderDebug {
bool    enabled();
QString csvPath(const char* fileName);
}

// 使い方: RENDER_LOG << "..." ;（文として使う。if の本体にするときは {} で囲む）
#define RENDER_LOG if (!RenderDebug::enabled()) {} else qDebug().noquote()

#endif // RENDERDEBUG_H
