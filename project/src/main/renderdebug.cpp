#include "src/main/renderdebug.h"

#include <QDir>
#include <QFileInfo>

namespace RenderDebug {

bool enabled()
{
    static const bool on = qEnvironmentVariableIntValue("RENDER_DEBUG") == 1;
    return on;
}

QString csvPath(const char* fileName)
{
    const QString log = qEnvironmentVariable("CUDA_VIEWER_LOG_FILE").trimmed();
    const QString dir = log.isEmpty() ? QDir::currentPath() : QFileInfo(log).absolutePath();
    return QDir(dir).filePath(QString::fromUtf8(fileName));
}

} // namespace RenderDebug
