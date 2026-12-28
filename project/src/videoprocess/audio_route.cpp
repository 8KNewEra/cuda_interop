#include "src/videoprocess/audio_route.h"
#include "src/main/__global__.h"

#include <QDebug>
#include <atomic>
#include <mutex>

namespace {
const QString kDefault = QStringLiteral("default");
std::mutex g_mutex;
QAudioDevice g_device;              // g_mutex。空 = AudioRoute がまだ無い
std::atomic<quint64> g_serial{0};

QString idOf(const QAudioDevice& d) { return QString::fromLatin1(d.id()); }
} // namespace

AudioRoute::AudioRoute(QObject* parent) : QObject(parent)
{
    connect(&devices_, &QMediaDevices::audioOutputsChanged, this, [this] { apply(); emit changed(); });
    apply();
}

QVariantList AudioRoute::options() const
{
    QVariantList list;
    auto add = [&](const QString& text, const QString& value) { list << QVariantMap{ { QStringLiteral("text"), text }, { QStringLiteral("value"), value } }; };
    add(tr("Windows の既定"), kDefault);
    bool found = false;
    const QString now = hmdOutput();
    for (const QAudioDevice& d : QMediaDevices::audioOutputs()) {
        add(d.description(), idOf(d));
        found = found || idOf(d) == now;
    }
    if (now != kDefault && !found) add(tr("%1（未接続）").arg(g_AppSettings.hmd_audio_name), now);
    return list;
}

// 選んでいなければ、PICO Connect の出力先を探す
QString AudioRoute::hmdOutput() const
{
    if (!g_AppSettings.hmd_audio.isEmpty()) return g_AppSettings.hmd_audio;
    for (const QAudioDevice& d : QMediaDevices::audioOutputs())
        if (d.description().contains(QLatin1String("pico"), Qt::CaseInsensitive)) return idOf(d);
    return kDefault;
}

void AudioRoute::setHmdOutput(const QString& id)
{
    if (id.isEmpty() || id == g_AppSettings.hmd_audio) return;
    g_AppSettings.hmd_audio = id;
    g_AppSettings.hmd_audio_name.clear();
    for (const QAudioDevice& d : QMediaDevices::audioOutputs()) if (idOf(d) == id) g_AppSettings.hmd_audio_name = d.description();
    apply();
    emit changed();
}

void AudioRoute::nextHmdOutput()
{
    const QList<QAudioDevice> all = QMediaDevices::audioOutputs();
    const QString now = hmdOutput();
    int at = -1;   // -1 = Windows の既定
    for (int i = 0; i < all.size(); ++i) if (idOf(all[i]) == now) at = i;
    setHmdOutput(at + 1 < all.size() ? idOf(all[at + 1]) : kDefault);
}

QString AudioRoute::hmdOutputName() const
{
    const QString id = hmdOutput();
    for (const QAudioDevice& d : QMediaDevices::audioOutputs()) if (idOf(d) == id) return d.description();
    return tr("Windows\nの既定");   // パネルでは 2 行に出す。選んだ出力先がつながっていないときも、既定から出る
}

void AudioRoute::setHmdOn(bool on)
{
    if (hmdOn_ == on) return;
    hmdOn_ = on;
    apply();
}

void AudioRoute::apply()
{
    QAudioDevice device = QMediaDevices::defaultAudioOutput();
    if (hmdOn_) {
        const QString id = hmdOutput();
        for (const QAudioDevice& d : QMediaDevices::audioOutputs()) if (idOf(d) == id) device = d;
    }
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        if (device.id() == g_device.id()) return;
        g_device = device;
        ++g_serial;
    }
    qInfo().noquote() << "[audio] 出力先:" << device.description();
}

quint64 AudioRoute::serial() { return g_serial.load(std::memory_order_acquire); }

quint64 AudioRoute::current(QAudioDevice& device)
{
    std::lock_guard<std::mutex> lock(g_mutex);
    device = g_device.isNull() ? QMediaDevices::defaultAudioOutput() : g_device;
    return g_serial;
}
