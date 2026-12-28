// ==============================================================
// 再生の音の出力先（QML の窓口: context property「audioRoute」。docs/DECODE_CORE.md）
//   いつもは Windows の既定。HMD に映している間は、HMD 用に選んだ出力先
//   GUI スレッドが決めて置き、audio_decode（別スレッド）が番号の変化に気づいて開き直す。ファイルは開き直さない
// ==============================================================
#ifndef AUDIO_ROUTE_H
#define AUDIO_ROUTE_H

#include <QAudioDevice>
#include <QMediaDevices>
#include <QObject>
#include <QString>
#include <QVariantList>

class AudioRoute : public QObject
{
    Q_OBJECT
    Q_PROPERTY(QVariantList options READ options NOTIFY changed)                // [{text, value}]。値は出力先の ID（"default" = Windows の既定）
    Q_PROPERTY(QString      hmdOutput READ hmdOutput WRITE setHmdOutput NOTIFY changed)   // HMD のときの出力先
public:
    explicit AudioRoute(QObject* parent = nullptr);

    QVariantList options() const;
    QString hmdOutput() const;
    void    setHmdOutput(const QString& id);
    void    nextHmdOutput();             // 次の出力先へ（HMD のパネル）
    QString hmdOutputName() const;       // HMD のパネルに出す名前
    void    setHmdOn(bool on);

    // ---- どのスレッドからでも ----
    static quint64 serial();                          // 出力先が変わるたびに増える
    static quint64 current(QAudioDevice& device);     // 今の出力先と、そのときの番号

signals:
    void changed();

private:
    void apply();                        // 今の出力先を決め直す

    QMediaDevices devices_;              // 出力先の増減と、既定の変更を知らせる
    bool hmdOn_ = false;
};

#endif // AUDIO_ROUTE_H
