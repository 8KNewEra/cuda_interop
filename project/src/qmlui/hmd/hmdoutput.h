#ifndef HMDOUTPUT_H
#define HMDOUTPUT_H

// ==============================================================
// HMD（OpenXR。SteamVR など）への表示（QML の窓口: context property「hmd」。docs/RENDER_CORE.md 10）
//   専用のスレッドが、HMD の拍（90 Hz など）で engine の今のコマを両目に描いて渡す。画面の表示とは別の拍で、互いに待たない
//     VR の映像   : 頭の向きで見回す。立体なら左右の目に分ける
//     普通の映像  : 正面に置いたスクリーンに映す
//   コントローラー: トリガー・A / X = 再生 / 一時停止、B / Y = 正面を合わせる、スティック 左右 = 10 秒移動・上下 = スクリーンの大きさ
// ==============================================================

#include <QObject>
#include <QString>
#include <atomic>
#include <thread>

class VideoEngine;

class HmdOutput : public QObject
{
    Q_OBJECT
    Q_PROPERTY(bool    on     READ on     WRITE setOn NOTIFY changed)
    Q_PROPERTY(bool    busy   READ busy   NOTIFY changed)   // 終わりの途中（まだ始められない）
    Q_PROPERTY(QString status READ status NOTIFY changed)

public:
    explicit HmdOutput(VideoEngine* engine, QObject* parent = nullptr) : QObject(parent), engine_(engine) {}
    ~HmdOutput() override;

    bool    on() const     { return on_; }
    bool    busy() const   { return thread_.joinable() && !on_; }
    QString status() const { return status_; }
    void    setOn(bool on);

signals:
    void changed();
    void playPause();
    void seek(double seconds);
    void failed(QString text);

private:
    void run();                              // スレッドの中身
    void loop(class HmdSession& session);
    void post(const QString& status);        // スレッドから: 状態の文を変える
    void finished(const QString& error);     // スレッドが終わる直前に、GUI スレッドで

    VideoEngine* engine_;
    std::thread  thread_;
    std::atomic<bool> stop_{false};
    bool    on_ = false;
    QString status_;
    float   screenW_ = 2.6f;                 // スクリーンの幅（m。16:9 のとき）。スレッドだけが触る。終えても覚えておく
};

#endif // HMDOUTPUT_H
