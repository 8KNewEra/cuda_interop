#ifndef HMDOUTPUT_H
#define HMDOUTPUT_H

// ==============================================================
// HMD（OpenXR。SteamVR など）への表示（QML の窓口: context property「hmd」。docs/RENDER_CORE.md 10）
//   専用のスレッドが、HMD の拍（90 Hz など）で engine の今のコマを両目に描いて渡す。画面の表示とは別の拍で、互いに待たない
//     VR の映像   : 頭の向きで見回す。立体なら左右の目に分ける
//     普通の映像  : 正面に置いたスクリーンに映す
//   コントローラー: トリガー = 操作パネル（HmdControls）、A / X = 再生 / 一時停止、B / Y = 正面を合わせる、スティック 左右 = 10 秒移動・上下 = スクリーンの大きさ
// ==============================================================

#include "src/qmlui/hmd/hmdpanel.h"

#include <QObject>
#include <QString>
#include <atomic>
#include <mutex>
#include <thread>

class VideoEngine;

class HmdOutput : public QObject
{
    Q_OBJECT
    Q_PROPERTY(bool    on     READ on     WRITE setOn NOTIFY changed)
    Q_PROPERTY(bool    busy   READ busy   NOTIFY changed)   // 終わりの途中（まだ始められない）
    Q_PROPERTY(QString status READ status NOTIFY changed)
    Q_PROPERTY(int     rayDown READ rayDown WRITE setRayDown NOTIFY rayDownChanged)   // レーザーを下げる角度（度。0..60）

public:
    explicit HmdOutput(VideoEngine* engine, QObject* parent = nullptr);
    ~HmdOutput() override;

    bool    on() const     { return on_; }
    bool    busy() const   { return thread_.joinable() && !on_; }
    QString status() const { return status_; }
    void    setOn(bool on);
    int     rayDown() const { return rayDown_; }
    void    setRayDown(int degrees);
    bool    showing() const { return showing_; }   // HMD に映っている（つながるのを待っている間は false）
    void    setPlayer(const HmdPlayer& p);         // 操作パネルに出す再生の状態
    void    setFiles(const HmdFiles& f);           // ファイル一覧の 1 ページ分
    // 警告・エラーの知らせ（MainView.qml が、PC のダイアログと同じものを渡す）。title が空なら消す
    Q_INVOKABLE void setAlert(bool error, const QString& title, const QString& text);

signals:
    void changed();
    void rayDownChanged();
    void playPause();
    void seek(double seconds);
    void seekTo(int frame);
    void openNeighbor(int step);
    void nextAudio();
    void setVolume(int value);
    void setSpeed(double ratio);
    void setVrProj(int value);
    void setVrStereo(int value);
    void openFiles();                              // ファイル一覧（HmdLibrary）
    void setFileTab(int tab);
    void turnFilePage(int step);
    void pickFile(quint64 serial, int index);
    void failed(QString text);
    void alertClosed();                            // HMD の中で知らせの OK を押した

private:
    void run();                              // スレッドの中身
    void loop(class HmdSession& session);
    void act(const HmdPanel::Action& a, quint64 listSerial);   // スレッドから: パネルで押されたもの（正面合わせは loop）
    void saveScreen();                       // スレッドから: スクリーンの大きさと距離を設定に覚える
    void postShowing();                      // スレッドから: 映り始めた
    void finished(const QString& error);     // スレッドが終わる直前に、GUI スレッドで

    VideoEngine* engine_;
    std::thread  thread_;
    std::atomic<bool> stop_{false};
    std::atomic<int>  rayDown_;
    bool    on_ = false, showing_ = false;
    std::mutex playerMutex_;
    HmdPlayer  player_;                      // playerMutex_
    HmdFiles   files_;                       // 同上
    HmdAlert   alert_;                       // 同上
    std::atomic<int> filesRev_{0}, alertRev_{0};   // files_・alert_ を替えるたびに増える
    QString status_;
    float   screenW_, screenDist_;           // スクリーンの幅（16:9 のとき）と距離（m）。スレッドだけが触る
};

#endif // HMDOUTPUT_H
