// ==============================================================
// HMD の中の操作パネル（docs/RENDER_CORE.md 10.1）: 出す・消す、置く場所、レーザー。絵と当たり判定は HmdPanel
//   トリガー: 出ていなければ出す、パネルの上なら押す、外なら閉じる。触らないと 4 秒（設定を開いていれば 10 秒、ファイル一覧は 20 秒）で消える
//   HmdOutput のスレッドから。毎コマ、beginFrame の後に update、endFrame の後に paint
// ==============================================================
#ifndef HMDCONTROLS_H
#define HMDCONTROLS_H

#include "src/qmlui/hmd/hmdpanel.h"
#include "src/qmlui/hmd/hmdsession.h"

class HmdControls
{
public:
    HmdPanel panel;
    int rayDown = 0;              // レーザーを、コントローラーの指す向き（aim）から下げる角度（度）

    HmdPanel::Action update(const HmdSession& session, const HmdSession::Frame& f, bool recentered, qint64 nowNs);
    void keep(qint64 nowNs);      // 触った: 消えるまでの時間を数え直す
    // 絵が変わっていれば描いて、ランタイムへ渡す（描くのに数 ms かかるので、コマを渡し終えた後に）
    bool paint(HmdSession& session, qint64 nowNs, std::string& error);
    const HmdSession::Overlay& overlay() const { return overlay_; }

private:
    void place(const HmdSession::Frame& f);
    void resize(int pixels);
    void close();

    HmdSession::Overlay overlay_;
    XrVector3f top_{};            // 板の上の辺のまん中。設定を開くと、ここから下に伸びる
    bool    open_ = false;
    bool    ready_ = false;       // 開いてから描いた絵がある（前の絵が一瞬見えないように）
    int     hand_ = 1;            // レーザーを出す手。最後にトリガーを引いた方
    qint64  hideAt_ = 0;
    QPointF moved_;               // 最後に「動いた」と見た位置
    QImage  image_, straight_;
};

#endif // HMDCONTROLS_H
