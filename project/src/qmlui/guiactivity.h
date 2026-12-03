#ifndef GUIACTIVITY_H
#define GUIACTIVITY_H

// ==============================================================
// GuiActivity（診断。RENDER_DEBUG=1 のときだけ記録する。GUI スレッドだけで使う）
//
//   責任: GUI スレッドが「いつ・何に」時間を使ったかを、主な処理の入口に置いた印（Scope）で覚えておき、
//   ある時間帯（拍が送られてから GUI スレッドに届くまで）にどの処理が GUI スレッドを塞いでいたかを返す（blame）。
//   印を置いた処理の外（Qt の内部・QML のタイマー・入力など）で塞がっていた分は other として返す。
//   PresentTrace が Present ごとの記録に書く（拍が遅れて届いた理由を調べる）。
//
//   印は入れ子にできる（tryPresent の中の upload など）。blame は一番外側の印で一番長く重なったものと、
//   その中で一番長く重なった 1 つ下の印を返す。覚えておくのは直近 256 個（1 秒分ほど）。
//   印ごとの回数・平均・最大も数える（takeStats。5 秒ごとの [present] の行に出す）。
//   UI の定期更新をどれだけ出したか（noteUi。1 = 性能 HUD / 2 = 動画情報 / 4 = 推移の記録）を、次の描画が読む（takeUi。
//   Present ごとの記録の ui_flushed: その描画が UI の変更を写したか）
// ==============================================================

#include <QtGlobal>
#include <QString>

class GuiActivity
{
public:
    class Scope
    {
    public:
        explicit Scope(const char* name);
        ~Scope();
        Scope(const Scope&) = delete;
        Scope& operator=(const Scope&) = delete;
    private:
        const char* name_;
        qint64      startNs_;
        int         depth_;
    };

    struct Blame {
        const char* top = nullptr;     // 一番長く重なった外側の印（nullptr = なし）
        const char* child = nullptr;   // その中で一番長く重なった 1 つ下の印
        double topMs = 0, childMs = 0;
        double otherMs = 0;            // 印のない処理で塞がっていた時間（時間帯の長さ − 外側の印と重なった時間）
    };
    // [fromNs, toNs] に重なった印（mono_now_ns の時計）
    static Blame blame(qint64 fromNs, qint64 toNs);
    // 印ごとの回数・平均・最大（前に読んでから。読んだら 0 に戻す）。例「upload 600 回 平均 0.35 最大 1.20ms」
    static QString takeStats();
    // UI の定期更新を出した（bits を足す）／前の描画から出した分を読んで 0 に戻す
    static void noteUi(int bits);
    static int  takeUi();
};

#endif // GUIACTIVITY_H
