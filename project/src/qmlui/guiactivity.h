#ifndef GUIACTIVITY_H
#define GUIACTIVITY_H

// ==============================================================
// GuiActivity（診断。RENDER_DEBUG=1 のときだけ記録する。GUI スレッド）
//   主な処理の入口に置いた印（Scope。入れ子可）で GUI スレッドの使い道を覚え、ある時間帯を一番塞いでいた処理を返す（blame）。
//   印の外（Qt の内部・QML・入力）は other。印ごとの回数・平均・最大（takeStats）と、出した UI の通知（noteUi / takeUi）も数える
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
