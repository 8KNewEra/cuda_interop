#include "src/qmlui/present/quickinputforwarder.h"

#include <QCoreApplication>
#include <QQuickWindow>
#include <QMouseEvent>
#include <QDropEvent>
#include <QWheelEvent>
#include <QKeyEvent>
#include <QFocusEvent>
#include <QEnterEvent>

namespace {
// 同じイベントのオブジェクトを別の窓へ送ると、押下中の点の状態（掴んでいる item）が混ざるので、作り直して送る
bool forwardMouse(QMouseEvent* me, QQuickWindow* to)
{
    QMouseEvent m(me->type(), me->position(), me->scenePosition(), me->globalPosition(),
                  me->button(), me->buttons(), me->modifiers(), me->pointingDevice());
    m.setTimestamp(me->timestamp());   // ダブルクリック・フリックの速さの判定に使う
    QCoreApplication::sendEvent(to, &m);
    me->setAccepted(m.isAccepted());
    return true;
}

bool forwardWheel(QWheelEvent* we, QQuickWindow* to)
{
    QWheelEvent w(we->position(), we->globalPosition(), we->pixelDelta(), we->angleDelta(), we->buttons(),
                  we->modifiers(), we->phase(), we->inverted(), Qt::MouseEventNotSynthesized, we->pointingDevice());
    w.setTimestamp(we->timestamp());
    QCoreApplication::sendEvent(to, &w);
    we->setAccepted(w.isAccepted());
    return true;
}

// ファイルのドラッグ＆ドロップ。受けるかは QML の DropArea が決め、その答えを見える窓が受けたイベントに残す（Windows へ返る）
bool forwardDrop(QDropEvent* de, QQuickWindow* to)
{
    QCoreApplication::sendEvent(to, de);
    // 開くだけなので、いつも「コピー」と答える（「移動」と答えると、渡した側が元のファイルを消すことがある）
    if (de->isAccepted() && (de->possibleActions() & Qt::CopyAction)) de->setDropAction(Qt::CopyAction);
    return true;
}
} // namespace

bool QuickInputForwarder::forward(QEvent* e, QQuickWindow* to)
{
    if (!to) return false;
    switch (e->type()) {
    case QEvent::MouseButtonPress:
    case QEvent::MouseButtonRelease:
    case QEvent::MouseButtonDblClick:
    case QEvent::MouseMove:
        return forwardMouse(static_cast<QMouseEvent*>(e), to);
    case QEvent::Wheel:
        return forwardWheel(static_cast<QWheelEvent*>(e), to);
    case QEvent::KeyPress:
    case QEvent::KeyRelease:
        QCoreApplication::sendEvent(to, e);
        return true;
    case QEvent::DragEnter:
    case QEvent::DragMove:
    case QEvent::Drop:
        return forwardDrop(static_cast<QDropEvent*>(e), to);
    case QEvent::DragLeave:
        QCoreApplication::sendEvent(to, e);
        return true;
    case QEvent::FocusIn:
    case QEvent::FocusOut: {
        auto* fe = static_cast<QFocusEvent*>(e);
        QFocusEvent f(fe->type(), fe->reason());
        QCoreApplication::sendEvent(to, &f);
        return false;
    }
    case QEvent::Enter: {
        auto* ee = static_cast<QEnterEvent*>(e);
        QEnterEvent en(ee->position(), ee->scenePosition(), ee->globalPosition());
        QCoreApplication::sendEvent(to, &en);
        return false;
    }
    case QEvent::Leave: {
        QEvent l(QEvent::Leave);
        QCoreApplication::sendEvent(to, &l);
        return false;
    }
    default:
        return false;
    }
}
