// 動画の一覧に出す小さな絵を 1 枚作る（HMD のファイル一覧。docs/RENDER_CORE.md 10.2）
//   CPU で、映像 1 本につきキーフレームを 1 つだけデコードする。タイル分割の動画は、タイルごとに縮めて並べる
//   GPU は使わない（再生と取り合わない）。呼んだスレッドだけで動くので、優先度は呼ぶ側で下げられる
#ifndef THUMBNAIL_H
#define THUMBNAIL_H

#include <QImage>
#include <QSize>
#include <QString>
#include <atomic>

// 長さの 1 割の所の絵を、box に収まる大きさで返す。作れなければ空（理由は問わない。一覧では絵なしで出す）
//   stop が立つと、途中でやめて空を返す
QImage videoThumbnail(const QString& path, QSize box, const std::atomic<bool>& stop);

#endif // THUMBNAIL_H
