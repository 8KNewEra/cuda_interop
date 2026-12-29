#ifndef VRSOURCE_H
#define VRSOURCE_H

#include <QSize>
#include <QString>
#include <QVariantList>
#include "cuda_kernels/vr_view.h"

struct AVCodecParameters;

// VR・立体の形式を決める（docs/IMG_PROCESS_CORE.md 8.2）
//   ファイルの記載（spherical / stereo3d）→ ファイル名 → 縦横比（VR と分かっているときの立体の並びだけ）。手で選んだものが優先
//   YouTube の EAC は記載を FFmpeg が読めないので、名前に目印が無ければ手で選ぶ
struct VrInfo
{
    enum Proj   { ProjUnknown = -1, Flat = 0, Full360, Half180, Partial, Fisheye, Cube, Eac };   // Partial = 正距円筒の一部（left 〜）
    int  proj = ProjUnknown;
    int  stereo = -1;                    // VrStereo。-1 = 分からない
    bool swapEyes = false;               // 右目が先
    int  packed = -1;                    // 半分に縮めて並べてある（1 / 0、-1 = 縦横比で決める）
    double left = 0, top = 0, right = 0, bottom = 0;   // Partial: 全周に対する、絵の外側の割合
    double angle = 180;                  // Fisheye: 円の直径の角度（度）
    bool   poleTurn = false;             // Cube: 上下の面が 180° 回っている（VrSource::poleTurn）
    int    facePad = 0;                  // Cube: 面のまわりの余白（画素）
    bool   multiview = false;            // MV-HEVC（左右の目が別の層。映すのは基本の映像だけ）
    QString unsupported;                 // 読めたが対応していない形式の名前
};
VrInfo vrFromFile(const AVCodecParameters* par, bool multilayer);   // multilayer = AV_DISPOSITION_MULTILAYER
// base = 拡張子を除いた名前、size = 向きを直した大きさ
VrInfo vrFromName(const QString& base, const QSize& size);

// 手で選んだもの（「モニター」タブの値。0 = 自動）。VR_PICK_OTHER から後ろは「その他」の中の選択肢（vrOtherPicks）
enum VrPick       { VR_PICK_AUTO = 0, VR_PICK_OFF, VR_PICK_360, VR_PICK_180, VR_PICK_OTHER,
                    VR_PICK_FISH180 = VR_PICK_OTHER, VR_PICK_FISH190, VR_PICK_FISH200, VR_PICK_FISH220, VR_PICK_CUBE, VR_PICK_EAC, VR_PICK_COUNT };
enum VrStereoPick { VR_STEREO_AUTO = 0, VR_STEREO_NONE, VR_STEREO_SBS, VR_STEREO_TB };
QVariantList vrOtherPicks();              // [{text, value}]
struct VrChoice { int proj = VR_PICK_AUTO, stereo = VR_STEREO_AUTO, eye = 0; };

struct VrResult
{
    VrSource source;
    QString  projFrom, stereoFrom;       // 自動で決めた根拠（"ファイルの記載: 360°" など。空 = 根拠なし）
    QString  text;                       // 動画情報（"360° · SBS · Left eye"。空 = VR でも立体でもない）
};
VrResult vrResolve(const VrInfo& file, const VrInfo& name, const VrChoice& pick, const QSize& size);

// 書き出すファイルの名前（base）に足す目印（"_360_TB" など）。足さなくても want と読めるとき・名前では表せないときは空
QString vrNameMark(const QString& base, const VrSource& want, const QSize& size);

#endif // VRSOURCE_H
