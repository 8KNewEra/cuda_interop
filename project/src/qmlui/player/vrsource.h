#ifndef VRSOURCE_H
#define VRSOURCE_H

#include <QSize>
#include <QString>
#include "cuda_kernels/vr_view.h"

struct AVCodecParameters;

// VR・立体の形式を決める（docs/IMG_PROCESS_CORE.md 8.2）
//   ファイルの記載（spherical / stereo3d）→ ファイル名 → 縦横比（VR と分かっているときの立体の並びだけ）。手で選んだものが優先
struct VrInfo
{
    enum Proj   { ProjUnknown = -1, Flat = 0, Full360, Half180, Partial };   // Partial = 正距円筒の一部（bounds）
    int  proj = ProjUnknown;
    int  stereo = -1;                    // VrStereo。-1 = 分からない
    bool swapEyes = false;               // 右目が先
    int  packed = -1;                    // 半分に縮めて並べてある（1 / 0、-1 = 縦横比で決める）
    double left = 0, top = 0, right = 0, bottom = 0;   // Partial: 全周に対する、絵の外側の割合
    QString unsupported;                 // 読めたが対応していない形式の名前（"キューブマップ" など）
};
VrInfo vrFromFile(const AVCodecParameters* par);
// base = 拡張子を除いた名前、size = 向きを直した大きさ
VrInfo vrFromName(const QString& base, const QSize& size);

// 手で選んだもの（VR タブの値。0 = 自動）
enum VrPick       { VR_PICK_AUTO = 0, VR_PICK_OFF, VR_PICK_360, VR_PICK_180 };
enum VrStereoPick { VR_STEREO_AUTO = 0, VR_STEREO_NONE, VR_STEREO_SBS, VR_STEREO_TB };
struct VrChoice { int proj = VR_PICK_AUTO, stereo = VR_STEREO_AUTO, eye = 0; };

struct VrResult
{
    VrSource source;
    QString  projFrom, stereoFrom;       // 自動で決めた根拠（"ファイルの記載: 360°" など。空 = 根拠なし）
    QString  text;                       // 動画情報（"360° · SBS · Left"。空 = VR でも立体でもない）
};
VrResult vrResolve(const VrInfo& file, const VrInfo& name, const VrChoice& pick, const QSize& size);

#endif // VRSOURCE_H
