#pragma once
// 起動の引数（README.md の「起動の引数」と同じ）

#include <QSize>
#include <QString>
#include <QStringList>

struct ProtoOptions
{
    QSize   src{15360, 8640};       // --src WxH     CUDA の元画像の大きさ（処理はこの解像度のまま）
    bool    src16    = false;       // --fmt rgba16  元画像を 16bit にする（既定は rgba8）
    bool    disp16f  = false;       // --disp rgba16f 画面用テクスチャを半精度にする（既定は元画像に合わせる）
    bool    fence    = false;       // --mode fence  CUDA と D3D11 の順番を共有フェンスで取る（既定は map: 登録して map / unmap）
    bool    animate  = true;        // --static      元画像を最初に 1 回だけ描く（既定は毎コマ描き直す = デコードの書き込みの代わり）
    int     secs     = 20;          // --secs N      N 秒で終わる（0 なら Esc まで）
    int     warmupMs = 2000;        // --warmup MS   まとめから除く起動直後の時間
    QSize   win{1920, 1080};        // --win WxH     最初の窓の大きさ（論理ピクセル）
    bool    fullscreen = false;     // --fullscreen  枠なし全画面で始める（F11 で切り替え）
    bool    tenBit   = true;        // --bits 8|10   スワップチェーンの形式（既定 10 = R10G10B10A2）
    QString csv      = QStringLiteral("proto_frames.csv");   // --csv PATH  1 コマ 1 行の記録。まとめは同じ場所の *_summary.txt

    static bool parse(const QStringList& args, ProtoOptions& out, QString* error);
    static QString usage();
    QString describe() const;
};
