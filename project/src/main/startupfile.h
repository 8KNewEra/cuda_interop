#ifndef STARTUPFILE_H
#define STARTUPFILE_H
#include <QString>

// 起動時に渡されたもの
// file: ファイル（エクスプローラーの「プログラムから開く」・関連付け・exe へのドロップ・コマンドライン）
//   あれば絶対パスを返し、作業フォルダを exe のフォルダに移す。エクスプローラーは作業フォルダを開いたファイルのフォルダなどに
//   するので、そのままだと setting.ini とログ（作業フォルダに置く）が画像のフォルダに作られ、ふだんの設定も読まれない。
// --hmd: 窓が出たら HMD に表示する（SteamVR の一覧から起動するとき。docs/RENDER_CORE.md 10.6）。作業フォルダは同じく exe のフォルダへ
//   ログ・設定を読む前に 1 回だけ呼ぶ（main）
struct StartupArgs
{
    QString file;          // 空 = 無し
    bool    hmd = false;
};
StartupArgs takeStartupArgs();

#endif // STARTUPFILE_H
