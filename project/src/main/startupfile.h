#ifndef STARTUPFILE_H
#define STARTUPFILE_H
#include <QString>

// 起動時に渡されたファイル（エクスプローラーの「プログラムから開く」・関連付け・exe へのドロップ・コマンドライン）
//   あれば絶対パスを返し、作業フォルダを exe のフォルダに移す。エクスプローラーは作業フォルダを開いたファイルのフォルダなどに
//   するので、そのままだと setting.ini とログ（作業フォルダに置く）が画像のフォルダに作られ、ふだんの設定も読まれない。
//   ログ・設定を読む前に 1 回だけ呼ぶ（main）
QString takeStartupFile();

#endif // STARTUPFILE_H
