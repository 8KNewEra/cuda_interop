#ifndef CHART_H
#define CHART_H

// ==============================================================
// 映像の代わりの絵（本体の「組のテクスチャ」RGBA16F と同じ役目）と、画面に出るはずの値
//   値の持ち方は HdrSwap の canvas と同じ（延ばした sRGB。1.0 = UI の白）。明るさ（nit）を UI の白で割ってから入れるので、
//   UI の白を変えても映像の明るさは変わらない
//   Qt に依存しない
// ==============================================================

#include <cstdint>
#include <string>
#include <vector>

struct Rgb { float r = 0, g = 0, b = 0; };

Rgb   nit709To2020(Rgb c);
Rgb   nit2020To709(Rgb c);
float extSrgb(float linear);         // リニア → 延ばした sRGB
float extSrgbInv(float v);
float pqCode(float nit);             // nit → 0..1023
float pqNit(float code);             // 0..1023 → nit
// 読み戻した値が期待どおりか。PQ は黒の近くがとても細かい（コード 20 で約 0.01 nit）ので、明るさの差が 0.05 nit 未満なら合格にする
bool  codeOk(int got, float want, bool pq);

// 絵の段の境目（上からの割合）: 明るさ / 色 / 階調 / 一様な灰色（UI を重ねる所）
constexpr float kRow1 = 0.20f, kRow2 = 0.40f, kRow3 = 0.54f;
constexpr float kFlatNit = 100, kRampTopNit = 2000;

struct Patch {
    std::string label;
    float x, y, w, h;                // 絵の中の位置（0..1）
    Rgb   nit;                       // BT.2020 のリニア（nit）
};

const std::vector<Patch>& chartPatches();
// w × h の絵を RGBA16F で作る
std::vector<uint16_t> makeChart(int w, int h, float uiWhiteNit);
uint16_t toHalf(float f);

#endif // CHART_H
