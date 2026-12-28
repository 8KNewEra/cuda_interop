// 見せる絵（RGBA 8bit）。作る（確認用の部屋・図）か、ファイルから読む（Windows の WIC。jpg・png など）
#ifndef IMAGE_H
#define IMAGE_H

#include <cstdint>
#include <string>
#include <vector>

struct Image
{
    int w = 0, h = 0;
    std::vector<uint8_t> px;   // w × h × 4
    bool ok() const { return w > 0 && !px.empty(); }
};

Image makeRoom360(int w);        // 360° の部屋（正距円筒、w × w/2）
Image makeRoom180(int w);        // 180° の部屋の左右（1:1 を 2 枚、w × w/2）。目の間隔 64 mm の立体
Image makeChart(int w);          // 16:9 の平らな図（細かさ・階調）
Image halfSize(const Image& s);  // 縦横半分（ミップマップ用）
bool savePng(const Image& im, const std::wstring& path);
Image loadImage(const std::wstring& path, std::string& error);

#endif // IMAGE_H
