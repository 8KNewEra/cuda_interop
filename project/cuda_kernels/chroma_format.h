// ==============================================================
// 色差の形式（4:2:0 / 4:2:2 / 4:4:4）と、その面の大きさ（docs/PLAN_CHROMA.md）
//   書き出し（encode_rows / save_encode / 設定画面の VRAM の見積もり）が、1.5 倍や h / 2 を直接書かずにここを使う。
//   .cu と C++ の両方から読む（FFmpeg にも Qt にも依存しない）
//
//   4:2:0・4:2:2 : 2 面（Y、U と V の交互）。NV12 / P010、NV16 / P216
//   4:4:4        : 3 面（Y、U、V）。YUV444P / YUV444P16
//   10bit はどれも上位詰め（値を 6 ビット左へ）
// ==============================================================
#ifndef CHROMA_FORMAT_H
#define CHROMA_FORMAT_H

enum ChromaFmt { CHROMA_420 = 0, CHROMA_422 = 1, CHROMA_444 = 2 };

// 色差の行数（h: Y の行数）
constexpr int chromaRows(ChromaFmt c, int h) { return c == CHROMA_420 ? h / 2 : h; }
// 色差の 1 面の 1 行の要素数（w: Y の 1 行の画素数。U / V の組は、幅が奇数でも最後の組を落とさない）
constexpr int chromaRowElems(ChromaFmt c, int w) { return c == CHROMA_444 ? w : (w + 1) & ~1; }
// 1 画素あたりの要素数（Y と色差の合計）
constexpr double chromaElemsPerPixel(ChromaFmt c) { return c == CHROMA_420 ? 1.5 : c == CHROMA_422 ? 2.0 : 3.0; }

// 表示用の名前と、ini に書く数（420 / 422 / 444）
constexpr const char* chromaName(ChromaFmt c) { return c == CHROMA_420 ? "4:2:0" : c == CHROMA_422 ? "4:2:2" : "4:4:4"; }
constexpr int       chromaCode(ChromaFmt c)     { return c == CHROMA_420 ? 420 : c == CHROMA_422 ? 422 : 444; }
constexpr ChromaFmt chromaFromCode(int code)    { return code == 444 ? CHROMA_444 : code == 422 ? CHROMA_422 : CHROMA_420; }

#endif // CHROMA_FORMAT_H
