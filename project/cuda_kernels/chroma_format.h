// ==============================================================
// 色差の形式（4:2:0 / 4:2:2 / 4:4:4）と、その面の大きさ（docs/PLAN_CHROMA.md）
//   タイル分割の再生・書き出し・GPU 間の転送・VRAM の見積もりが、1.5 倍や h / 2 を直接書かずにここを使う。
//   .cu と C++ の両方から読む（FFmpeg にも Qt にも依存しない）
//
//   4:2:0・4:2:2 : 2 面（Y、U と V の交互）。NV12 / P010、NV16 / P216
//   4:4:4        : 3 面（Y、U、V）。YUV444P / YUV444P16
//   10bit はどれも上位詰め（値を 6 ビット左へ）
// ==============================================================
#ifndef CHROMA_FORMAT_H
#define CHROMA_FORMAT_H

enum ChromaFmt { CHROMA_420 = 0, CHROMA_422 = 1, CHROMA_444 = 2 };

// 面の数と、面 k（0 = Y、1 = UV か U、2 = V）の行数・1 行の要素数（w, h: Y の大きさ）
//   U / V の組は、幅が奇数でも最後の組を落とさない
constexpr int chromaPlanes(ChromaFmt c) { return c == CHROMA_444 ? 3 : 2; }
constexpr int planeRows (ChromaFmt c, int k, int h) { return k && c == CHROMA_420 ? h / 2 : h; }
constexpr int planeElems(ChromaFmt c, int k, int w) { return k && c != CHROMA_444 ? (w + 1) & ~1 : w; }
// 1 画素あたりの要素数（Y と色差の合計）
constexpr double chromaElemsPerPixel(ChromaFmt c) { return c == CHROMA_420 ? 1.5 : c == CHROMA_422 ? 2.0 : 3.0; }

// 表示用の名前と、ini に書く数（420 / 422 / 444）
constexpr const char* chromaName(ChromaFmt c) { return c == CHROMA_420 ? "4:2:0" : c == CHROMA_422 ? "4:2:2" : "4:4:4"; }
constexpr int       chromaCode(ChromaFmt c)     { return c == CHROMA_420 ? 420 : c == CHROMA_422 ? 422 : 444; }
constexpr ChromaFmt chromaFromCode(int code)    { return code == 444 ? CHROMA_444 : code == 422 ? CHROMA_422 : CHROMA_420; }

// FFmpeg の AVPixFmtDescriptor の log2_chroma_w / log2_chroma_h から（4:4:0 など、ほかの形式は呼ぶ前に除く）
constexpr ChromaFmt chromaFromLog2(int w, int h) { return h ? CHROMA_420 : w ? CHROMA_422 : CHROMA_444; }

#endif // CHROMA_FORMAT_H
