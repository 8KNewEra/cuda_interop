#ifndef NAL_UNITS_H
#define NAL_UNITS_H

// ==============================================================
// HEVC / H.264 のパケットを NAL に分ける（hdr_light.h・dovi_rpu.h で共用）。MV-HEVC（立体）から基本の映像だけを残す
//   並び方は 2 通り: 長さ ＋ NAL（mp4 / mkv。lengthSize が 1〜4 を返す）と、00 00 01 の区切り（ts など。0 を返す）
//   FFmpeg・Qt に依存しない。壊れたデータでも範囲の外は読まない
// ==============================================================

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace nalunits {

// 長さのバイト数。extra: FFmpeg の extradata（hvcC / avcC は先頭が 1）。区切りの並びなら 0
inline size_t lengthSize(bool hevc, const uint8_t* extra, size_t extraSize)
{
    if (!extra || extraSize < size_t(hevc ? 23 : 7) || extra[0] != 1) return 0;
    return size_t(extra[hevc ? 21 : 4] & 3) + 1;
}

// NAL ごとに f(先頭, バイト数) を呼ぶ。f が true を返したら終わり
template <class F>
void forEach(const uint8_t* p, size_t n, size_t lenSize, F f)
{
    if (!p) return;
    if (lenSize > 0) {
        for (size_t i = 0; n - i > lenSize;) {
            size_t len = 0;
            for (size_t k = 0; k < lenSize; k++) len = (len << 8) | p[i + k];
            i += lenSize;
            if (len > n - i || f(p + i, len)) return;
            i += len;
        }
        return;
    }
    auto next = [&](size_t from) {
        for (size_t i = from; i + 3 <= n; i++)
            if (p[i] == 0 && p[i + 1] == 0 && p[i + 2] == 1) return i;
        return n;
    };
    for (size_t s = next(0); s < n;) {
        const size_t a = s + 3, e = next(a);
        if (f(p + a, e - a)) return;
        s = e;
    }
}

// NAL の中身（ヘッダの head バイトの後）。00 00 03 の 03 を抜く
inline std::vector<uint8_t> payload(const uint8_t* p, size_t n, size_t head)
{
    std::vector<uint8_t> b;
    if (n <= head) return b;
    b.reserve(n - head);
    int zeros = 0;
    for (size_t i = head; i < n; i++) {
        if (zeros >= 2 && p[i] == 3) { zeros = 0; continue; }
        zeros = p[i] == 0 ? zeros + 1 : 0;
        b.push_back(p[i]);
    }
    return b;
}

// ---- MV-HEVC（空間ビデオなど。1 本の映像に左右の目が層で入っている）----
//   NVDEC（Blackwell より前）は基本の層（層 0）しかデコードできない。もう一方の目の層を渡さず、普通の HEVC と同じにする
inline int hevcLayer(const uint8_t* p) { return ((p[0] & 1) << 5) | (p[1] >> 3); }

// 長さ ＋ NAL のパケットから層 0 以外を抜いて詰める。戻り値 = 残ったバイト数（層 0 だけなら n のまま、何も書かない）
//   write = false なら数えるだけ（書けないパケットを写す前に、要るかを見る）
inline size_t keepBaseLayer(uint8_t* p, size_t n, size_t lenSize, bool write)
{
    if (!p || lenSize == 0) return n;
    bool layered = false;
    auto pass = [&](bool move) {
        size_t out = 0, i = 0;
        bool picture = false;
        while (n - i > lenSize) {
            size_t len = 0;
            for (size_t k = 0; k < lenSize; k++) len = (len << 8) | p[i + k];
            if (len > n - i - lenSize) break;                       // 壊れている: 残りはそのまま
            const uint8_t* q = p + i + lenSize;
            const int type = len >= 2 ? (q[0] >> 1) & 0x3f : -1, layer = len >= 2 ? hevcLayer(q) : 0;
            const bool strayed = type == 39 && picture;             // もう一方の目の SEI が層 0 と書かれているもの（iPhone）
            layered = layered || layer > 0;
            if (layer == 0 && type >= 0 && type < 32) picture = true;
            const size_t whole = lenSize + len;
            if (layer == 0 && !strayed) {
                if (move && out != i) std::memmove(p + out, p + i, whole);
                out += whole;
            }
            i += whole;
        }
        if (move && out != i) std::memmove(p + out, p + i, n - i);
        return out + (n - i);
    };
    const size_t left = pass(false);
    if (!layered) return n;
    return write ? pass(true) : left;
}

// hvcC（FFmpeg の extradata。もう一方の目の設定が後ろにつないである）から層 0 以外を抜いたもの。抜くものが無い・読めないなら空
inline std::vector<uint8_t> baseLayerConfig(const uint8_t* c, size_t n)
{
    if (lengthSize(true, c, n) == 0) return {};
    std::vector<uint8_t> r(c, c + 23);
    size_t i = 23;
    int arrays = 0;
    bool layered = false;
    for (int a = 0; a < c[22]; a++) {
        if (n - i < 3) return {};
        std::vector<uint8_t> nals;
        const uint8_t kind = c[i];
        const int count = (c[i + 1] << 8) | c[i + 2];
        int kept = 0;
        i += 3;
        for (int k = 0; k < count; k++) {
            if (n - i < 2) return {};
            const size_t len = (size_t(c[i]) << 8) | c[i + 1];
            if (len > n - i - 2) return {};
            if (len >= 2 && hevcLayer(c + i + 2) > 0) {
                layered = true;
            } else {
                nals.insert(nals.end(), c + i, c + i + 2 + len);
                kept++;
            }
            i += len + 2;
        }
        if (kept == 0) continue;
        r.insert(r.end(), { kind, uint8_t(kept >> 8), uint8_t(kept) });
        r.insert(r.end(), nals.begin(), nals.end());
        arrays++;
    }
    if (!layered) return {};
    r[22] = uint8_t(arrays);
    return r;
}

} // namespace nalunits

#endif // NAL_UNITS_H
