#ifndef NAL_UNITS_H
#define NAL_UNITS_H

// ==============================================================
// HEVC / H.264 のパケットを NAL に分ける（hdr_light.h・dovi_rpu.h で共用）
//   並び方は 2 通り: 長さ ＋ NAL（mp4 / mkv。lengthSize が 1〜4 を返す）と、00 00 01 の区切り（ts など。0 を返す）
//   FFmpeg・Qt に依存しない。壊れたデータでも範囲の外は読まない
// ==============================================================

#include <cstddef>
#include <cstdint>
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

} // namespace nalunits

#endif // NAL_UNITS_H
