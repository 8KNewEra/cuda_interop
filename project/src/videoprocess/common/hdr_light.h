#ifndef HDR_LIGHT_H
#define HDR_LIGHT_H

// ==============================================================
// 映像の中に書かれた HDR の明るさの情報（MaxCLL / MaxFALL と、作ったモニター）を、デコードせずにパケットから読む
//   HEVC / H.264: SEI の 144（content light level）と 137（mastering display）、147（優先する伝達特性。放送の HLG）。AV1: metadata OBU の 1 と 2
//   *_cuvid のデコーダはこの情報をコマに付けないので、開くときに最初の映像のパケットから読む（decode_thread::read_hdr_light）。
//   入れ物（mp4 / mkv）に書いてあるものは FFmpeg が読む（decode_thread::set_color_info）。FFmpeg・Qt に依存しない（単体で試せる）
//   壊れたデータでも範囲の外は読まない
// ==============================================================

#include <cstddef>
#include <cstdint>
#include <vector>

namespace hdrlight {

enum class Codec { Hevc, H264, Av1 };

struct Light {
    double maxCll = 0, maxFall = 0;                // nit。maxCll 0 = 無い
    double masteringMax = 0, masteringMin = 0;     // 作ったモニターの明るさ（nit）。masteringMax 0 = 無い
    double prim[3][2] = {}, white[2] = {};         // 作ったモニターの原色（R・G・B の x, y）と白。masteringMax があるとき
    int    preferredTrc = 0;                       // 映像の印より優先する伝達特性（H.273 の番号 = AVColorTransferCharacteristic）。0 = 無い
    bool any() const { return maxCll > 0 || masteringMax > 0; }
};

namespace detail {

inline uint32_t be16(const uint8_t* p) { return (uint32_t(p[0]) << 8) | p[1]; }
inline uint32_t be32(const uint8_t* p) { return (be16(p) << 16) | be16(p + 2); }

// どちらも p から size バイトが読めることを呼び出し側が確かめてから呼ぶ
inline void contentLight(const uint8_t* p, Light& out) { out.maxCll = be16(p); out.maxFall = be16(p + 2); }   // 4 バイト
// 24 バイト。order: 並びの i 番目が R・G・B のどれか。unit: 座標の 1、maxDiv / minDiv: 明るさの 1 nit
inline void mastering(const uint8_t* p, const int (&order)[3], double unit, double maxDiv, double minDiv, Light& out)
{
    for (int i = 0; i < 3; i++)
        for (int k = 0; k < 2; k++) out.prim[order[i]][k] = be16(p + 4 * i + 2 * k) / unit;
    for (int k = 0; k < 2; k++) out.white[k] = be16(p + 12 + 2 * k) / unit;
    out.masteringMax = be32(p + 16) / maxDiv;
    out.masteringMin = be32(p + 20) / minDiv;
}
constexpr int kSeiOrder[3] = { 1, 2, 0 };   // SEI は G・B・R の順
constexpr int kAv1Order[3] = { 0, 1, 2 };

// NAL 1 つ（ヘッダから）。戻り値: 画素のデータの NAL なら true（この後に SEI は来ないので終わってよい）
inline bool nal(const uint8_t* p, size_t n, Codec codec, Light& out)
{
    const size_t head = codec == Codec::Hevc ? 2 : 1;
    if (n <= head) return false;
    const int type = codec == Codec::Hevc ? (p[0] >> 1) & 0x3f : p[0] & 0x1f;
    if (codec == Codec::Hevc ? type < 32 : (type >= 1 && type <= 5)) return true;
    if (type != (codec == Codec::Hevc ? 39 : 6)) return false;

    std::vector<uint8_t> b;   // 00 00 03 の 03 を抜く
    b.reserve(n - head);
    int zeros = 0;
    for (size_t i = head; i < n; i++) {
        if (zeros >= 2 && p[i] == 3) { zeros = 0; continue; }
        zeros = p[i] == 0 ? zeros + 1 : 0;
        b.push_back(p[i]);
    }
    size_t i = 0;
    while (i + 2 <= b.size()) {
        size_t kind = 0, size = 0;
        while (i < b.size() && b[i] == 0xff) { kind += 255; i++; }
        if (i >= b.size()) break;
        kind += b[i++];
        while (i < b.size() && b[i] == 0xff) { size += 255; i++; }
        if (i >= b.size()) break;
        size += b[i++];
        if (size > b.size() - i) break;
        if (kind == 144 && size >= 4)  contentLight(&b[i], out);
        if (kind == 147 && size >= 1)  out.preferredTrc = b[i];
        if (kind == 137 && size >= 24) mastering(&b[i], kSeiOrder, 50000.0, 10000.0, 10000.0, out);
        i += size;
    }
    return false;
}

// 00 00 01 で区切られた並び（ts など）
inline void annexB(const uint8_t* p, size_t n, Codec codec, Light& out)
{
    auto next = [&](size_t from) {
        for (size_t i = from; i + 3 <= n; i++)
            if (p[i] == 0 && p[i + 1] == 0 && p[i + 2] == 1) return i;
        return n;
    };
    for (size_t s = next(0); s < n;) {
        const size_t a = s + 3, e = next(a);
        if (nal(p + a, e - a, codec, out)) return;
        s = e;
    }
}

// 長さ（lenSize バイト）＋ NAL の並び（mp4 / mkv）
inline void prefixed(const uint8_t* p, size_t n, size_t lenSize, Codec codec, Light& out)
{
    size_t i = 0;
    while (n - i > lenSize) {
        size_t len = 0;
        for (size_t k = 0; k < lenSize; k++) len = (len << 8) | p[i + k];
        i += lenSize;
        if (len > n - i) return;
        if (nal(p + i, len, codec, out)) return;
        i += len;
    }
}

inline bool leb128(const uint8_t* p, size_t n, size_t& i, uint64_t& v)
{
    v = 0;
    for (int k = 0; k < 8 && i < n; k++) {
        const uint8_t c = p[i++];
        v |= uint64_t(c & 0x7f) << (7 * k);
        if (!(c & 0x80)) return true;
    }
    return false;
}

inline void obus(const uint8_t* p, size_t n, Light& out)
{
    size_t i = 0;
    while (i < n) {
        const uint8_t h = p[i++];
        const int type = (h >> 3) & 15;
        if (h & 4) i++;                          // 拡張ヘッダ
        uint64_t size = 0;
        if (h & 2) { if (!leb128(p, n, i, size)) return; }
        else if (i <= n) size = n - i;
        if (i > n || size > n - i) return;
        if (type == 5) {                         // metadata
            const size_t end = i + size_t(size);
            size_t j = i;
            uint64_t kind = 0;
            if (leb128(p, end, j, kind)) {
                if (kind == 1 && end - j >= 4)  contentLight(p + j, out);
                if (kind == 2 && end - j >= 24) mastering(p + j, kAv1Order, 65536.0, 256.0, 16384.0, out);
            }
        }
        i += size_t(size);
    }
}

} // namespace detail

// extradata（FFmpeg の codecpar のもの。無ければ null, 0）と、最初の映像のパケット 1 つから読む。見つかったものだけ out に入れる
inline void read(Codec codec, const uint8_t* extra, size_t extraSize, const uint8_t* pkt, size_t pktSize, Light& out)
{
    using namespace detail;
    if (!extra) extraSize = 0;
    if (!pkt)   pktSize = 0;
    if (codec == Codec::Av1) {
        if (extraSize > 4 && extra[0] == 0x81) obus(extra + 4, extraSize - 4, out);   // av1C
        obus(pkt, pktSize, out);
        return;
    }
    // hvcC / avcC（先頭が 1）なら長さつき。そうでなければ 00 00 01 の区切り
    const size_t minSize = codec == Codec::Hevc ? 23 : 7;
    if (extraSize >= minSize && extra[0] == 1) {
        const size_t lenSize = (extra[codec == Codec::Hevc ? 21 : 4] & 3) + 1;
        if (codec == Codec::Hevc) {              // hvcC の中の SEI
            size_t i = 23;
            for (int a = 0; a < extra[22] && extraSize - i >= 3; a++) {
                int count = int(be16(extra + i + 1));
                i += 3;
                while (count-- > 0 && extraSize - i >= 2) {
                    const size_t len = be16(extra + i);
                    i += 2;
                    if (len > extraSize - i) { i = extraSize; break; }
                    nal(extra + i, len, codec, out);
                    i += len;
                }
            }
        }
        prefixed(pkt, pktSize, lenSize, codec, out);
    } else {
        annexB(extra, extraSize, codec, out);
        annexB(pkt, pktSize, codec, out);
    }
}

} // namespace hdrlight

#endif // HDR_LIGHT_H
