#ifndef DOVI_RPU_H
#define DOVI_RPU_H

// ==============================================================
// Dolby Vision のコマごとの補正の情報（RPU）を、HEVC のパケットから読む（docs/PLAN_HDR.md 6）
//   RPU は種類 62 の NAL で、コマの画素のデータの後ろに入っている。*_cuvid のデコーダは渡してくれないので、送る前のパケットから読む
//   （nvgpudecode::send_video_packet）。使うのは補正と行列、素材の最大の明るさだけ。プロファイル 5（補正用の 2 本目の映像が無いもの）用
//   FFmpeg・Qt に依存しない（単体で試せる）。壊れたデータでも範囲の外は読まず、読めなければ false
// ==============================================================

#include "cuda_kernels/dovi_color.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace dovi {

struct Rpu {
    DoviParams params = doviDefault();
    double peakNit = 0;                   // 素材の最大の明るさ（MaxCLL、無ければ作ったモニターの最大）。0 = 書いていない
};

namespace detail {

class Bits {
public:
    Bits(const uint8_t* p, size_t n) : p_(p), end_(n * 8) {}
    bool ok() const { return ok_; }
    uint32_t u(int n)                     // n <= 32
    {
        if (size_t(n) > end_ - pos_) { ok_ = false; pos_ = end_; return 0; }
        uint64_t v = 0;
        for (int i = 0; i < n; i++, pos_++) v = (v << 1) | ((p_[pos_ >> 3] >> (7 - (pos_ & 7))) & 1);
        return uint32_t(v);
    }
    int s16() { return int16_t(u(16)); }
    uint32_t ue()
    {
        int zeros = 0;
        while (ok_ && !u(1))
            if (++zeros > 31) { ok_ = false; return 0; }
        return ok_ ? (1u << zeros) - 1 + u(zeros) : 0;
    }
    int se() { const uint32_t v = ue(); return v & 1 ? int((v + 1) / 2) : -int(v / 2); }
    void align() { pos_ = (pos_ + 7) & ~size_t(7); if (pos_ > end_) { pos_ = end_; ok_ = false; } }
    void skip(size_t n) { if (n > end_ - pos_) { ok_ = false; pos_ = end_; } else pos_ += n; }
    size_t pos() const { return pos_; }
private:
    const uint8_t* p_;
    size_t pos_ = 0, end_;
    bool   ok_ = true;
};

} // namespace detail

// 前のコマの情報を使い回す RPU があるので、読んだものを覚えておく。1 本の映像に 1 つ。パケットはデコードの順に渡す
class Reader {
public:
    // extra: FFmpeg の extradata（先頭が 1 なら、パケットは「長さ ＋ NAL」の並び。そうでなければ 00 00 01 の区切り）
    std::optional<Rpu> read(const uint8_t* extra, size_t extraSize, const uint8_t* p, size_t n)
    {
        const uint8_t* nal = nullptr;     // 最後に見つけたもの（1 コマに 1 つ）
        size_t len = 0;
        auto found = [&](const uint8_t* q, size_t m) { if (m > 3 && ((q[0] >> 1) & 0x3f) == 62) { nal = q; len = m; } };
        if (extra && extraSize >= 23 && extra[0] == 1) {
            const size_t head = (extra[21] & 3) + 1;
            for (size_t i = 0; n - i > head;) {
                size_t m = 0;
                for (size_t k = 0; k < head; k++) m = (m << 8) | p[i + k];
                i += head;
                if (m > n - i) break;
                found(p + i, m);
                i += m;
            }
        } else {
            size_t start = n;
            for (size_t i = 0; i + 3 <= n; i++) {
                if (p[i] || p[i + 1] || p[i + 2] != 1) continue;
                if (start < n) found(p + start, i - start);
                start = i + 3;
                i += 2;
            }
            if (start < n) found(p + start, n - start);
        }
        if (!nal) return std::nullopt;

        std::vector<uint8_t> b;           // 00 00 03 の 03 を抜く
        b.reserve(len);
        int zeros = 0;
        for (size_t i = 2; i < len; i++) {
            if (zeros >= 2 && nal[i] == 3) { zeros = 0; continue; }
            zeros = nal[i] == 0 ? zeros + 1 : 0;
            b.push_back(nal[i]);
        }
        return parse(b.data(), b.size());
    }

private:
    struct Mapping { DoviCurve curve[3]; };
    struct Color   { float ycc2rgb[9], offset[3], rgb2lms[9]; double sourceMaxNit; };
    std::array<std::optional<Mapping>, 16> maps_;
    std::array<std::optional<Color>, 16>   colors_;
    // 映像の形式（毎コマ書かれるとは限らない）
    int  coefType_ = 0, denom_ = 23, blDepth_ = 10;
    bool residualOff_ = true, known_ = false;

    std::optional<Rpu> parse(const uint8_t* p, size_t n)
    {
        detail::Bits b(p, n);
        if (b.u(8) != 25 || b.u(6) != 2) return std::nullopt;   // 先頭の印と rpu_type
        const uint32_t format = b.u(11);
        b.u(4); b.u(4);                                          // vdr_rpu_profile / level
        if (b.u(1)) {                                            // vdr_seq_info_present_flag
            b.u(1);                                              // chroma_resampling_explicit_filter_flag
            coefType_ = int(b.u(2));
            denom_ = coefType_ == 0 ? int(b.ue()) : 32;
            b.u(2); b.u(1);                                      // vdr_rpu_normalized_idc / bl_video_full_range_flag
            if ((format & 0x700) != 0) return std::nullopt;
            blDepth_ = int(b.ue()) + 8;
            b.ue(); b.ue();                                      // el / vdr の bit_depth_minus8
            b.u(1); b.u(3); b.u(1);                              // spatial_resampling_filter / reserved / el_spatial_resampling_filter
            residualOff_ = b.u(1) != 0;
            known_ = b.ok() && coefType_ == 0 && denom_ >= 13 && denom_ <= 32 && blDepth_ == 10;
        }
        if (!known_ || !b.ok()) return std::nullopt;
        const bool hasColor = b.u(1) != 0;                       // vdr_dm_metadata_present_flag
        const bool usePrev  = b.u(1) != 0;                       // use_prev_vdr_rpu_flag
        const uint32_t id = b.ue();
        if (!b.ok() || id >= maps_.size()) return std::nullopt;
        if (!usePrev) {
            Mapping m = {};
            if (!parseMapping(b, m)) return std::nullopt;
            maps_[id] = m;
        }
        if (!maps_[id]) return std::nullopt;

        Rpu out;
        for (int c = 0; c < 3; c++) out.params.curve[c] = maps_[id]->curve[c];
        if (hasColor) {
            const uint32_t affected = b.ue(), current = b.ue();
            b.ue();                                              // scene_refresh_flag
            if (!b.ok() || affected >= colors_.size() || current >= colors_.size()) return std::nullopt;
            Color c;
            parseColor(b, c);
            if (!b.ok()) return std::nullopt;
            colors_[affected] = c;
            if (!colors_[current]) return std::nullopt;
            last_ = *colors_[current];
            maxCll_ = parseMaxCll(b, maxCll_);
        }
        if (last_) {
            for (int i = 0; i < 9; i++) { out.params.ycc2rgb[i] = last_->ycc2rgb[i]; out.params.rgb2lms[i] = last_->rgb2lms[i]; }
            for (int i = 0; i < 3; i++) out.params.offset[i] = last_->offset[i];
            out.peakNit = maxCll_ > 0 ? maxCll_ : last_->sourceMaxNit;
        }
        return out;
    }
    std::optional<Color> last_;
    double maxCll_ = 0;

    float coef(detail::Bits& b) const     // 整数部 ＋ denom_ ビットの小数部
    {
        const int i = b.se();
        return float(double(i) + double(b.u(denom_)) / double(uint64_t(1) << denom_));
    }

    bool parseMapping(detail::Bits& b, Mapping& m) const
    {
        b.ue(); b.ue();                                          // mapping_color_space / mapping_chroma_format_idc
        for (DoviCurve& c : m.curve) {
            const uint32_t pivots = b.ue() + 2;
            if (!b.ok() || pivots > kDoviPieces + 1) return false;
            c.pieces = int(pivots) - 1;
            uint32_t v = 0;                                      // 前の境目との差で書いてある
            for (uint32_t i = 0; i < pivots; i++) { v += b.u(blDepth_); c.pivot[i] = float(v) / float((1 << blDepth_) - 1); }
        }
        if (!residualOff_) return false;                         // 2 本目の映像（プロファイル 7）は扱わない
        if (b.ue() != 0 || b.ue() != 0) return false;            // 画面を分けた補正
        for (int k = 0; k < 3; k++) {
            DoviCurve& c = m.curve[k];
            for (int i = 0; i < c.pieces; i++) {
                const uint32_t method = b.ue();
                if (!b.ok()) return false;
                if (method == 0) {                               // 多項式
                    const uint32_t order = b.ue() + 1;
                    if (!b.ok() || order > 2) return false;
                    if (order == 1 && b.u(1)) return false;      // linear_interp_flag（使われた例が無い）
                    for (uint32_t j = 0; j <= order; j++) c.poly[i][j] = coef(b);
                } else if (method == 1 && k > 0) {               // MMR
                    const uint32_t order = b.u(2) + 1;
                    if (order > 3) return false;
                    c.mmrOrder[i] = int(order);
                    c.poly[i][0] = coef(b);
                    for (uint32_t o = 0; o < order; o++)
                        for (int j = 0; j < 7; j++) c.mmr[i][o][j] = coef(b);
                } else {
                    return false;
                }
            }
        }
        return b.ok();
    }

    static void parseColor(detail::Bits& b, Color& c)
    {
        for (float& v : c.ycc2rgb) v = float(b.s16()) / 8192.0f;
        for (float& v : c.offset)  v = float(double(b.u(32)) / double(1u << 28) * 1024.0 / 1023.0);   // 10bit の値の目盛り（0.5 = 512）
        for (float& v : c.rgb2lms) v = float(b.s16()) / 16384.0f;
        b.u(16); b.u(16); b.u(16); b.u(32);                      // signal_eotf とその引数
        b.u(5); b.u(2); b.u(2); b.u(2);                          // signal_bit_depth / color_space / chroma_format / full_range_flag
        b.u(12);                                                 // source_min_pq
        const float pq = float(b.u(12)) / 4095.0f;
        c.sourceMaxNit = pq > 0 ? double(pqToLinear(pq)) * kHdrPqMaxNit : 0;
        b.u(10);                                                 // source_diagonal
    }

    // 付け足しの情報から MaxCLL（level 6）だけ読む。無ければ前の値
    static double parseMaxCll(detail::Bits& b, double prev)
    {
        const uint32_t blocks = b.ue();
        if (!b.ok() || blocks == 0 || blocks > 254) return prev;
        b.align();
        for (uint32_t i = 0; i < blocks && b.ok(); i++) {
            const uint32_t len = b.ue(), level = b.u(8);
            if (!b.ok() || len > 1024) return prev;
            const size_t end = b.pos() + size_t(len) * 8;
            if (level == 6 && len >= 8) {
                b.u(16); b.u(16);                                // 作ったモニターの最大・最小
                const uint32_t cll = b.u(16);
                return b.ok() && cll > 0 ? double(cll) : prev;
            }
            if (end > b.pos()) b.skip(end - b.pos());
        }
        return prev;
    }
};

} // namespace dovi

#endif // DOVI_RPU_H
