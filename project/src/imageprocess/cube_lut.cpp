#include "src/imageprocess/cube_lut.h"

#include <atomic>
#include <charconv>
#include <cmath>

namespace {

// 次の語（空白・タブ区切り）。無ければ空
std::string_view word(std::string_view& s)
{
    size_t i = 0;
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t')) i++;
    size_t e = i;
    while (e < s.size() && s[e] != ' ' && s[e] != '\t') e++;
    const std::string_view w = s.substr(i, e - i);
    s.remove_prefix(e);
    return w;
}

bool number(std::string_view w, float& v)
{
    if (!w.empty() && w[0] == '+') w.remove_prefix(1);
    const auto r = std::from_chars(w.data(), w.data() + w.size(), v);   // 小数点の書き方が、PC の言語の設定で変わらない
    return !w.empty() && r.ec == std::errc() && r.ptr == w.data() + w.size() && std::isfinite(v);
}

bool three(std::string_view s, float* v) { return number(word(s), v[0]) && number(word(s), v[1]) && number(word(s), v[2]); }

} // namespace

bool CubeLut::parse(std::string_view text, CubeLut& out, std::string& why)
{
    CubeLut l;
    size_t want = 0;
    int lineNo = 0;
    if (text.substr(0, 3) == "\xEF\xBB\xBF") text.remove_prefix(3);   // BOM
    while (!text.empty()) {
        const size_t e = text.find_first_of("\r\n");
        std::string_view line = text.substr(0, e);
        text.remove_prefix(e == std::string_view::npos ? text.size() : e + 1);
        if (e != std::string_view::npos && !text.empty() && text[0] == '\n' && line.data()[line.size()] == '\r') text.remove_prefix(1);
        lineNo++;
        std::string_view rest = line;
        const std::string_view key = word(rest);
        if (key.empty() || key[0] == '#') continue;
        const bool isNumber = (key[0] >= '0' && key[0] <= '9') || key[0] == '-' || key[0] == '+' || key[0] == '.';
        const auto bad = [&] { why = std::to_string(lineNo) + " 行目を読めません"; return false; };
        if (isNumber) {
            float v[3];
            if (want == 0 || l.px.size() >= want || !three(line, v)) return bad();
            l.px.push_back({ v[0], v[1], v[2], 0.0f });
        } else if (key == "LUT_3D_SIZE") {
            float n = 0;
            if (want || !number(word(rest), n) || n != std::floor(n)) return bad();
            if (n < 2 || n > kMaxSize) { why = "対応していない大きさです（2〜" + std::to_string(kMaxSize) + "）"; return false; }
            l.size = int(n);
            want = size_t(l.size) * l.size * l.size;
            l.px.reserve(want);
        } else if (key == "LUT_1D_SIZE") {
            why = "1D LUT には対応していません";
            return false;
        } else if (key == "DOMAIN_MIN") {
            if (!three(rest, l.min)) return bad();
        } else if (key == "DOMAIN_MAX") {
            if (!three(rest, l.max)) return bad();
        } else if (key == "LUT_3D_INPUT_RANGE") {   // DaVinci Resolve の書き方
            float a, b;
            if (!number(word(rest), a) || !number(word(rest), b)) return bad();
            for (int i = 0; i < 3; i++) { l.min[i] = a; l.max[i] = b; }
        }
        // ほか（TITLE など）は読み飛ばす
    }
    if (want == 0) { why = "3D LUT（.cube）ではありません"; return false; }
    if (l.px.size() != want) { why = "データが途中で終わっています"; return false; }
    for (int i = 0; i < 3; i++) {
        const float w = l.max[i] - l.min[i];   // 狭すぎると、表の位置の計算があふれる
        if (!(w > 1e-4f) || !std::isfinite(w)) { why = "入力の範囲が正しくありません"; return false; }
    }
    static std::atomic<uint64_t> serial{ 0 };
    l.serial = ++serial;
    out = std::move(l);
    return true;
}
