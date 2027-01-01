#pragma once
// 送ったパケットの時刻を控え、出てきたコマに付け直す（VP9 の NVDEC。docs/DECODE_CORE.md 5.1）
//   vp9_cuvid は、ファイルの時刻が等間隔でも、キーフレームの近くの数コマ〜十数コマだけ 1 コマ先の時刻を付けてくることがある
//   （2027-01-02。357, 359, 360, 360, 361 と出る。コマは全部出ている）。番号が飛んで表示が 1 コマ分止まり、
//   書き出しは同じ番号を送り直しとみなして 1 コマ落とす。
//   VP9 は並べ替えが無く、表示するコマのあるパケット 1 つから 1 コマ出るので、送った順に付ければよい。
#include <cstdint>
#include <cstdlib>
#include <deque>

// 表示するコマがあるか。裏のコマ（altref）はふつう次のコマと 1 つのパケットにまとまっている（superframe。末尾の目印で分かる）
inline bool vp9PacketShows(const uint8_t* data, int size)
{
    if (!data || size <= 0) return false;
    if ((data[size - 1] & 0xe0) == 0xc0) return true;      // superframe
    const uint8_t b = data[0];
    if ((b >> 6) != 2) return true;                        // 読めないものは数える
    const int profile = ((b >> 5) & 1) | ((b >> 4) & 1) << 1;
    const int at = profile == 3 ? 2 : 3;                   // プロファイル 3 は予約の 1 ビットが入る
    if ((b >> at) & 1) return true;                        // show_existing_frame
    return at >= 2 && ((b >> (at - 2)) & 1);               // frame_type の次が show_frame
}

class SentPts
{
public:
    void clear() { q_.clear(); aheadKeys_ = 0; }
    void push(int64_t pts)
    {
        q_.push_back(pts);
        if (q_.size() > kMax) q_.pop_front();
    }
    // 出てきたコマの時刻 → 付ける時刻。tol = 同じとみなす差（時刻の単位の変換で 1 ずれることがある）
    int64_t take(int64_t pts, bool key, int64_t tol)
    {
        size_t at = 0;
        while (at < q_.size() && std::llabs(q_[at] - pts) > tol) at++;
        if (at == q_.size()) return pts;                   // 控えに無い: 出てきたまま
        // 1 つ先 = 上のずれ。次のキーフレームか、その次までに戻る。2 つ以上先か、キーフレーム 3 つ続けて戻らないときは、
        //   壊れた素材などでコマが本当に出なかった: そこまで進める
        if (at == 0) aheadKeys_ = 0;
        else if (key) aheadKeys_++;
        if (at > 1 || aheadKeys_ >= 3) {
            aheadKeys_ = 0;
            q_.erase(q_.begin(), q_.begin() + std::ptrdiff_t(at));
        }
        const int64_t t = q_.front();
        q_.pop_front();
        return t;
    }

private:
    static constexpr size_t kMax = 64;                     // デコーダの遅れより十分多く
    std::deque<int64_t> q_;
    int aheadKeys_ = 0;                                    // ずれたまま続けて来たキーフレームの数
};
