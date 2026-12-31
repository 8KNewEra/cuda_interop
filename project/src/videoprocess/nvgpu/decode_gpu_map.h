#ifndef DECODE_GPU_MAP_H
#define DECODE_GPU_MAP_H

// マルチ GPU デコードのタイル割り振り（詳細は docs/DECODE_CORE.md 8.3）
//   GPU ごとの重み（GPUInfo::decode_weight）で最大剰余法により按分する。戻り値はタイルごとの CUDA デバイス番号で、
//   表示用 GPU のタイルが先頭。使うのは nvgpudecode（開くとき）と DecodeSettings（設定画面の見込み）

#include "src/main/__global__.h"
#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

// 重みの下限。表示用 GPU は 1（必ずタイルを受け持つ: assignDecodeTiles）、ほかは 0（使わない）
inline int minDecodeWeight(const GPUInfo& g) { return g.deviceID == g_openglDeviceID ? 1 : 0; }

// 重み（未設定 = -1 は表示用 GPU だけ 10、ほかは 0）。ini に表示用 GPU の 0 が残っていても 1 として扱う
inline int effectiveDecodeWeight(const GPUInfo& g)
{
    if (g.decode_weight >= 0) return std::clamp(g.decode_weight, minDecodeWeight(g), 10);
    return g.deviceID == g_openglDeviceID ? 10 : 0;
}

// gpuCanDecode に渡す名前（avcodec_get_name と同じ）。name はデコーダの名前（hevc_cuvid など）でもよい。ほかは nullptr
inline const char* decodeCodecKey(const std::string& name)
{
    for (const char* k : { "av1", "hevc", "h264" }) if (name.find(k) != std::string::npos) return k;
    return nullptr;
}

// この GPU の NVDEC でデコードできるか（codec は avcodec_get_name の名前、chroma はタイル分割の色差）
//   開く前の確かめは NVDEC に聞く（probeSource → nvdecTryStream）。ここは割り振りと設定画面の見込み用に世代で決める
inline bool gpuCanDecode(const GPUInfo& g, const char* codec, ChromaFmt chroma = CHROMA_420)
{
    if (chroma == CHROMA_422 && g.CC_major < 12) return false;   // 4:2:2 は RTX 50 世代（sm_120）以降
    if (chroma == CHROMA_444 && codec && std::strcmp(codec, "hevc") != 0) return false;   // 4:4:4 は HEVC だけ（対象 GPU すべて）
    if (codec && std::strcmp(codec, "av1") == 0)
        return g.CC_major > 8 || (g.CC_major == 8 && g.CC_minor >= 6);   // AV1 の NVDEC は Ampere（GA10x）以降
    return true;   // H.264 / HEVC は対象 GPU（sm_75 以降）すべて
}

// gpus: 重みを読む GPU の一覧（設定画面は編集中の値を渡す）。使える GPU が無い・1 タイルなら全部を表示用 GPU に。
//   表示用 GPU がその形式を扱えるなら、必ず 1 タイル以上を受け持たせる。扱えず、ほかの GPU の重みが全部 0 なら、
//   扱える GPU に均等に割り振る
inline std::vector<int> assignDecodeTiles(int nTiles, const char* codec, ChromaFmt chroma = CHROMA_420,
                                          const std::vector<GPUInfo>& gpus = g_GPUInfo)
{
    struct Cand { int id; int w; bool primary; };
    std::vector<Cand> c;
    int sum = 0;
    for (const GPUInfo& g : gpus) {
        const int w = effectiveDecodeWeight(g);
        if (w <= 0 || !gpuCanDecode(g, codec, chroma)) continue;
        c.push_back({ g.deviceID, w, g.deviceID == g_openglDeviceID });
        sum += w;
    }
    if (c.empty())
        for (const GPUInfo& g : gpus)
            if (gpuCanDecode(g, codec, chroma)) { c.push_back({ g.deviceID, 1, g.deviceID == g_openglDeviceID }); ++sum; }
    std::vector<int> out;
    if (nTiles <= 0) return out;
    // タイル分割していない動画（1 本）は表示用 GPU に固定（別 GPU に回しても分担にならず、転送が増えるだけ）
    if (nTiles == 1 || c.empty() || sum <= 0) return std::vector<int>(nTiles, g_openglDeviceID);

    // 端数は 余りの大きい順 → 重みの大きい順 → 表示用 GPU → 番号の小さい順
    std::vector<int> cnt(c.size(), 0);
    std::vector<double> rem(c.size(), 0.0);
    int given = 0;
    for (size_t i = 0; i < c.size(); ++i) {
        const double q = double(nTiles) * c[i].w / sum;
        cnt[i] = int(q);
        rem[i] = q - cnt[i];
        given += cnt[i];
    }
    std::vector<size_t> order(c.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        if (rem[a] != rem[b]) return rem[a] > rem[b];
        if (c[a].w != c[b].w) return c[a].w > c[b].w;
        if (c[a].primary != c[b].primary) return c[a].primary;
        return c[a].id < c[b].id;
    });
    for (size_t k = 0; given < nTiles; k = (k + 1) % order.size()) { ++cnt[order[k]]; ++given; }

    // 表示用 GPU は必ず 1 タイル以上受け持つ（重みの比で 0 に丸められたとき）。全部を別 GPU に回すと、
    //   全タイルが転送・展開を通って表示用 GPU に届くのを待つことになり、表示用 GPU の NVDEC も遊ぶ。
    //   1 つ減らすのは一番多く受け持つ GPU（同じなら重みの小さい方 → 番号の大きい方）
    for (size_t i = 0; i < c.size(); ++i) {
        if (!c[i].primary || cnt[i] > 0) continue;
        size_t donor = c.size();
        for (size_t j = 0; j < c.size(); ++j) {
            if (j == i || cnt[j] <= 0) continue;
            if (donor == c.size() || cnt[j] > cnt[donor]
                || (cnt[j] == cnt[donor] && (c[j].w < c[donor].w || (c[j].w == c[donor].w && c[j].id > c[donor].id))))
                donor = j;
        }
        if (donor < c.size()) { --cnt[donor]; ++cnt[i]; }
    }

    for (size_t i = 0; i < c.size(); ++i) if (c[i].primary)  out.insert(out.end(), cnt[i], c[i].id);
    for (size_t i = 0; i < c.size(); ++i) if (!c[i].primary) out.insert(out.end(), cnt[i], c[i].id);
    return out;
}

// デコード設定で重みを変えれば、今のファイルのタイルを GPU dev からほかの GPU へ回せるか（VRAM 不足の案内用）。
//   1 タイル・CPU デコード・連番は表示用 GPU だけで開くので、重みを変えても減らない
inline bool canMoveDecodeTiles(const DecodeInfo& info, int dev)
{
    const int own = int(std::count(info.tile_gpu.begin(), info.tile_gpu.end(), dev));
    if (info.tile_gpu.size() < 2 || own <= (dev == g_openglDeviceID ? 1 : 0)) return false;   // 表示用 GPU は 1 タイル残る
    const char* codec = decodeCodecKey(info.Codec);
    return std::any_of(g_GPUInfo.begin(), g_GPUInfo.end(),
                       [&](const GPUInfo& g) { return g.deviceID != dev && gpuCanDecode(g, codec, info.tile_chroma); });
}

#endif // DECODE_GPU_MAP_H
