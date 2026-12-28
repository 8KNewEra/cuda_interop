// 動画を読む・書く、PNG を書く（FFmpeg。CPU の画像でやり取りする）
#pragma once
#include <cstdint>
#include <string>
#include <vector>

struct AVFormatContext;
struct AVCodecContext;
struct AVFrame;
struct AVPacket;
struct AVStream;
struct SwsContext;

struct Image {                      // RGBA 8bit。詰めて並べる
    int w = 0, h = 0;
    std::vector<uint8_t> px;
    void resize(int width, int height) { w = width; h = height; px.resize(size_t(w) * h * 4); }
};

class VideoReader {
public:
    ~VideoReader() { close(); }
    std::string open(const std::string& path);          // 成功なら空
    void close();
    bool seek(double sec);                              // この時刻のコマへ（読めた状態になる）
    bool next();                                        // 次のコマへ。終わりなら false
    std::string get(Image& out, int w, int h);          // 今のコマを w×h の RGBA で（縮小は面積平均）
    int width() const { return m_w; }
    int height() const { return m_h; }
    double fps() const { return m_fps; }
    double seconds() const { return m_seconds; }        // 長さ。分からなければ 0
    bool isHdr() const { return m_hdr; }
    const std::string& info() const { return m_info; }
private:
    AVFormatContext* m_fmt = nullptr;
    AVCodecContext*  m_dec = nullptr;
    AVFrame*  m_frame = nullptr;
    AVPacket* m_pkt = nullptr;
    int    m_stream = -1, m_w = 0, m_h = 0;
    double m_fps = 0, m_seconds = 0;
    bool   m_hdr = false, m_eof = false;
    std::string m_info;
};

class VideoWriter {
public:
    ~VideoWriter() { close(); }
    enum Kind { Sdr, Pq };                              // Sdr: RGBA8 を BT.709、Pq: RGB10A2（PQ・BT.2020）をそのまま
    // bitrate = 0 なら高画質（QP 固定）
    std::string open(const std::string& path, int w, int h, double fps, Kind kind, int64_t bitrate = 0);
    std::string write(const void* px);
    std::string close();
private:
    std::string drain();
    AVFormatContext* m_fmt = nullptr;
    AVCodecContext*  m_enc = nullptr;
    AVStream* m_st = nullptr;
    AVFrame*  m_frame = nullptr;
    AVPacket* m_pkt = nullptr;
    SwsContext* m_sws = nullptr;
    int64_t m_n = 0;
    Kind m_kind = Sdr;
};

std::string writePng(const std::string& path, const Image& img);
void        resizeLanczos(const Image& in, Image& out);         // out の大きさに合わせる
