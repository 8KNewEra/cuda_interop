// bench32k の共通（bench32k.cu と bench_xfer.cu）
#pragma once

#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <string>

// 失敗したら理由を出して false を返す（bool を返す関数の中で使う）
#define CKD(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char* m_ = nullptr; cuGetErrorString(r_, &m_); std::printf("  CUDA driver failed %s: %s (%s:%d)\n", #x, m_ ? m_ : "?", __FILE__, __LINE__); return false; } } while (0)
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("  CUDA failed %s: %s (%s:%d)\n", #x, cudaGetErrorString(e_), __FILE__, __LINE__); return false; } } while (0)

// 実際の 16K のコマ（NV12、15360×8640、Y の後に UV。pitch = 幅）。dump_16k_frame.bat が書き出した tile0〜7.nv12 から組み立てる
constexpr int kFrameW = 15360, kFrameH = 8640;
bool loadFrame(const std::string& dir, uint8_t*& frame);   // bench32k.cu。今の GPU に確保する

// 転送の圧縮の比較（bench_xfer.cu）
bool runXfer(int gpu, const std::string& dir);
