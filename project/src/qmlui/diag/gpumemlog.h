#ifndef GPUMEMLOG_H
#define GPUMEMLOG_H

// ==============================================================
// gpuMemoryText（診断） / gpuMemoryInfo（始める前の見積もりとの比べ）
//   責任: 全 GPU のメモリの使用量（NVML。他のプロセスの分も含む）を 1 行の文字列にする。1 枚の空きを返す。
//   CUDA の文脈を作らない（cudaSetDevice しない。PCI バス ID で NVML の GPU を引く）ので、どのスレッドから呼んでもよい。
//   例「GPU0 使用 12.30 / 34.4 GB（このアプリ 8.10）・GPU1 …」。差は、ほかのプロセス（SteamVR など）の分
// ==============================================================

#include <QString>

QString gpuMemoryText();

// 1 枚の GPU の空き・全体・使用（バイト。NVML なので他のプロセスの分も含む）。取れなければ false
bool gpuMemoryInfo(int cudaDevice, unsigned long long& freeBytes, unsigned long long& totalBytes,
                   unsigned long long* usedBytes = nullptr);

#endif // GPUMEMLOG_H
