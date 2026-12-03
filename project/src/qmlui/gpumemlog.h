#ifndef GPUMEMLOG_H
#define GPUMEMLOG_H

// ==============================================================
// gpuMemoryText（診断）
//   責任: 全 GPU のメモリの使用量（NVML。他のプロセスの分も含む）を 1 行の文字列にする。
//   CUDA の文脈を作らない（cudaSetDevice しない。PCI バス ID で NVML の GPU を引く）ので、どのスレッドから呼んでもよい。
//   例「GPU0 使用 12.3 / 34.4 GB・GPU1 …」
// ==============================================================

#include <QString>

QString gpuMemoryText();

#endif // GPUMEMLOG_H
