#!/bin/bash
# view_turn_test.cpp をビルドして実行する（g++ と python3 だけでよい）。カーネルの本体から CUDA の include を外したものを一時フォルダに作る
set -e
cd "$(dirname "$0")/../.."
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
python3 - "$T" <<'P'
import sys, os
r = lambda f: open(os.path.join('cuda_kernels', f), encoding='utf-8').read().replace('\r', '')
cu = r('display_view.cu').replace('#include "display_view.h"', '').replace('#include <cuda_fp16.h>', '')
cu = cu[:cu.index('extern "C" __global__')]
h = r('display_view.h').replace('#include <cuda_runtime.h>', '').replace('#include "split_image.h"', '')
open(sys.argv[1] + '/display_view_cu.inc', 'w').write(cu)
open(sys.argv[1] + '/display_view_h.inc', 'w').write(h)
P
g++ -std=c++20 -O1 -w -I"$T" -Icuda_kernels tools/dev_check/view_turn_test.cpp -o "$T/t"
"$T/t"
