#!/bin/bash
# Linux でソースの文法を確かめる（GPU も MSVC も無い環境用。docs/README_ALL.md 3 節）
#   使い方: tools/dev_check/check_syntax.sh [ファイル...]     何も渡さなければ見られるもの全部
#   要るもの: g++ 13 以降、qt6-base-dev qt6-base-private-dev qt6-declarative-dev qt6-multimedia-dev libavformat-dev（apt）、
#             CUDA のヘッダ（pip install nvidia-cuda-runtime-cu12 nvidia-cuda-nvcc-cu12）、gpuimg のヘッダ（GPUIMG_INC で場所を渡す）
#   Windows の API を使うファイル（present/・diag/ の大半・main/ の一部・videoengine.cpp の一部）は、ここでは見られない（下の SKIP）。nvCOMP を使う xfer_codec も同じ
cd "$(dirname "$0")/../.." || exit 1
QT=${QT_INC:-/usr/include/x86_64-linux-gnu/qt6}
GPUIMG_INC=${GPUIMG_INC:-3rdparty/gpuimg/include}
CUDA_INC=${CUDA_INC:-$(python3 -c 'import nvidia,os;print(" ".join(os.path.join(p,d,"include") for p in nvidia.__path__ for d in ("cuda_runtime","cuda_nvcc")))' 2>/dev/null)}
F="-std=c++20 -fsyntax-only -fPIC -Wall -Wno-unknown-pragmas -I. -Isrc -Isrc/videoprocess -I$GPUIMG_INC"
for m in "" /QtCore /QtGui /QtWidgets /QtQuick /QtQml /QtConcurrent /QtMultimedia; do F="$F -isystem $QT$m"; done
for d in $CUDA_INC; do F="$F -isystem $d"; done
SKIP='src/qmlui/(present/|diag/(displayprobe|guistallwatch|gpufault|gpumemlog|presenttrace)|qmlapp|engine/(videoitem|displaytexture|videoengine)\.cpp)|src/main/(main|driverprofile|openrequest|startupfile)|src/info/info_thread|src/imageprocess/d3d11planes|videoprocess/seq/cpu_cores|videoprocess/common/xfer_codec'
bad=0
for f in ${@:-$(find src -name '*.cpp' | grep -vE "$SKIP" | sort)}; do
    out=$(g++ $F "$f" 2>&1 | grep -E 'error|warning: unused')
    if [ -n "$out" ]; then echo "NG $f"; echo "$out" | head -5; bad=$((bad + 1)); else echo "ok $f"; fi
done
echo "問題のあるファイル: $bad"
exit $((bad > 0))
