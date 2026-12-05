# 移行の 0 段階の試作（本体とは別のプログラム）
#   CUDA で全解像度の元画像を作る → 画面の大きさへ縮小して D3D11 のテクスチャへ書く
#   → Qt Quick（D3D11 の RHI）が QML の中の映像として描く → 自前のフリップ型スワップチェーンで出す
#   使い方と測るものは README.md
#
#   ビルド: Qt Creator で開いて Release でビルド（本体と同じ Qt 6.9 MSVC2022 64bit のキット）
#   CUDA は本体の 3rdparty/ を使う（このフォルダから ../../3rdparty）

TEMPLATE = app
TARGET   = d3d11_proto
QT      += core gui gui-private quick qml   # gui-private: QRhi（rhi/qrhi.h）。D3D11 のテクスチャを RGBA16F のまま QML へ渡す
CONFIG  += c++17 console
CONFIG  -= app_bundle
win32-msvc*: QMAKE_CXXFLAGS += /utf-8

win32: LIBS += -ld3d11 -ldxgi
win32: LIBS += -luser32   # MonitorFromWindow（窓のモニターの GPU を探す）
DEFINES += NOMINMAX   # windows.h の min / max マクロを止める（どのヘッダが先に windows.h を読んでも同じにする）

SOURCES += \
    src/main.cpp \
    src/protooptions.cpp \
    src/protowindow.cpp \
    src/d3dswapchain.cpp \
    src/gputimer.cpp \
    src/quickscene.cpp \
    src/videotex.cpp \
    src/cudadisplay.cpp \
    src/framelog.cpp

HEADERS += \
    src/protooptions.h \
    src/protowindow.h \
    src/d3dswapchain.h \
    src/gputimer.h \
    src/quickscene.h \
    src/videotex.h \
    src/cudadisplay.h \
    src/framelog.h \
    src/proto_kernels.h

RESOURCES += proto.qrc

# ---- CUDA（本体の cuda_interop.pro と同じ規則）----
THIRDPARTY_DIR = $$PWD/../../3rdparty
!exists($$THIRDPARTY_DIR/NVIDIAGPUComputingToolkit/CUDA/v13.0/include/cuda_runtime.h): \
    warning("CUDA Toolkit が見つかりません: $$THIRDPARTY_DIR/NVIDIAGPUComputingToolkit/CUDA/v13.0")
CUDA_DIR = "$$THIRDPARTY_DIR/NVIDIAGPUComputingToolkit/CUDA/v13.0"
INCLUDEPATH += $$CUDA_DIR/include
LIBS += -L$$CUDA_DIR/lib/x64 -lcudart

CUDA_SOURCES = $$PWD/src/proto_kernels.cu
CUDA_HEADERS = $$PWD/src/proto_kernels.h
CUDA_ARCHS   = 75 86 89 90 120

NVCC = $$CUDA_DIR/bin/nvcc.exe
!exists($$NVCC): NVCC = nvcc
NVCC = $$shell_path($$NVCC)

for(arch, CUDA_ARCHS): CUDA_GENCODE += -gencode arch=compute_$${arch},code=sm_$${arch}
CONFIG(debug, debug|release) {
    CUDA_CRT     = /MDd
    CUDA_OBJ_DIR = $$OUT_PWD/cuda_obj/debug
} else {
    CUDA_CRT     = /MD
    CUDA_OBJ_DIR = $$OUT_PWD/cuda_obj/release
}
!exists($$CUDA_OBJ_DIR): !mkpath($$CUDA_OBJ_DIR): error("CUDA の出力フォルダを作れません: $$CUDA_OBJ_DIR")

cuda.input              = CUDA_SOURCES
cuda.output             = $$CUDA_OBJ_DIR/${QMAKE_FILE_BASE}_cu.obj
cuda.commands           = $$NVCC -c ${QMAKE_FILE_NAME} -o ${QMAKE_FILE_OUT} $$CUDA_GENCODE \
                          -Xcompiler $${CUDA_CRT},/utf-8 --use_fast_math
cuda.depends            = $$CUDA_HEADERS
cuda.dependency_type    = TYPE_C
cuda.variable_out       = OBJECTS
cuda.name               = nvcc ${QMAKE_FILE_IN}
QMAKE_EXTRA_COMPILERS  += cuda

# ---- cudart の DLL を exe の横へ（リンクのときに動く）----
win32 {
    EXE_DIR = $$OUT_PWD
    !isEmpty(DESTDIR) {
        EXE_DIR = $$DESTDIR
    } else: debug_and_release {
        CONFIG(debug, debug|release): EXE_DIR = $$OUT_PWD/debug
        else:                         EXE_DIR = $$OUT_PWD/release
    }
    CUDART_DLL = $$THIRDPARTY_DIR/NVIDIAGPUComputingToolkit/CUDA/v13.0/bin/x64/cudart64_13.dll
    !exists($$CUDART_DLL): warning("コピーする DLL が見つかりません: $$CUDART_DLL")
    QMAKE_POST_LINK += xcopy /D /Y /Q $$shell_quote($$shell_path($$CUDART_DLL)) $$shell_quote($$shell_path($$EXE_DIR)) >nul $$escape_expand(\n\t)
}
