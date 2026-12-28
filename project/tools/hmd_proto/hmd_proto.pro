# HMD（OpenXR）の試作（本体とは別のプログラム。画面は HMD とコンソールだけ）
#   使い方と見る所は README.md
#
#   ビルド: Qt Creator で開いて Release でビルド（本体と同じ MSVC2022 64bit のキット）
#   要るもの: 本体と同じ CUDA と、3rdparty/openxr のヘッダー（Khronos の OpenXR-SDK の include/openxr。DLL は要らない）

TEMPLATE = app
TARGET   = hmd_proto
CONFIG  += c++17 console
CONFIG  -= qt app_bundle
win32-msvc*: QMAKE_CXXFLAGS += /utf-8
DEFINES += UNICODE _UNICODE NOMINMAX

SOURCES += \
    src/eyerenderer.cpp \
    src/image.cpp \
    src/log.cpp \
    src/main.cpp \
    src/xrapp.cpp \
    src/xrruntime.cpp

HEADERS += \
    src/eye_kernels.h \
    src/eye_render.h \
    src/eyerenderer.h \
    src/image.h \
    src/log.h \
    src/xrapp.h \
    src/xrruntime.h

THIRDPARTY_DIR = $$clean_path($$PWD/../../3rdparty)
KERNEL_DIR     = $$clean_path($$PWD/../../cuda_kernels)   # vr_view.h・pixel_noise.h・half4.cuh を本体と共用
CUDA_DIR       = $$THIRDPARTY_DIR/NVIDIAGPUComputingToolkit/CUDA/v13.0
!exists($$THIRDPARTY_DIR/openxr/openxr.h): error("OpenXR のヘッダーが見つかりません: $$THIRDPARTY_DIR/openxr")

INCLUDEPATH += $$THIRDPARTY_DIR/openxr $$KERNEL_DIR $$PWD/src $$CUDA_DIR/include
LIBS += -L$$CUDA_DIR/lib/x64 -lcudart
LIBS += -ld3d11 -ldxgi -ldxguid -lole32 -lwindowscodecs -lshell32 -ladvapi32 -luser32

# ---- カーネル（本体の .pro と同じ規則）----
CUDA_SOURCES = $$PWD/src/eye_kernels.cu
CUDA_ARCHS   = 75 86 89 90 120
NVCC = $$CUDA_DIR/bin/nvcc.exe
!exists($$NVCC): NVCC = nvcc
NVCC = $$shell_path($$NVCC)
for(arch, CUDA_ARCHS): CUDA_GENCODE += -gencode arch=compute_$${arch},code=sm_$${arch}
CONFIG(debug, debug|release) {
    CUDA_CRT     = /MDd
    CUDA_OBJ_DIR = $$OUT_PWD/cuda_obj/debug
    EXE_DIR      = $$OUT_PWD/debug
} else {
    CUDA_CRT     = /MD
    CUDA_OBJ_DIR = $$OUT_PWD/cuda_obj/release
    EXE_DIR      = $$OUT_PWD/release
}
!debug_and_release: EXE_DIR = $$OUT_PWD
!exists($$CUDA_OBJ_DIR): !mkpath($$CUDA_OBJ_DIR): error("CUDA の出力フォルダを作れません: $$CUDA_OBJ_DIR")

cuda.input              = CUDA_SOURCES
cuda.output             = $$CUDA_OBJ_DIR/${QMAKE_FILE_BASE}_cu.obj
cuda.commands           = $$NVCC -c ${QMAKE_FILE_NAME} -o ${QMAKE_FILE_OUT} $$CUDA_GENCODE \
                          -I$$shell_quote($$shell_path($$KERNEL_DIR)) -Xcompiler $${CUDA_CRT},/utf-8 --use_fast_math
cuda.depends            = $$PWD/src/eye_kernels.h $$PWD/src/eye_render.h $$KERNEL_DIR/vr_view.h $$KERNEL_DIR/pixel_noise.h $$KERNEL_DIR/half4.cuh
cuda.dependency_type    = TYPE_C
cuda.variable_out       = OBJECTS
cuda.name               = nvcc ${QMAKE_FILE_IN}
QMAKE_EXTRA_COMPILERS  += cuda

# ---- cudart の DLL を exe の隣へ ----
CUDART_DLL = $$CUDA_DIR/bin/x64/cudart64_13.dll
!exists($$CUDART_DLL): warning("コピーする DLL が見つかりません: $$CUDART_DLL")
QMAKE_POST_LINK += xcopy /D /Y /Q $$shell_quote($$shell_path($$CUDART_DLL)) $$shell_quote($$shell_path($$EXE_DIR)) >nul $$escape_expand(\n\t)
