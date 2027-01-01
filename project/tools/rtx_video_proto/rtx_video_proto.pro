# RTX Video SDK の試作（本体とは別のプログラム。画面は無く、結果をファイルに書く）
#   使い方と見る所は README.md
#
#   ビルド: Qt Creator で開いて Release でビルド（本体と同じ MSVC2022 64bit のキット）
#   要るもの: 3rdparty/rtx_video_sdk（NVIDIA のサイトから入れる）と、本体と同じ CUDA・FFmpeg

TEMPLATE = app
TARGET   = rtx_video_proto
CONFIG  += c++17 console
CONFIG  -= qt app_bundle
win32-msvc*: QMAKE_CXXFLAGS += /utf-8
DEFINES += UNICODE _UNICODE NOMINMAX

SOURCES += \
    src/cudart_shim.cpp \
    src/main.cpp \
    src/media.cpp \
    src/rtxvideo.cpp

HEADERS += \
    src/media.h \
    src/rtxvideo.h \
    src/sdr2hdr.h

THIRDPARTY_DIR = $$clean_path($$PWD/../../3rdparty)
RTX_DIR        = $$THIRDPARTY_DIR/rtx_video_sdk
CUDA_DIR       = $$THIRDPARTY_DIR/NVIDIAGPUComputingToolkit/CUDA/v13.0
FFMPEG_DIR     = $$THIRDPARTY_DIR/ffmpeg
!exists($$RTX_DIR/include/nvsdk_ngx.h): error("RTX Video SDK が見つかりません: $$RTX_DIR")

INCLUDEPATH += $$RTX_DIR/include $$CUDA_DIR/include $$FFMPEG_DIR/include
LIBS += -L$$RTX_DIR/lib/Windows/x64 -L$$CUDA_DIR/lib/x64 -L$$FFMPEG_DIR/lib
CONFIG(debug, debug|release): LIBS += -lnvsdk_ngx_d_dbg
else:                         LIBS += -lnvsdk_ngx_d
LIBS += -lcuda -lavformat -lavcodec -lavutil -lswscale       # cudart はリンクしない（src/cudart_shim.cpp）
LIBS += -luser32 -ladvapi32 -lshell32 -lpsapi -lversion -ldbghelp
# 落ちた場所に関数の名前が出るように、Release でも PDB を作る
win32-msvc*: QMAKE_CXXFLAGS_RELEASE += /Zi
win32-msvc*: QMAKE_LFLAGS_RELEASE += /DEBUG /OPT:REF

# 実行に必要な DLL を exe の隣へ（本体の .pro と同じやり方）
EXE_DIR = $$OUT_PWD
debug_and_release {
    CONFIG(debug, debug|release): EXE_DIR = $$OUT_PWD/debug
    else:                         EXE_DIR = $$OUT_PWD/release
}
DEPLOY_DLLS = \
    $$RTX_DIR/bin/Windows/x64/rel/nvngx_vsr.dll \
    $$RTX_DIR/bin/Windows/x64/rel/nvngx_truehdr.dll \
    $$FFMPEG_DIR/bin/avcodec-63.dll \
    $$FFMPEG_DIR/bin/avformat-63.dll \
    $$FFMPEG_DIR/bin/avutil-61.dll \
    $$FFMPEG_DIR/bin/swresample-7.dll \
    $$FFMPEG_DIR/bin/swscale-10.dll
for(dll, DEPLOY_DLLS) {
    !exists($$dll): warning("コピーする DLL が見つかりません: $$dll")
    QMAKE_POST_LINK += xcopy /D /Y /Q $$shell_quote($$shell_path($$dll)) $$shell_quote($$shell_path($$EXE_DIR)) >nul $$escape_expand(\n\t)
}
