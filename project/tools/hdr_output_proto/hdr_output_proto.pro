# HDR 出力の試作（本体とは別のプログラム。CUDA は使わない）
#   HDR の映像（の代わりの絵）と Qt Quick の UI を同じ RGBA16F の canvas に重ね、最後に PQ へ変換して HDR 画面へ出す
#   使い方と見る所は README.md
#
#   ビルド: Qt Creator で開いて Release でビルド（本体と同じ MSVC2022 64bit のキット）

TEMPLATE = app
TARGET   = hdr_output_proto
QT      += core gui gui-private quick qml   # gui-private: QRhi（rhi/qrhi.h）
CONFIG  += c++17
win32-msvc*: QMAKE_CXXFLAGS += /utf-8

win32: LIBS += -ld3d11 -ldxgi -ld3dcompiler -luser32
DEFINES += NOMINMAX

SOURCES += \
    src/main.cpp \
    src/protowindow.cpp \
    src/chartitem.cpp \
    src/chart.cpp \
    src/hdrswap.cpp

HEADERS += \
    src/protowindow.h \
    src/chartitem.h \
    src/chart.h \
    src/hdrswap.h

RESOURCES += proto.qrc
