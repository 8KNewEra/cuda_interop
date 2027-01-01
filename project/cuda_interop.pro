message("PRO_FILE = $$PWD")
message("PRO_NAME = $$PRO_FILE_PWD")
message("OUT_PWD  = $$OUT_PWD")

QT += core gui widgets          # widgets: QApplication・QMessageBox
win32: LIBS += -lpdh      # GPU の 3D 使用率（info_thread）
win32: LIBS += -ldxgi -ld3d11 -ld3dcompiler   # 表示経路の色深度（displayprobe.cpp）・自前の表示（dxgiswapchain.cpp・d3d11framesync.cpp・displaytexture.cpp）
win32: LIBS += -ldwmapi         # 実際の vblank の時刻（videoengine_present.cpp の表示の計測。DwmGetCompositionTimingInfo）

# ---- 外部ライブラリ（すべて 3rdparty/ に同梱）----
#   3rdparty/NVIDIAGPUComputingToolkit/CUDA/v13.0 : CUDA Toolkit（nvcc・cudart・NPP・NVML）
#   3rdparty/ffmpeg                               : FFmpeg（include / lib / bin）
#   3rdparty/gpuimg                               : gpuimg（画像保存。include / lib / bin）
#   3rdparty/nvapi                                : NVAPI（NVIDIA 公開の SDK、MIT）
#   3rdparty/openxr                               : OpenXR のヘッダー（Khronos の OpenXR-SDK の include/openxr。HMD への表示。DLL は要らない）
#   実行時の DLL（各 bin/）は exe から見える場所（PATH か exe と同じフォルダ）に置くこと
THIRDPARTY_DIR = $$PWD/3rdparty
!exists($$THIRDPARTY_DIR/NVIDIAGPUComputingToolkit/CUDA/v13.0/include/cuda_runtime.h): \
    warning("CUDA Toolkit が見つかりません: $$THIRDPARTY_DIR/NVIDIAGPUComputingToolkit/CUDA/v13.0")
!exists($$THIRDPARTY_DIR/ffmpeg/include/libavcodec/avcodec.h): warning("FFmpeg が見つかりません: $$THIRDPARTY_DIR/ffmpeg")
!exists($$THIRDPARTY_DIR/gpuimg/include): warning("gpuimg が見つかりません: $$THIRDPARTY_DIR/gpuimg")

# nvCOMP（NVIDIA nvCOMP SDK 6.0）。マルチ GPU デコードの圧縮転送（試験的。src/videoprocess/common/xfer_codec.*）
#   実行時は bin/nvcomp64_6.dll（下の DEPLOY_DLLS で exe の横へコピー）。ライセンスは 3rdparty/nvcomp/LICENSE.txt
INCLUDEPATH += $$THIRDPARTY_DIR/nvcomp/include
win32: LIBS += -L$$THIRDPARTY_DIR/nvcomp/lib -lnvcomp

# NVAPI。displayprobe.cpp でドライバ設定 Deep color を読む
INCLUDEPATH += $$THIRDPARTY_DIR/nvapi
win32: LIBS += -L$$THIRDPARTY_DIR/nvapi/amd64 -lnvapi64

# OpenXR（src/qmlui/hmd）
!exists($$THIRDPARTY_DIR/openxr/openxr.h): error("OpenXR のヘッダーが見つかりません: $$THIRDPARTY_DIR/openxr")
INCLUDEPATH += $$THIRDPARTY_DIR/openxr
win32: LIBS += -ladvapi32


QT += multimedia
QT += concurrent
QT += quick qml quickcontrols2  # UI（qml/）
QT += gui-private               # QRhi（VideoItem が D3D11 の組のテクスチャを RGBA16F として包む。rhi/qrhi.h）

CONFIG += c++17
# リリースでも PDB を出す（実行ファイルの速さは変わらない）。GUI スレッドの止まりの呼び出し履歴（guistallwatch.cpp）に関数名を出す
CONFIG += force_debug_info
win32: LIBS += -ldbghelp -lwinmm

# You can make your code fail to compile if it uses deprecated APIs.
# In order to do so, uncomment the following line.
#DEFINES += QT_DISABLE_DEPRECATED_BEFORE=0x060000    # disables all the APIs deprecated before Qt 6.0.0

INCLUDEPATH += $$PWD/src
INCLUDEPATH += $$PWD/src/videoprocess

SOURCES += \
    $$PWD/src/videoprocess/decode_thread.cpp \
    $$PWD/src/videoprocess/audio_decode.cpp \
    $$PWD/src/videoprocess/audio_route.cpp \
    $$PWD/src/videoprocess/cpu/cpudecode.cpp \
    $$PWD/src/videoprocess/cpu/pinned_frames.cpp \
    $$PWD/src/videoprocess/cpu/pixfmt_layout.cpp \
    $$PWD/src/videoprocess/nvgpu/nvgpudecode.cpp \
    $$PWD/src/videoprocess/nvgpu/nvgpudecode_remote.cpp \
    $$PWD/src/videoprocess/nvgpu/nvgpudecode_tiles.cpp \
    $$PWD/src/videoprocess/nvgpu/nvgpudecode_seek.cpp \
    $$PWD/src/videoprocess/nvgpu/nvdec_probe.cpp \
    $$PWD/src/videoprocess/seq/seqdecode.cpp \
    $$PWD/src/videoprocess/seq/seq_prefetch.cpp \
    $$PWD/src/videoprocess/seq/image_files.cpp \
    $$PWD/src/videoprocess/seq/cpu_cores.cpp \
    $$PWD/src/videoprocess/encode/save_encode.cpp \
    $$PWD/src/videoprocess/encode/save_encode_audio.cpp \
    $$PWD/src/videoprocess/encode/save_encode_transfer.cpp \
    $$PWD/src/videoprocess/encode/save_encode_worker.cpp \
    $$PWD/src/videoprocess/encode/encode_chroma.cpp \
    $$PWD/src/videoprocess/common/xfer_codec.cpp \
    $$PWD/src/info/info_thread.cpp \
    $$PWD/src/info/logfile_control.cpp \
    $$PWD/src/imageprocess/cuda_imageprocess.cpp \
    $$PWD/src/imageprocess/procparams.cpp \
    $$PWD/src/imageprocess/cuda_imageprocess_filters.cpp \
    $$PWD/src/imageprocess/cube_lut.cpp \
    $$PWD/src/imageprocess/framestore.cpp \
    $$PWD/src/imageprocess/d3d11planes.cpp \
    $$PWD/src/main/fps_thread.cpp \
    $$PWD/src/main/gpuworklog.cpp \
    $$PWD/src/main/renderdebug.cpp \
    $$PWD/src/main/main.cpp \
    $$PWD/src/main/ffmpeglog.cpp \
    $$PWD/src/main/driverprofile.cpp \
    $$PWD/src/main/startupfile.cpp \
    $$PWD/src/main/openrequest.cpp \
    $$PWD/src/qmlui/player/playercontroller.cpp \
    $$PWD/src/qmlui/player/playercontroller_open.cpp \
    $$PWD/src/qmlui/player/playercontroller_present.cpp \
    $$PWD/src/qmlui/player/playercontroller_playback.cpp \
    $$PWD/src/qmlui/player/playercontroller_info.cpp \
    $$PWD/src/qmlui/player/playercontroller_settings.cpp \
    $$PWD/src/qmlui/player/playercontroller_encode.cpp \
    $$PWD/src/qmlui/player/playercontroller_vram.cpp \
    $$PWD/src/qmlui/player/vrsource.cpp \
    $$PWD/src/qmlui/mediaprobe.cpp \
    $$PWD/src/qmlui/qmlapp.cpp \
    $$PWD/src/qmlui/engine/videoengine.cpp \
    $$PWD/src/qmlui/engine/videoengine_present.cpp \
    $$PWD/src/qmlui/engine/videoengine_ring.cpp \
    $$PWD/src/qmlui/engine/videoengine_display.cpp \
    $$PWD/src/qmlui/engine/videoengine_screenshot.cpp \
    $$PWD/src/qmlui/engine/videoitem.cpp \
    $$PWD/src/qmlui/engine/displaytexture.cpp \
    $$PWD/src/qmlui/engine/videoengine_scope.cpp \
    $$PWD/src/qmlui/engine/waveformitem.cpp \
    $$PWD/src/qmlui/present/windowchrome.cpp \
    $$PWD/src/qmlui/present/vblankclock.cpp \
    $$PWD/src/qmlui/present/vblankmeasure.cpp \
    $$PWD/src/qmlui/present/presenthost.cpp \
    $$PWD/src/qmlui/hmd/hmdoutput.cpp \
    $$PWD/src/qmlui/hmd/hmdcontrols.cpp \
    $$PWD/src/qmlui/hmd/hmdpanel.cpp \
    $$PWD/src/qmlui/hmd/hmdlibrary.cpp \
    $$PWD/src/videoprocess/common/thumbnail.cpp \
    $$PWD/src/qmlui/hmd/hmdsession.cpp \
    $$PWD/src/qmlui/hmd/xrruntime.cpp \
    $$PWD/src/qmlui/engine/videoengine_hmd.cpp \
    $$PWD/src/qmlui/present/dxgiswapchain.cpp \
    $$PWD/src/qmlui/present/hdrdisplay.cpp \
    $$PWD/src/qmlui/present/presenttimeline.cpp \
    $$PWD/src/qmlui/present/d3d11framesync.cpp \
    $$PWD/src/qmlui/present/quickinputforwarder.cpp \
    $$PWD/src/qmlui/settings/decodesettings.cpp \
    $$PWD/src/qmlui/settings/encodecontroller.cpp \
    $$PWD/src/qmlui/settings/screenshotsettings.cpp \
    $$PWD/src/qmlui/settings/filterkernel.cpp \
    $$PWD/src/qmlui/settings/tonecurve.cpp \
    $$PWD/src/qmlui/diag/displayprobe.cpp \
    $$PWD/src/qmlui/diag/perfmeter.cpp \
    $$PWD/src/qmlui/diag/sparklineitem.cpp \
    $$PWD/src/qmlui/diag/presenttrace.cpp \
    $$PWD/src/qmlui/diag/guiactivity.cpp \
    $$PWD/src/qmlui/diag/guistallwatch.cpp \
    $$PWD/src/qmlui/diag/gpumemlog.cpp \
    $$PWD/src/qmlui/diag/gpufault.cpp \

HEADERS += \
    $$PWD/src/videoprocess/decode_thread.h \
    $$PWD/src/videoprocess/audio_decode.h \
    $$PWD/src/videoprocess/audio_route.h \
    $$PWD/src/videoprocess/audio_speed.h \
    $$PWD/src/videoprocess/cpu/cpudecode.h \
    $$PWD/src/videoprocess/cpu/upload_ring.h \
    $$PWD/src/videoprocess/cpu/pinned_frames.h \
    $$PWD/src/videoprocess/cpu/pixfmt_layout.h \
    $$PWD/src/videoprocess/nvgpu/nvgpudecode.h \
    $$PWD/src/videoprocess/nvgpu/nvdec_probe.h \
    $$PWD/src/videoprocess/nvgpu/decode_gpu_map.h \
    $$PWD/src/videoprocess/seq/seqdecode.h \
    $$PWD/src/videoprocess/seq/seq_prefetch.h \
    $$PWD/src/videoprocess/seq/image_files.h \
    $$PWD/src/videoprocess/seq/cpu_cores.h \
    $$PWD/src/videoprocess/encode/save_encode.h \
    $$PWD/src/videoprocess/encode/save_encode_common.h \
    $$PWD/src/videoprocess/encode/encode_chroma.h \
    $$PWD/src/videoprocess/common/xfer_codec.h \
    $$PWD/src/videoprocess/common/hdr_light.h \
    $$PWD/src/videoprocess/common/source_color.h \
    $$PWD/src/videoprocess/common/dovi_rpu.h \
    $$PWD/src/videoprocess/common/nal_units.h \
    $$PWD/src/videoprocess/common/sent_pts.h \
    $$PWD/src/info/info_thread.h \
    $$PWD/src/info/logfile_control.h \
    $$PWD/src/imageprocess/cuda_imageprocess.h \
    $$PWD/src/imageprocess/procparams.h \
    $$PWD/src/imageprocess/cube_lut.h \
    $$PWD/src/imageprocess/framestore.h \
    $$PWD/src/imageprocess/d3d11planes.h \
    $$PWD/src/main/__global__.h \
    $$PWD/src/main/fps_thread.h \
    $$PWD/src/main/gpuworklog.h \
    $$PWD/src/main/renderdebug.h \
    $$PWD/src/main/apicheck.h \
    $$PWD/src/main/ffmpeglog.h \
    $$PWD/src/main/vrampolicy.h \
    $$PWD/src/main/driverprofile.h \
    $$PWD/src/main/startupfile.h \
    $$PWD/src/main/openrequest.h \
    $$PWD/src/qmlui/player/playercontroller.h \
    $$PWD/src/qmlui/player/vrsource.h \
    $$PWD/src/qmlui/mediaprobe.h \
    $$PWD/src/qmlui/qmlapp.h \
    $$PWD/src/qmlui/engine/videoengine.h \
    $$PWD/src/qmlui/engine/videoitem.h \
    $$PWD/src/qmlui/engine/displaytexture.h \
    $$PWD/src/qmlui/engine/waveformitem.h \
    $$PWD/src/qmlui/present/windowchrome.h \
    $$PWD/src/qmlui/present/vblankclock.h \
    $$PWD/src/qmlui/present/vblankmeasure.h \
    $$PWD/src/qmlui/present/presenthost.h \
    $$PWD/src/qmlui/hmd/hmdoutput.h \
    $$PWD/src/qmlui/hmd/hmdcontrols.h \
    $$PWD/src/qmlui/hmd/hmdpanel.h \
    $$PWD/src/qmlui/hmd/hmdlibrary.h \
    $$PWD/src/videoprocess/common/stream_info.h \
    $$PWD/src/videoprocess/common/thumbnail.h \
    $$PWD/src/qmlui/hmd/hmdsession.h \
    $$PWD/src/qmlui/hmd/xrruntime.h \
    $$PWD/src/qmlui/engine/hmdfeed.h \
    $$PWD/src/qmlui/engine/hmdcadence.h \
    $$PWD/src/qmlui/engine/hmdpace.h \
    $$PWD/src/qmlui/present/dxgiswapchain.h \
    $$PWD/src/qmlui/present/hdrdisplay.h \
    $$PWD/src/qmlui/present/presenttimeline.h \
    $$PWD/src/qmlui/present/d3d11framesync.h \
    $$PWD/src/qmlui/present/quickinputforwarder.h \
    $$PWD/src/qmlui/settings/decodesettings.h \
    $$PWD/src/qmlui/settings/encodecontroller.h \
    $$PWD/src/qmlui/settings/screenshotsettings.h \
    $$PWD/src/qmlui/settings/filterkernel.h \
    $$PWD/src/qmlui/settings/tonecurve.h \
    $$PWD/src/qmlui/diag/recentsamples.h \
    $$PWD/src/qmlui/diag/displayprobe.h \
    $$PWD/src/qmlui/diag/perfmeter.h \
    $$PWD/src/qmlui/diag/sparklineitem.h \
    $$PWD/src/qmlui/diag/presenttrace.h \
    $$PWD/src/qmlui/diag/guiactivity.h \
    $$PWD/src/qmlui/diag/guistallwatch.h \
    $$PWD/src/qmlui/diag/gpumemlog.h \
    $$PWD/src/qmlui/diag/gpufault.h

# UI の QML
RESOURCES += \
    $$PWD/qml.qrc


# #open cvリンク
# OPENCV_DIR = "$$PWD/OpenCV_withCUDA"

# INCLUDEPATH += $$OPENCV_DIR/include
# LIBS += -L$$OPENCV_DIR/x64/vc17/lib \
#         -lopencv_world4120  # ← ".lib" は不要！

#CUDAリンク
CUDA_DIR = "$$THIRDPARTY_DIR/NVIDIAGPUComputingToolkit/CUDA/v13.0"

INCLUDEPATH += $$CUDA_DIR/include
LIBS += -L$$CUDA_DIR/lib/x64 \
        -lcuda \
        -lcudart \
        -lnppc \
        -lnppial \
        -lnppicc \
        -lnppidei \
        -lnppif \
        -lnppig \
        -lnppim \
        -lnppist \
        -lnppisu \
        -lnvml        # GPU の使用率など（info_thread）。nvml.lib は CUDA Toolkit の lib/x64 に入っている

# ---- CUDA カーネル（cuda_kernels/*.cu）を qmake のビルドで nvcc に通す ----
#   以前は cuda_kernels/*.bat で obj_out/*.obj を作ってリンクしていた（bat は不要になった）。
#   ・コンパイルするのは下の CUDA_SOURCES に書いたファイルだけ（増やしたらここに足して qmake）
#     ファイル名の 8bit / 10bit は処理経路（全解像度の画像の形式）を表す
#       8bit 経路  = RGBA8（8bit 素材）
#       10bit 経路 = RGBA16（10bit 以上の素材。VideoEngine が自動で切り替え）
#       decode_8bit.cu     : NVDEC の NV12 → RGBA8
#       encode_8bit.cu     : RGBA8 → NV12（エンコード入力）
#       histogram_8bit.cu  : RGBA8 からヒストグラム
#       decode_10bit.cu    : NVDEC の P010 → RGBA16
#       decode_cpu.cu      : CPU デコードのプレーン（画素形式は plane_layout.h の表で読む）→ RGBA8 / RGBA16
#       encode_10bit.cu    : RGBA16 → NV12 / P010（エンコード入力）/ RGBA8（画像保存）
#       histogram_10bit.cu : RGBA16 からヒストグラム（1024 段。集計先の構造体は histogram_10bit.h）
#       waveform.cu        : 波形モニターの線の画像（RGBA8 / RGBA16 / RGBA16F から。引数と式は waveform.h）
#       tiles_10bit.h      : 10bit 経路のカーネルへ渡すタイルの構造体（cuda_imageprocess.cpp と共用）
#       tile_layout.h      : タイルの本数の上限（16）と本数 → 列 × 行（デコード・変換・書き出し・UI で共用）
#       split_image.h      : 1 辺 16384 を超える全解像度の画像を面（2×2 まで）に分けて読み書きする（SplitSurf / SplitTex）
#       plane_layout.h     : CPU デコードのプレーンの読み方と 1 画素の変換（decode_cpu.cu とホストで共用）
#       orientation.h      : 画像の向き（回転・反転）。表示の位置 → 元画像の位置（display_view.cu・画像保存・画面の座標・書き出しの印で共用）
#       decode_rows.cuh    : NVDEC のタイル → RGBA の行ごとの共通部（decode_8bit / decode_10bit。デコードの本線）
#       encode_rows.cuh    : RGBA → NV12 / P010 のタイルの行ごとの共通部（encode_8bit / encode_10bit。エンコードの本線）
#       xfer_compress.cu   : マルチ GPU の圧縮転送（差分・詰め直し・圧縮チャンクの受け渡し。xfer_codec.cpp から）
#       proc_filters.cu    : 処理パス（補正・ガウシアン・ソーベル・平均化）。8bit / 10bit 両方
#                            （rgba8 / rgba16 のカーネルを並べる。引数の構造体は proc_filters.h。パスの並びは
#                            src/imageprocess/cuda_imageprocess_filters.cpp）
#       display_view.cu    : 表示用の縮小（面積平均）と表示ツール（比較・チャンネル・ゼブラ・タイル境界）。
#                            全解像度 → 表示の大きさの組のテクスチャ（RGBA16F）。引数の構造体は display_view.h
#       vr_view.h          : VR（360° / 180°）・立体の素材の、画面の位置 → 元画像の位置（display_view.cu・スポイト・画面の大きさで共用）
#       hdr_color.h        : HDR 素材（PQ / HLG）の色の計算（リニア化・SDR への圧縮。カーネルとホストで共用。docs/PLAN_HDR.md）
#       log_color.h        : Log 素材（S-Log3 など）の色の計算と .cube の表の引き方（カーネルとホストで共用。docs/PLAN_HDR.md 8）
#       half4.cuh          : RGBA16F の 1 画素の詰め方・開き方（HDR の全解像度の画像・表示の組）
#       dovi_color.h       : Dolby Vision プロファイル 5 の色の計算（コマごとの補正 → BT.2020 のリニア。カーネルとホストで共用）
#       proc_color.cuh     : SDR 素材の補正の 1 画素の式（proc_filters と、変換しながら補正する decode_* で共用）
#       write_area.h       : 変換しながら補正するとき、補正前・補正後のどこを書くか（SDR / HDR 共通）
#       pixel_noise.h      : 画素の位置だけで決まる乱数（waveform・sdr_expand で共用）
#       sdr_expand.h       : SDR 素材の HDR 化（明るい所を伸ばす・平らな所の縞をならす。display_view.cu。docs/RENDER_CORE.md 1.10）
#       hdr_grade.h        : HDR 素材の補正（画像補正・色補正・トーンカーブ）の式と補正の目盛り（カーネルとホストで共用）
#       proc_hdr.cu        : HDR 素材の処理パス（RGBA16F → RGBA16F）
#       hdr_sdr.cu         : HDR 素材の処理後（RGBA16F）→ SDR の RGBA16（保存・SDR での書き出しのときだけ）
#       hdr_peak.cu        : HDR 素材の場面ごとの明るさを測る（圧縮の基準。式と状態は hdr_peak.h。docs/RENDER_CORE.md 1.6）
#     起動口は src/imageprocess/cuda_imageprocess.cpp
#   ・.cu を変更しただけなら通常のビルドで、変わったものだけ再コンパイルされる
#   ・cuda_kernels/ の .cuh / .h を変えると、全カーネルを再コンパイルする
#   ・nvcc はプロジェクト同梱の CUDA_DIR/bin を優先（無ければ PATH の nvcc）
#   ・cl.exe は Qt Creator の MSVC キットの環境から見つかる
#   ・対象 GPU: Turing（sm_75）以降。CUDA 13 は Pascal（sm_61）以前を扱えない
CUDA_SOURCES = \
    $$PWD/cuda_kernels/decode_8bit.cu \
    $$PWD/cuda_kernels/encode_8bit.cu \
    $$PWD/cuda_kernels/histogram_8bit.cu \
    $$PWD/cuda_kernels/decode_10bit.cu \
    $$PWD/cuda_kernels/decode_cpu.cu \
    $$PWD/cuda_kernels/encode_10bit.cu \
    $$PWD/cuda_kernels/histogram_10bit.cu \
    $$PWD/cuda_kernels/waveform.cu \
    $$PWD/cuda_kernels/xfer_compress.cu \
    $$PWD/cuda_kernels/proc_filters.cu \
    $$PWD/cuda_kernels/display_view.cu \
    $$PWD/cuda_kernels/proc_hdr.cu \
    $$PWD/cuda_kernels/hdr_sdr.cu \
    $$PWD/cuda_kernels/hdr_peak.cu
CUDA_HEADERS = $$files($$PWD/cuda_kernels/*.cuh) $$files($$PWD/cuda_kernels/*.h)
CUDA_ARCHS   = 75 86 89 90 120

NVCC = $$CUDA_DIR/bin/nvcc.exe
!exists($$NVCC): NVCC = nvcc
NVCC = $$shell_path($$NVCC)

for(arch, CUDA_ARCHS): CUDA_GENCODE += -gencode arch=compute_$${arch},code=sm_$${arch}
# ランタイムライブラリは本体のビルド（Debug は /MDd、Release は /MD）に合わせる。
#   出力先も分ける（同じビルドフォルダで Debug / Release を切り替えても古い obj を使わない）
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

#ffmpeg
ffmpeg_DIR = "$$THIRDPARTY_DIR/ffmpeg"

INCLUDEPATH += $$ffmpeg_DIR/include
LIBS += -L$$ffmpeg_DIR/lib

LIBS += -lavformat
LIBS += -lavcodec
LIBS += -lavfilter        # もし使うなら
LIBS += -lswresample
LIBS += -lswscale
LIBS += -lavutil

#gpuimg
gpuimg_DIR = "$$THIRDPARTY_DIR/gpuimg"

INCLUDEPATH += $$gpuimg_DIR/include
LIBS += -L$$gpuimg_DIR/lib

LIBS += -lgpuimg


# ---- 実行に必要な DLL をビルド後に exe と同じフォルダへコピー（Windows）----
#   3rdparty/ の各 bin から、このアプリが読み込む DLL だけをコピーする（xcopy /D = 新しいときだけ上書き）。
#   ・リンク（exe の作り直し）のときに動く。exe が最新で DLL だけ無い場合は「リビルド」すること
#   ・nvml.dll / nvapi64.dll / nvcuda.dll は NVIDIA のドライバに入っているのでコピーしない
#   ・DLL を足したら下の DEPLOY_DLLS に足す
win32 {
    # exe の出力先（debug_and_release なら debug / release のサブフォルダ）
    EXE_DIR = $$OUT_PWD
    !isEmpty(DESTDIR) {
        EXE_DIR = $$DESTDIR
    } else: debug_and_release {
        CONFIG(debug, debug|release): EXE_DIR = $$OUT_PWD/debug
        else:                         EXE_DIR = $$OUT_PWD/release
    }

    # 場所は THIRDPARTY_DIR から直接組み立てる（CUDA_DIR などは "" 付きの値なので、そのまま繋ぐと引用符が混ざる）
    CUDA_BIN_DIR   = $$THIRDPARTY_DIR/NVIDIAGPUComputingToolkit/CUDA/v13.0/bin/x64
    FFMPEG_BIN_DIR = $$THIRDPARTY_DIR/ffmpeg/bin
    GPUIMG_BIN_DIR = $$THIRDPARTY_DIR/gpuimg/bin
    DEPLOY_DLLS = \
        $$CUDA_BIN_DIR/cudart64_13.dll \
        $$CUDA_BIN_DIR/nppc64_13.dll \
        $$CUDA_BIN_DIR/nppial64_13.dll \
        $$CUDA_BIN_DIR/nppicc64_13.dll \
        $$CUDA_BIN_DIR/nppidei64_13.dll \
        $$CUDA_BIN_DIR/nppif64_13.dll \
        $$CUDA_BIN_DIR/nppig64_13.dll \
        $$CUDA_BIN_DIR/nppim64_13.dll \
        $$CUDA_BIN_DIR/nppist64_13.dll \
        $$CUDA_BIN_DIR/nppisu64_13.dll \
        $$FFMPEG_BIN_DIR/avcodec-63.dll \
        $$FFMPEG_BIN_DIR/avformat-63.dll \
        $$FFMPEG_BIN_DIR/avfilter-12.dll \
        $$FFMPEG_BIN_DIR/avdevice-63.dll \
        $$FFMPEG_BIN_DIR/avutil-61.dll \
        $$FFMPEG_BIN_DIR/swresample-7.dll \
        $$FFMPEG_BIN_DIR/swscale-10.dll \
        $$GPUIMG_BIN_DIR/gpuimg.dll \
        $$THIRDPARTY_DIR/nvcomp/bin/nvcomp64_6.dll

    for(dll, DEPLOY_DLLS) {
        !exists($$dll): warning("コピーする DLL が見つかりません: $$dll")
        # コピー先はフォルダ（リンク後なので必ずある）。末尾に \ を付けない（"…\" が引用符の扱いを壊す）
        QMAKE_POST_LINK += xcopy /D /Y /Q $$shell_quote($$shell_path($$dll)) $$shell_quote($$shell_path($$EXE_DIR)) >nul $$escape_expand(\n\t)
    }
}

# Default rules for deployment.
qnx: target.path = /tmp/$${TARGET}/bin
else: unix:!android: target.path = /opt/$${TARGET}/bin
!isEmpty(target.path): INSTALLS += target
