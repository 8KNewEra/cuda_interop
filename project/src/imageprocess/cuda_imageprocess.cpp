#include "src/imageprocess/cuda_imageprocess.h"
#include "src/main/apicheck.h"
#include <algorithm>
#include <atomic>

// CUDA カーネルの起動口（cudaLaunchKernel で呼ぶ）。
//   カーネル本体は cuda_kernels/ の
//     8bit 経路（RGBA8 テクスチャ） : decode_8bit / encode_8bit / histogram_8bit
//     10bit 経路（RGBA16 テクスチャ）: decode_10bit / encode_10bit / histogram_10bit
//     処理パス（両方の経路）        : proc_filters（パスの並び・バッファは cuda_imageprocess_filters.cpp）
//     表示（両方の経路）            : display_view（全解像度 → 表示の大きさ ＋ 表示ツール）
//   どちらを使うかは VideoEngine が素材のビット深度で決める。
//   カーネルを足すときは .cu に extern "C" で書き、下の extern 宣言とメソッドを足す。

// CUDA カーネル（cuda_kernels/*.cu。extern "C" で名前をそのまま公開）
// 行ごとの変換は、色差の形式ごとにカーネルがある（decode_rows.cuh の DECODE_ROWS_KERNELS、encode_rows.cuh の ENCODE_ROWS_KERNELS）: 宣言と、形式で選ぶ式
#define CHROMA_KERNEL_DECL(name, PARAMS) __global__ void name##_kernel PARAMS; __global__ void name##_422_kernel PARAMS; __global__ void name##_444_kernel PARAMS
#define CHROMA_KERNEL_PICK(name, c) ((c) == CHROMA_444 ? (const void*)name##_444_kernel : (c) == CHROMA_422 ? (const void*)name##_422_kernel : (const void*)name##_kernel)

extern "C"{
    // ---- decode_cpu.cu: CPU デコードのプレーン → RGBA8 / RGBA16 の surface ----
    __global__ void cpu_to_rgba8_kernel(SplitSurf out, PlanePtrs src, PlaneLayout L, int width, int height, YuvCoef c);
    __global__ void turn_copy_kernel(const uint8_t* src, size_t srcPitch, uint8_t* dst, size_t dstPitch, int width, int height, int turn, int bpp);
    __global__ void alpha_opaque_kernel(uint8_t* img, size_t pitch, int width, int height, int is16);
    __global__ void alpha_copy_kernel(SplitSurf src, SplitSurf dst, int width, int height, int is16);
    __global__ void cpu_to_rgba16_kernel(SplitSurf out, PlanePtrs src, PlaneLayout L, int width, int height, YuvCoef c);

    // ---- histogram_8bit.cu: ヒストグラム ----
    __global__ void calc_histogram_shared_kernel(HistData* Histdata,SplitTex texObj, int width, int height);

    // ---- decode_10bit.cu: デコード結果 → RGBA の surface（RGBA16） ----
    __global__ void p010_tiles_to_rgba16_surf_kernel(SplitSurf out, P010Tiles t, int outW, int outH, YuvCoef c);
    CHROMA_KERNEL_DECL(decode_rows_p010_to_rgba16, (SplitSurf out, P010Tiles t, int outW, int outH, YuvCoef c));
    CHROMA_KERNEL_DECL(decode_rows_nv12_to_rgba8, (SplitSurf out, P010Tiles t, int outW, int outH, YuvCoef c));   // decode_8bit.cu
    __global__ void nv12_tiles_to_rgba8_surf_kernel(SplitSurf out, P010Tiles t, int outW, int outH, YuvCoef c);    // decode_8bit.cu
    __global__ void rgba16_to_rgba8_tex_kernel(SplitTex In, uint8_t* out, size_t pitch, int width, int height, int dither, int keepAlpha);
    CHROMA_KERNEL_DECL(decode_rows_nv12_to_rgba8_color, (SplitSurf in, SplitSurf out, WriteArea area, P010Tiles t, int outW, int outH, YuvCoef c, procgpu::ColorArgs color));
    CHROMA_KERNEL_DECL(decode_rows_p010_to_rgba16_color, (SplitSurf in, SplitSurf out, WriteArea area, P010Tiles t, int outW, int outH, YuvCoef c, procgpu::ColorArgs color));
    CHROMA_KERNEL_DECL(encode_rows_rgba16_to_nv12, (SplitTex In, NV12Tiles t, int srcW, int srcH, int dither));
    CHROMA_KERNEL_DECL(encode_rows_rgba16_to_p010, (SplitTex In, NV12Tiles t, int srcW, int srcH));
    // ---- encode_8bit.cu: RGBA8 の画像 → NV12（エンコード入力。行ごとの本線）----
    CHROMA_KERNEL_DECL(encode_rows_rgba8_to_nv12, (SplitTex In, NV12Tiles t, int srcW, int srcH));

    // ---- histogram_10bit.cu: RGBA16 の画像 からヒストグラム（1024 段） ----
    __global__ void calc_histogram_rgba16_kernel(HistData10* Histdata, SplitTex texObj, int width, int height);

    // ---- waveform.cu: 波形モニター ----
    __global__ void waveform_rgba8_kernel(WaveArgs a);
    __global__ void waveform_rgba16_kernel(WaveArgs a);
    __global__ void waveform_rgba16f_kernel(WaveArgs a, int gradeOn, HdrGradeArgs grade);

    // ---- proc_filters.cu: 処理パス（rgba8 = 8bit 経路、rgba16 = 10bit 経路。convolve は r1..r4 = 3×3..9×9）----
    __global__ void proc_color_rgba8_kernel (procgpu::Image src, procgpu::Image dst, int w, int h, procgpu::ColorArgs a);
    __global__ void proc_color_rgba16_kernel(procgpu::Image src, procgpu::Image dst, int w, int h, procgpu::ColorArgs a);
    __global__ void proc_convolve_r1_rgba8_kernel (procgpu::Image src, procgpu::Image dst, int w, int h, procgpu::ConvArgs a, int usePre, procgpu::ColorArgs pre);
    __global__ void proc_convolve_r2_rgba8_kernel (procgpu::Image src, procgpu::Image dst, int w, int h, procgpu::ConvArgs a, int usePre, procgpu::ColorArgs pre);
    __global__ void proc_convolve_r3_rgba8_kernel (procgpu::Image src, procgpu::Image dst, int w, int h, procgpu::ConvArgs a, int usePre, procgpu::ColorArgs pre);
    __global__ void proc_convolve_r4_rgba8_kernel (procgpu::Image src, procgpu::Image dst, int w, int h, procgpu::ConvArgs a, int usePre, procgpu::ColorArgs pre);
    __global__ void proc_convolve_r1_rgba16_kernel(procgpu::Image src, procgpu::Image dst, int w, int h, procgpu::ConvArgs a, int usePre, procgpu::ColorArgs pre);
    __global__ void proc_convolve_r2_rgba16_kernel(procgpu::Image src, procgpu::Image dst, int w, int h, procgpu::ConvArgs a, int usePre, procgpu::ColorArgs pre);
    __global__ void proc_convolve_r3_rgba16_kernel(procgpu::Image src, procgpu::Image dst, int w, int h, procgpu::ConvArgs a, int usePre, procgpu::ColorArgs pre);
    __global__ void proc_convolve_r4_rgba16_kernel(procgpu::Image src, procgpu::Image dst, int w, int h, procgpu::ConvArgs a, int usePre, procgpu::ColorArgs pre);
    __global__ void proc_sobel_rgba8_kernel (procgpu::Image src, procgpu::Image dst, int w, int h, procgpu::SobelArgs a, int usePre, procgpu::ColorArgs pre);
    __global__ void proc_sobel_rgba16_kernel(procgpu::Image src, procgpu::Image dst, int w, int h, procgpu::SobelArgs a, int usePre, procgpu::ColorArgs pre);
    __global__ void proc_convolve_r1_rgba16f_kernel(procgpu::Image src, procgpu::Image dst, int w, int h, procgpu::ConvArgs a, procgpu::HdrFilterArgs hdr);
    __global__ void proc_convolve_r2_rgba16f_kernel(procgpu::Image src, procgpu::Image dst, int w, int h, procgpu::ConvArgs a, procgpu::HdrFilterArgs hdr);
    __global__ void proc_convolve_r3_rgba16f_kernel(procgpu::Image src, procgpu::Image dst, int w, int h, procgpu::ConvArgs a, procgpu::HdrFilterArgs hdr);
    __global__ void proc_convolve_r4_rgba16f_kernel(procgpu::Image src, procgpu::Image dst, int w, int h, procgpu::ConvArgs a, procgpu::HdrFilterArgs hdr);
    __global__ void proc_sobel_rgba16f_kernel(procgpu::Image src, procgpu::Image dst, int w, int h, procgpu::SobelArgs a, procgpu::HdrFilterArgs hdr);
    __global__ void proc_copy_rgba8_kernel (procgpu::Image src, procgpu::Image dst, int w, int h);
    __global__ void proc_copy_rgba16_kernel(procgpu::Image src, procgpu::Image dst, int w, int h);

    // ---- display_view.cu: 表示用の縮小と表示ツール（出力は RGBA16）----
    __global__ void display_view_rgba8_kernel (dispgpu::ViewArgs a);
    __global__ void display_view_rgba16_kernel(dispgpu::ViewArgs a);
    __global__ void display_view_rgba16f_kernel(dispgpu::ViewArgs a);   // HDR 素材
    __global__ void display_view_vr_rgba8_kernel (dispgpu::ViewArgs a);   // VR・立体
    __global__ void display_view_vr_rgba16_kernel(dispgpu::ViewArgs a);
    __global__ void display_view_vr_rgba16f_kernel(dispgpu::ViewArgs a);
    __global__ void display_view_hmd_rgba8_kernel (dispgpu::ViewArgs a);  // HMD
    __global__ void display_view_hmd_rgba16_kernel(dispgpu::ViewArgs a);
    __global__ void display_view_hmd_rgba16f_kernel(dispgpu::ViewArgs a);
    __global__ void hmd_shrink_sdr_kernel(SplitTex src, cudaSurfaceObject_t out, int w, int h, int k);
    __global__ void hmd_shrink_hdr_kernel(SplitTex src, cudaSurfaceObject_t out, int w, int h, int k);
    __global__ void display_view_pack_kernel(cudaSurfaceObject_t src, uint8_t* dst, size_t pitch, int width, int height, int is16);
    __global__ void display_shrink_rgba8_kernel(dispgpu::ViewArgs a, void* dst);
    __global__ void display_shrink_rgba16_kernel(dispgpu::ViewArgs a, void* dst);
    __global__ void display_shrink_rgba16f_kernel(dispgpu::ViewArgs a, void* dst);

    // ---- HDR 素材（RGBA16F）: decode_cpu.cu / decode_10bit.cu / hdr_sdr.cu ----
    __global__ void cpu_to_rgba16f_kernel(SplitSurf out, PlanePtrs src, PlaneLayout L, int width, int height, YuvCoef c, HdrSource hs);
    CHROMA_KERNEL_DECL(decode_rows_p010_to_rgba16f, (SplitSurf out, P010Tiles t, int outW, int outH, YuvCoef c, HdrSource src, HdrPeakMap map));
    CHROMA_KERNEL_DECL(decode_rows_nv12_to_rgba16f, (SplitSurf out, P010Tiles t, int outW, int outH, YuvCoef c, HdrSource src, HdrPeakMap map));
    __global__ void decode_rows_p010_dovi_to_rgba16f_kernel(SplitSurf out, P010Tiles t, int outW, int outH, DoviParams p, HdrPeakMap map);
    CHROMA_KERNEL_DECL(decode_rows_p010_to_rgba16f_graded, (SplitSurf in, SplitSurf out, WriteArea area, P010Tiles t, int outW, int outH, YuvCoef c, HdrSource src, HdrGradeArgs grade, HdrPeakMap map));
    CHROMA_KERNEL_DECL(decode_rows_nv12_to_rgba16f_graded, (SplitSurf in, SplitSurf out, WriteArea area, P010Tiles t, int outW, int outH, YuvCoef c, HdrSource src, HdrGradeArgs grade, HdrPeakMap map));
    __global__ void nv12_tiles_to_rgba16f_surf_kernel(SplitSurf out, P010Tiles t, int outW, int outH, YuvCoef c, HdrSource src, HdrPeakMap map);
    __global__ void p010_tiles_to_rgba16f_surf_kernel(SplitSurf out, P010Tiles t, int outW, int outH, YuvCoef c, HdrSource src, HdrPeakMap map);
    CHROMA_KERNEL_DECL(decode_rows_p010_log, (SplitSurf out, P010Tiles t, int outW, int outH, YuvCoef c, LogArgs a, HdrPeakMap map));   // Log 素材
    CHROMA_KERNEL_DECL(decode_rows_nv12_log, (SplitSurf out, P010Tiles t, int outW, int outH, YuvCoef c, LogArgs a, HdrPeakMap map));
    __global__ void cpu_log_kernel(SplitSurf out, PlanePtrs src, PlaneLayout L, int width, int height, YuvCoef c, LogArgs a);
    CHROMA_KERNEL_DECL(encode_rows_rgba16f_to_log_p010, (SplitTex In, NV12Tiles t, int srcW, int srcH, LogEncodeArgs e));
    CHROMA_KERNEL_DECL(encode_rows_rgba16f_to_p010, (SplitTex In, NV12Tiles t, int srcW, int srcH, int trc));   // encode_10bit.cu
    __global__ void proc_color_rgba16f_kernel(SplitTex in, SplitSurf out, int width, int height, HdrGradeArgs a);   // proc_hdr.cu
    __global__ void calc_histogram_rgba16f_kernel(HistData10* Histdata, SplitTex texObj, int width, int height, float peak, const float* scenePeak, int gradeOn, HdrGradeArgs grade, HdrLook look);   // histogram_10bit.cu
    __global__ void hdr_to_sdr16_kernel(SplitTex in, SplitSurf out, int width, int height, float peak, const float* scenePeak, int gradeOn, HdrGradeArgs grade, HdrLook look);
    __global__ void hdr_peak_count_kernel(unsigned int* bins, HdrPeakSource s, HdrGradeArgs grade);   // hdr_peak.cu
    __global__ void hdr_peak_settle_kernel(unsigned int* bins, HdrPeakState* state, float* shown, int gradeOn, HdrPeakStep step);
}

// --------------------------------------------------------------
// カーネル起動の共通チェック
// --------------------------------------------------------------
//   失敗は警告に出す（毎コマ続くことがあるので最初の 20 回まで）
static bool launch_check(cudaError_t err, const char* name)
{
    static std::atomic<int> fails{0};
    if (err == cudaSuccess) err = cudaGetLastError();
    else cudaGetLastError();
    if (err == cudaSuccess) return true;
    if (fails.fetch_add(1) < 20) qWarning() << "[CUDA] kernel launch failed (" << name << "):" << cudaGetErrorString(err);
    return false;
}

CUDA_ImageProcess::CUDA_ImageProcess(){
    qDebug() << "CUDA_ImageProces: Constructor called";
}

CUDA_ImageProcess::~CUDA_ImageProcess(){
    if (peakMap_)   cudaFree(peakMap_);
    if (peakBins_)  cudaFree(peakBins_);
    if (peakState_) cudaFree(peakState_);
    if (peakHost_)  cudaFreeHost(peakHost_);
    if (logLut_)    cudaFree(logLut_);
    proc_release();        // 処理パスのバッファ（cudaFree は GPU の仕事が終わるのを待ってから放す）
    qDebug() << "CUDA_ImageProces: Destructor called";
}

// ==============================================================
// CPU デコードのプレーン → RGBA の surface（decode_cpu.cu）
// ==============================================================
static dim3 plane_grid(int width, int height, dim3 block)
{
    return dim3((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
}

bool CUDA_ImageProcess::cpu_frame_to_surf(SplitSurf out, const PlanePtrs& src, const PlaneLayout& L,
                                       int width, int height, const YuvCoef& c, bool out16, cudaStream_t stream)
{
    PlanePtrs   ss = src;
    PlaneLayout ll = L;
    YuvCoef     cc = c;
    void* args[] = { &out, &ss, &ll, &width, &height, &cc };
    dim3 block(32, 8);
    const void* k = out16 ? (const void*)cpu_to_rgba16_kernel : (const void*)cpu_to_rgba8_kernel;
    cudaError_t err = cudaLaunchKernel(k, plane_grid(width, height, block), block, args, 0, stream);
    return launch_check(err, out16 ? "cpu_to_rgba16_kernel" : "cpu_to_rgba8_kernel");
}

// NVDEC のタイルの行ごとのカーネル（decode_rows.cuh）。1 ブロック = 1 タイルの Y 2 行 + UV 1 行（4:2:2・4:4:4 は 1 行）
static bool launch_decode_rows(const void* kernel, const char* name, void** args, const P010Tiles& t, cudaStream_t stream)
{
    dim3 block(256);
    dim3 grid(t.chroma == CHROMA_420 ? (t.srcH + 1) / 2 : t.srcH, t.count);
    return launch_check(cudaLaunchKernel(kernel, grid, block, args, 0, stream), name);
}

// ---- HDR 素材（RGBA16F。hdr_color.h）----
bool CUDA_ImageProcess::cpu_frame_to_surf_hdr(SplitSurf out, const PlanePtrs& src, const PlaneLayout& L,
                                              int width, int height, const YuvCoef& c, HdrSource hs, cudaStream_t stream)
{
    PlanePtrs   ss = src;
    PlaneLayout ll = L;
    YuvCoef     cc = c;
    void* args[] = { &out, &ss, &ll, &width, &height, &cc, &hs };
    dim3 block(32, 8);
    cudaError_t err = cudaLaunchKernel((const void*)cpu_to_rgba16f_kernel, plane_grid(width, height, block), block, args, 0, stream);
    return launch_check(err, "cpu_to_rgba16f_kernel");
}

bool CUDA_ImageProcess::decode_tiles_to_rgba16f(SplitSurf out, const P010Tiles& tiles, bool nv12, int outW, int outH, const YuvCoef& c,
                                               HdrSource hs, bool perPixel, const HdrPeakMap& map, cudaStream_t stream)
{
    HdrPeakMap m = map;
    P010Tiles t = tiles;
    YuvCoef cc = c;
    void* args[] = { &out, &t, &outW, &outH, &cc, &hs, &m };
    if (perPixel) {
        dim3 block(32, 32);
        const void* k = nv12 ? (const void*)nv12_tiles_to_rgba16f_surf_kernel : (const void*)p010_tiles_to_rgba16f_surf_kernel;
        cudaError_t err = cudaLaunchKernel(k, plane_grid(outW, outH, block), block, args, 0, stream);
        return launch_check(err, nv12 ? "nv12_tiles_to_rgba16f_surf_kernel" : "p010_tiles_to_rgba16f_surf_kernel");
    }
    const void* k = nv12 ? CHROMA_KERNEL_PICK(decode_rows_nv12_to_rgba16f, t.chroma) : CHROMA_KERNEL_PICK(decode_rows_p010_to_rgba16f, t.chroma);
    return launch_decode_rows(k, nv12 ? "decode_rows_nv12_to_rgba16f_kernel" : "decode_rows_p010_to_rgba16f_kernel", args, t, stream);
}

bool CUDA_ImageProcess::decode_p010_dovi_to_rgba16f(SplitSurf out, const P010Tiles& tiles, int outW, int outH, const DoviParams& params, const HdrPeakMap& map, cudaStream_t stream)
{
    static_assert(sizeof(SplitSurf) + sizeof(P010Tiles) + sizeof(DoviParams) + sizeof(HdrPeakMap) + 64 <= 4096, "カーネルの引数は 4096 バイトまで");
    HdrPeakMap m = map;
    P010Tiles t = tiles;
    DoviParams p = params;
    void* args[] = { &out, &t, &outW, &outH, &p, &m };
    return launch_decode_rows((const void*)decode_rows_p010_dovi_to_rgba16f_kernel, "decode_rows_p010_dovi_to_rgba16f_kernel", args, t, stream);
}

// ---- Log 素材（log_color.h）----
bool CUDA_ImageProcess::decode_tiles_log(SplitSurf out, const P010Tiles& tiles, bool nv12, int outW, int outH, const YuvCoef& c,
                                         const LogArgs& a, const HdrPeakMap& map, cudaStream_t stream)
{
    P010Tiles t = tiles;
    YuvCoef cc = c;
    LogArgs aa = a;
    HdrPeakMap m = map;
    void* args[] = { &out, &t, &outW, &outH, &cc, &aa, &m };
    const void* k = nv12 ? CHROMA_KERNEL_PICK(decode_rows_nv12_log, t.chroma) : CHROMA_KERNEL_PICK(decode_rows_p010_log, t.chroma);
    return launch_decode_rows(k, nv12 ? "decode_rows_nv12_log_kernel" : "decode_rows_p010_log_kernel", args, t, stream);
}

bool CUDA_ImageProcess::cpu_frame_log(SplitSurf out, const PlanePtrs& src, const PlaneLayout& L, int width, int height,
                                      const YuvCoef& c, const LogArgs& a, cudaStream_t stream)
{
    PlanePtrs   ss = src;
    PlaneLayout ll = L;
    YuvCoef     cc = c;
    LogArgs     aa = a;
    void* args[] = { &out, &ss, &ll, &width, &height, &cc, &aa };
    dim3 block(32, 8);
    return launch_check(cudaLaunchKernel((const void*)cpu_log_kernel, plane_grid(width, height, block), block, args, 0, stream), "cpu_log_kernel");
}

bool CUDA_ImageProcess::log_lut_table(const CubeLut& lut, LogArgs& a, cudaStream_t stream)
{
    const size_t bytes = lut.px.size() * sizeof(LogLutPx);
    if (logLutSerial_ != lut.serial) {
        logLutSerial_ = 0;
        if (logLutN_ != lut.size) {   // cudaFree は、前のコマのカーネルが読み終わるのを待つ
            if (logLut_) CUDA_OK(cudaFree(logLut_));
            logLut_ = nullptr;
            logLutN_ = 0;
            if (!CUDA_OK(cudaMalloc(&logLut_, bytes))) { logLut_ = nullptr; return false; }
            logLutN_ = lut.size;
        }
        if (!CUDA_OK(cudaMemcpyAsync(logLut_, lut.px.data(), bytes, cudaMemcpyHostToDevice, stream))) return false;   // 写し方は proc_upload_curve と同じ
        logLutSerial_ = lut.serial;
    }
    a.lut  = logLut_;
    a.lutN = lut.size;
    for (int i = 0; i < 3; i++) {
        a.lutMin[i]   = lut.min[i];
        a.lutScale[i] = float(lut.size - 1) / (lut.max[i] - lut.min[i]);
    }
    return true;
}

bool CUDA_ImageProcess::decode_tiles_to_rgba16f_graded(SplitSurf in, SplitSurf out, const WriteArea& area, const P010Tiles& tiles, bool nv12, int outW, int outH, const YuvCoef& c,
                                                      HdrSource hs, const HdrGradeArgs& grade, const HdrPeakMap& map, cudaStream_t stream)
{
    HdrPeakMap m = map;
    WriteArea ar = area;
    P010Tiles t = tiles;
    YuvCoef cc = c;
    HdrGradeArgs g = grade;
    void* args[] = { &in, &out, &ar, &t, &outW, &outH, &cc, &hs, &g, &m };
    const void* k = nv12 ? CHROMA_KERNEL_PICK(decode_rows_nv12_to_rgba16f_graded, t.chroma) : CHROMA_KERNEL_PICK(decode_rows_p010_to_rgba16f_graded, t.chroma);
    return launch_decode_rows(k, nv12 ? "decode_rows_nv12_to_rgba16f_graded_kernel" : "decode_rows_p010_to_rgba16f_graded_kernel", args, t, stream);
}

bool CUDA_ImageProcess::hdr_to_sdr16(SplitTex in, SplitSurf out, int width, int height, float peak, const float* scenePeak, const HdrGradeArgs* grade, HdrLook look, cudaStream_t stream)
{
    int gradeOn = grade ? 1 : 0;
    HdrGradeArgs g = grade ? *grade : HdrGradeArgs{};
    void* args[] = { &in, &out, &width, &height, &peak, &scenePeak, &gradeOn, &g, &look };
    dim3 block(32, 8);
    cudaError_t err = cudaLaunchKernel((const void*)hdr_to_sdr16_kernel, plane_grid(width, height, block), block, args, 0, stream);
    return launch_check(err, "hdr_to_sdr16_kernel");
}

bool CUDA_ImageProcess::alpha_opaque(uint8_t* img, size_t pitch, int width, int height, bool is16, cudaStream_t stream)
{
    int wide = is16 ? 1 : 0;
    void* args[] = { &img, &pitch, &width, &height, &wide };
    dim3 block(32, 8);
    cudaError_t err = cudaLaunchKernel((const void*)alpha_opaque_kernel, plane_grid(width, height, block), block, args, 0, stream);
    return launch_check(err, "alpha_opaque_kernel");
}

bool CUDA_ImageProcess::turn_copy(const uint8_t* src, size_t srcPitch, uint8_t* dst, size_t dstPitch, int width, int height, int turn, int bpp, cudaStream_t stream)
{
    void* args[] = { &src, &srcPitch, &dst, &dstPitch, &width, &height, &turn, &bpp };
    dim3 block(32, 8);
    const bool swap = (turn & kTurnSwap) != 0;
    cudaError_t err = cudaLaunchKernel((const void*)turn_copy_kernel, plane_grid(swap ? height : width, swap ? width : height, block), block, args, 0, stream);
    return launch_check(err, "turn_copy_kernel");
}

bool CUDA_ImageProcess::alpha_copy(const SplitSurf& src, const SplitSurf& dst, int width, int height, bool is16, cudaStream_t stream)
{
    SplitSurf s = src, d = dst;
    int wide = is16 ? 1 : 0;
    void* args[] = { &s, &d, &width, &height, &wide };
    dim3 block(32, 8);
    cudaError_t err = cudaLaunchKernel((const void*)alpha_copy_kernel, plane_grid(width, height, block), block, args, 0, stream);
    return launch_check(err, "alpha_copy_kernel");
}

// ==============================================================
// ヒストグラム（RGBA8 の画像 から。histogram_8bit.cu）
// ==============================================================

// 集計のグリッド: ブロック 32×8、x は画面の幅を覆い、y は「GPU が同時に動かせるブロック数」に収まる分だけ
//   （カーネルは y を grid-stride で回る）。ブロックごとの初期化と全体への足し込みが GPU の同時実行数ぶんで済む
static dim3 hist_grid(const void* kernel, int width, int height, dim3 block)
{
    int dev = 0, sms = 0, bps = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, kernel, int(block.x * block.y), 0);
    bps = std::max(1, std::min(bps, 4));
    const int target = std::max(1, sms) * bps;
    const int gx = (width + int(block.x) - 1) / int(block.x);
    const int gyMax = (height + int(block.y) - 1) / int(block.y);
    int gy = std::max(1, target / std::max(1, gx));
    gy = std::min(gy, std::max(1, gyMax));
    return dim3(gx, gy);
}

//ヒストグラム計算
bool CUDA_ImageProcess::calc_histgram(HistData* Histdata,SplitTex texObj,int width,int height, cudaStream_t stream)
{
    void* args[] = {
        &Histdata,
        &texObj,
        &width,
        &height
    };

    dim3 block(32, 8);
    dim3 grid = hist_grid((const void*)calc_histogram_shared_kernel, width, height, block);

    cudaError_t err = cudaLaunchKernel(
        (void*)calc_histogram_shared_kernel,
        grid, block,
        args,
        0, stream);

    return launch_check(err, "calc_histogram_shared_kernel");
}


// ##############################################################
// 10bit 経路（RGBA16 テクスチャ）
// ##############################################################

// NVDEC の NV12 タイル → RGBA8（画素ごとの予備。本数によらない。decode_8bit.cu）
bool CUDA_ImageProcess::nv12_tiles_to_rgba8_surf(SplitSurf out, const P010Tiles& tiles,
                                                 int outW, int outH, const YuvCoef& c, cudaStream_t stream)
{
    P010Tiles t = tiles;
    YuvCoef cc = c;
    void* args[] = { &out, &t, &outW, &outH, &cc };
    dim3 block(32, 32);
    dim3 grid((outW + block.x - 1) / block.x, (outH + block.y - 1) / block.y);
    cudaError_t err = cudaLaunchKernel((const void*)nv12_tiles_to_rgba8_surf_kernel, grid, block, args, 0, stream);
    return launch_check(err, "nv12_tiles_to_rgba8_surf_kernel");
}

// NVDEC の P010 タイル → RGBA16（画素ごとの予備。本数によらない。decode_10bit.cu）
bool CUDA_ImageProcess::p010_tiles_to_rgba16_surf(SplitSurf out, const P010Tiles& tiles,
                                                  int outW, int outH, const YuvCoef& c, cudaStream_t stream)
{
    P010Tiles t = tiles;
    YuvCoef cc = c;
    void* args[] = { &out, &t, &outW, &outH, &cc };

    dim3 block(32,32);
    dim3 grid((outW+block.x-1)/block.x, (outH+block.y-1)/block.y);

    cudaError_t err = cudaLaunchKernel((const void*)p010_tiles_to_rgba16_surf_kernel,
                                       grid, block, args, 0, stream);
    return launch_check(err, "p010_tiles_to_rgba16_surf_kernel");
}

// NVDEC の NV12 タイル → RGBA8（8bit の NVDEC 経路の本線。詰めたタイルは差分を戻しながら。decode_8bit.cu / decode_rows.cuh）
bool CUDA_ImageProcess::decode_rows_nv12_to_rgba8(SplitSurf out, const P010Tiles& tiles,
                                                      int outW, int outH, const YuvCoef& c, cudaStream_t stream)
{
    P010Tiles t = tiles;
    YuvCoef cc = c;
    void* args[] = { &out, &t, &outW, &outH, &cc };
    return launch_decode_rows(CHROMA_KERNEL_PICK(decode_rows_nv12_to_rgba8, t.chroma), "decode_rows_nv12_to_rgba8_kernel", args, t, stream);
}

// NVDEC の P010 タイル → RGBA16（10bit の NVDEC 経路の本線。詰めたタイルは差分を戻しながら。decode_10bit.cu / decode_rows.cuh）
bool CUDA_ImageProcess::decode_rows_p010_to_rgba16(SplitSurf out, const P010Tiles& tiles,
                                                       int outW, int outH, const YuvCoef& c, cudaStream_t stream)
{
    P010Tiles t = tiles;
    YuvCoef cc = c;
    void* args[] = { &out, &t, &outW, &outH, &cc };
    return launch_decode_rows(CHROMA_KERNEL_PICK(decode_rows_p010_to_rgba16, t.chroma), "decode_rows_p010_to_rgba16_kernel", args, t, stream);
}

// ---- エンコード入力: 行ごと（encode_rows.cuh）。1 ブロック = 1 タイルの Y 2 行 + UV 1 行 ----
//   圧縮転送のタイル（tiles.packed[q]）は XferCodec の詰めた並びへ直接書く
static bool launch_encode_rows(const void* kernel, const char* name, void** args, const NV12Tiles& t, cudaStream_t stream)
{
    dim3 block(256);
    dim3 grid((t.outH + 1) / 2, t.count);
    return launch_check(cudaLaunchKernel(kernel, grid, block, args, 0, stream), name);
}

// NVDEC のタイル → 変換しながら SDR の補正（行ごと。decode_8bit.cu / decode_10bit.cu）
bool CUDA_ImageProcess::decode_rows_color(SplitSurf in, SplitSurf out, const WriteArea& area, const P010Tiles& tiles, int outW, int outH, const YuvCoef& c,
                                          bool rgba16, const procgpu::ColorArgs& color, cudaStream_t stream)
{
    WriteArea ar = area;
    P010Tiles t = tiles;
    YuvCoef cc = c;
    procgpu::ColorArgs ca = color;
    void* args[] = { &in, &out, &ar, &t, &outW, &outH, &cc, &ca };
    const void* k = rgba16 ? CHROMA_KERNEL_PICK(decode_rows_p010_to_rgba16_color, t.chroma) : CHROMA_KERNEL_PICK(decode_rows_nv12_to_rgba8_color, t.chroma);
    return launch_decode_rows(k, rgba16 ? "decode_rows_p010_to_rgba16_color_kernel" : "decode_rows_nv12_to_rgba8_color_kernel", args, t, stream);
}

bool CUDA_ImageProcess::encode_rows_rgba8_to_nv12(SplitTex in, const NV12Tiles& tiles,
                                                  int srcW, int srcH, cudaStream_t stream)
{
    NV12Tiles t = tiles;
    void* args[] = { &in, &t, &srcW, &srcH };
    return launch_encode_rows(CHROMA_KERNEL_PICK(encode_rows_rgba8_to_nv12, t.chroma), "encode_rows_rgba8_to_nv12", args, t, stream);
}

bool CUDA_ImageProcess::encode_rows_rgba16_to_nv12(SplitTex in, const NV12Tiles& tiles,
                                                   int srcW, int srcH, bool dither, cudaStream_t stream)
{
    NV12Tiles t = tiles;
    int d = dither ? 1 : 0;
    void* args[] = { &in, &t, &srcW, &srcH, &d };
    return launch_encode_rows(CHROMA_KERNEL_PICK(encode_rows_rgba16_to_nv12, t.chroma), "encode_rows_rgba16_to_nv12", args, t, stream);
}

bool CUDA_ImageProcess::encode_rows_rgba16_to_p010(SplitTex in, const NV12Tiles& tiles,
                                                   int srcW, int srcH, cudaStream_t stream)
{
    NV12Tiles t = tiles;
    void* args[] = { &in, &t, &srcW, &srcH };
    return launch_encode_rows(CHROMA_KERNEL_PICK(encode_rows_rgba16_to_p010, t.chroma), "encode_rows_rgba16_to_p010", args, t, stream);
}

bool CUDA_ImageProcess::encode_rows_rgba16f_to_p010(SplitTex in, const NV12Tiles& tiles,
                                                    int srcW, int srcH, int trc, cudaStream_t stream)
{
    NV12Tiles t = tiles;
    void* args[] = { &in, &t, &srcW, &srcH, &trc };
    return launch_encode_rows(CHROMA_KERNEL_PICK(encode_rows_rgba16f_to_p010, t.chroma), "encode_rows_rgba16f_to_p010", args, t, stream);
}

bool CUDA_ImageProcess::encode_rows_rgba16f_to_log_p010(SplitTex in, const NV12Tiles& tiles, int srcW, int srcH, const LogEncodeArgs& e, cudaStream_t stream)
{
    NV12Tiles t = tiles;
    LogEncodeArgs ee = e;
    void* args[] = { &in, &t, &srcW, &srcH, &ee };
    return launch_encode_rows(CHROMA_KERNEL_PICK(encode_rows_rgba16f_to_log_p010, t.chroma), "encode_rows_rgba16f_to_log_p010", args, t, stream);
}

// RGBA16 の画像 → RGBA8（画像保存用）
bool CUDA_ImageProcess::rgba16_to_rgba8_tex(SplitTex in, uint8_t* out, size_t pitch,
                                            int width, int height, bool dither, bool keepAlpha, cudaStream_t stream)
{
    int d = dither ? 1 : 0;
    int a = keepAlpha ? 1 : 0;
    void* args[] = { &in, &out, &pitch, &width, &height, &d, &a };

    dim3 block(32,32);
    dim3 grid((width+block.x-1)/block.x, (height+block.y-1)/block.y);

    cudaError_t err = cudaLaunchKernel((const void*)rgba16_to_rgba8_tex_kernel,
                                       grid, block, args, 0, stream);
    return launch_check(err, "rgba16_to_rgba8_tex_kernel");
}

// RGBA16 の画像 からヒストグラム（histogram_10bit.cu。1024 段）
bool CUDA_ImageProcess::calc_histgram_rgba16(HistData10* Histdata, SplitTex texObj, int width, int height, cudaStream_t stream)
{
    void* args[] = { &Histdata, &texObj, &width, &height };

    dim3 block(32, 8);
    dim3 grid = hist_grid((const void*)calc_histogram_rgba16_kernel, width, height, block);

    cudaError_t err = cudaLaunchKernel((void*)calc_histogram_rgba16_kernel, grid, block, args, 0, stream);
    return launch_check(err, "calc_histogram_rgba16_kernel");
}

bool CUDA_ImageProcess::calc_histgram_rgba16f(HistData10* Histdata, SplitTex texObj, int width, int height, float peak, const float* scenePeak,
                                              const HdrGradeArgs* grade, HdrLook look, cudaStream_t stream)
{
    int gradeOn = grade ? 1 : 0;
    HdrGradeArgs g = grade ? *grade : HdrGradeArgs{};
    void* args[] = { &Histdata, &texObj, &width, &height, &peak, &scenePeak, &gradeOn, &g, &look };
    dim3 block(32, 8);
    dim3 grid = hist_grid((const void*)calc_histogram_rgba16f_kernel, width, height, block);
    cudaError_t err = cudaLaunchKernel((const void*)calc_histogram_rgba16f_kernel, grid, block, args, 0, stream);
    return launch_check(err, "calc_histogram_rgba16f_kernel");
}

// 波形モニター（waveform.cu）。1 ブロック = 線の画像の 1 列。1 列の画素が多いので、ブロックは 1024 スレッド
bool CUDA_ImageProcess::waveform(const WaveArgs& a, bool rgba16, bool hdr, const HdrGradeArgs* grade, cudaStream_t stream)
{
    WaveArgs aa = a;
    const dim3 block(32, 32), grid(a.mode == WAVE_PARADE ? kWaveW / 3 : kWaveW);
    if (hdr) {
        int gradeOn = grade ? 1 : 0;
        HdrGradeArgs g = grade ? *grade : HdrGradeArgs{};
        void* args[] = { &aa, &gradeOn, &g };
        return launch_check(cudaLaunchKernel((const void*)waveform_rgba16f_kernel, grid, block, args, 0, stream), "waveform_rgba16f_kernel");
    }
    void* args[] = { &aa };
    const void* k = rgba16 ? (const void*)waveform_rgba16_kernel : (const void*)waveform_rgba8_kernel;
    return launch_check(cudaLaunchKernel(k, grid, block, args, 0, stream), rgba16 ? "waveform_rgba16_kernel" : "waveform_rgba8_kernel");
}

// 場面ごとの明るさ（hdr_peak.cu）
HdrPeakMap CUDA_ImageProcess::hdr_peak_map(int w, int h)
{
    HdrPeakMap m = hdrPeakMapFor(w, h);
    const size_t need = size_t(m.cols) * m.rows * sizeof(ushort4);   // 最大 32MB（16K で 16MB）
    if (need > peakMapBytes_) {
        if (peakMap_) CUDA_OK(cudaFree(peakMap_));   // 使っている仕事が終わるのを待ってから放す
        peakMap_ = nullptr;
        peakMapBytes_ = 0;
        if (!CUDA_OK(cudaMalloc(&peakMap_, need))) { peakMap_ = nullptr; return m; }
        peakMapBytes_ = need;
    }
    m.px = peakMap_;
    return m;
}

bool CUDA_ImageProcess::hdr_peak_measure(const HdrPeakSource& src, const HdrPeakStep& step, const HdrGradeArgs& grade, cudaStream_t stream)
{
    const size_t binBytes = size_t(kHdrPeakBins) * 2 * sizeof(unsigned int);
    if (!peakBins_) {
        if (!CUDA_OK(cudaMalloc(&peakBins_, binBytes))) { peakBins_ = nullptr; return false; }
        peakBinsDirty_ = true;
    }
    if (!peakState_) {
        if (!CUDA_OK(cudaMalloc(&peakState_, sizeof(HdrPeakState)))) { peakState_ = nullptr; return false; }
        if (!CUDA_OK(cudaMemsetAsync(peakState_, 0, sizeof(HdrPeakState), stream))) return false;
    }
    if (!peakHost_) {
        if (!CUDA_OK(cudaHostAlloc(reinterpret_cast<void**>(&peakHost_), sizeof(float), cudaHostAllocMapped))) { peakHost_ = nullptr; return false; }
        *peakHost_ = 0.0f;
        if (!CUDA_OK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&peakHostDev_), peakHost_, 0))) {
            cudaFreeHost(peakHost_);
            peakHost_ = nullptr;
            return false;
        }
    }
    // 段はカーネルが毎回 0 に戻す。最初と、途中で失敗した後だけここで 0 にする
    if (peakBinsDirty_ && !CUDA_OK(cudaMemsetAsync(peakBins_, 0, binBytes, stream))) return false;
    peakBinsDirty_ = true;
    HdrPeakSource s = src;
    HdrPeakStep   p = step;
    HdrGradeArgs  g = grade;
    const dim3 block(32, 8);
    const dim3 grid = hist_grid((const void*)hdr_peak_count_kernel, s.map.cols, s.map.rows, block);
    void* count[] = { &peakBins_, &s, &g };
    if (!launch_check(cudaLaunchKernel((const void*)hdr_peak_count_kernel, grid, block, count, 0, stream), "hdr_peak_count_kernel")) return false;
    void* settle[] = { &peakBins_, &peakState_, &peakHostDev_, &s.gradeOn, &p };
    if (!launch_check(cudaLaunchKernel((const void*)hdr_peak_settle_kernel, dim3(1), dim3(128), settle, 0, stream), "hdr_peak_settle_kernel"))
        return false;
    peakBinsDirty_ = false;
    return true;
}


// ##############################################################
// 処理パス（両方の経路。proc_filters.cu）。パスの並び・バッファは cuda_imageprocess_filters.cpp
// ##############################################################

// color / copy: 32×8 のブロックで 1 画素ずつ
static dim3 proc_pixel_grid(int w, int h) { return dim3((w + 31) / 32, (h + 7) / 8); }
// convolve / sobel: kTileBX×kTileBY スレッドで kTileBX×（kTileBY×kTileRows）画素
static dim3 proc_tile_grid(int w, int h)
{
    using namespace procgpu;
    return dim3((w + kTileBX - 1) / kTileBX, (h + kTileBY * kTileRows - 1) / (kTileBY * kTileRows));
}

bool CUDA_ImageProcess::proc_color(const procgpu::Image& src, const procgpu::Image& dst, int w, int h, bool rgba16,
                                   const procgpu::ColorArgs& a, cudaStream_t stream)
{
    procgpu::Image in = src, out = dst;
    procgpu::ColorArgs ca = a;
    void* args[] = { &in, &out, &w, &h, &ca };
    const void* k = rgba16 ? (const void*)proc_color_rgba16_kernel : (const void*)proc_color_rgba8_kernel;
    return launch_check(cudaLaunchKernel(k, proc_pixel_grid(w, h), dim3(32, 8), args, 0, stream), "proc_color");
}

bool CUDA_ImageProcess::proc_convolve(const procgpu::Image& src, const procgpu::Image& dst, int w, int h, bool rgba16,
                                      const procgpu::ConvArgs& a, const procgpu::ColorArgs* pre, cudaStream_t stream)
{
    static const void* const k8[4]  = { (const void*)proc_convolve_r1_rgba8_kernel,  (const void*)proc_convolve_r2_rgba8_kernel,
                                        (const void*)proc_convolve_r3_rgba8_kernel,  (const void*)proc_convolve_r4_rgba8_kernel };
    static const void* const k16[4] = { (const void*)proc_convolve_r1_rgba16_kernel, (const void*)proc_convolve_r2_rgba16_kernel,
                                        (const void*)proc_convolve_r3_rgba16_kernel, (const void*)proc_convolve_r4_rgba16_kernel };
    if (a.radius < 1 || a.radius > 4) {   // 係数は 3×3〜9×9（proc_into が 1〜4 に収める）
        qWarning() << "[CUDA] proc_convolve: radius out of range:" << a.radius;
        return false;
    }
    procgpu::Image in = src, out = dst;
    procgpu::ConvArgs ca = a;
    int usePre = pre ? 1 : 0;
    procgpu::ColorArgs p = pre ? *pre : procgpu::ColorArgs{};
    void* args[] = { &in, &out, &w, &h, &ca, &usePre, &p };
    const void* k = (rgba16 ? k16 : k8)[a.radius - 1];
    return launch_check(cudaLaunchKernel(k, proc_tile_grid(w, h), dim3(procgpu::kTileBX, procgpu::kTileBY), args, 0, stream),
                        "proc_convolve");
}

bool CUDA_ImageProcess::proc_sobel(const procgpu::Image& src, const procgpu::Image& dst, int w, int h, bool rgba16,
                                   const procgpu::SobelArgs& a, const procgpu::ColorArgs* pre, cudaStream_t stream)
{
    procgpu::Image in = src, out = dst;
    procgpu::SobelArgs sa = a;
    int usePre = pre ? 1 : 0;
    procgpu::ColorArgs p = pre ? *pre : procgpu::ColorArgs{};
    void* args[] = { &in, &out, &w, &h, &sa, &usePre, &p };
    const void* k = rgba16 ? (const void*)proc_sobel_rgba16_kernel : (const void*)proc_sobel_rgba8_kernel;
    return launch_check(cudaLaunchKernel(k, proc_tile_grid(w, h), dim3(procgpu::kTileBX, procgpu::kTileBY), args, 0, stream),
                        "proc_sobel");
}

// HDR 素材（RGBA16F）。conv / sobel のどちらか一方
bool CUDA_ImageProcess::proc_filter_hdr(const procgpu::Image& src, const procgpu::Image& dst, int w, int h, const procgpu::ConvArgs* conv,
                                        const procgpu::SobelArgs* sobel, const procgpu::HdrFilterArgs& hdr, cudaStream_t stream)
{
    static const void* const kc[4] = { (const void*)proc_convolve_r1_rgba16f_kernel, (const void*)proc_convolve_r2_rgba16f_kernel,
                                       (const void*)proc_convolve_r3_rgba16f_kernel, (const void*)proc_convolve_r4_rgba16f_kernel };
    if (conv && (conv->radius < 1 || conv->radius > 4)) return false;   // proc_into が 1〜4 に収める
    procgpu::Image in = src, out = dst;
    procgpu::ConvArgs  ca = conv ? *conv : procgpu::ConvArgs{};
    procgpu::SobelArgs sa = sobel ? *sobel : procgpu::SobelArgs{};
    procgpu::HdrFilterArgs ha = hdr;
    void* args[] = { &in, &out, &w, &h, conv ? (void*)&ca : (void*)&sa, &ha };
    const void* k = conv ? kc[conv->radius - 1] : (const void*)proc_sobel_rgba16f_kernel;
    return launch_check(cudaLaunchKernel(k, proc_tile_grid(w, h), dim3(procgpu::kTileBX, procgpu::kTileBY), args, 0, stream),
                        conv ? "proc_convolve_rgba16f" : "proc_sobel_rgba16f");
}

bool CUDA_ImageProcess::proc_copy(const procgpu::Image& src, const procgpu::Image& dst, int w, int h, bool rgba16,
                                  cudaStream_t stream)
{
    procgpu::Image in = src, out = dst;
    void* args[] = { &in, &out, &w, &h };
    const void* k = rgba16 ? (const void*)proc_copy_rgba16_kernel : (const void*)proc_copy_rgba8_kernel;
    return launch_check(cudaLaunchKernel(k, proc_pixel_grid(w, h), dim3(32, 8), args, 0, stream), "proc_copy");
}

bool CUDA_ImageProcess::hdr_grade_args(const ProcParams& p, HdrGradeArgs& out, cudaStream_t stream)
{
    if (!proc_upload_curve(p, stream)) return false;
    out = p.hdrGrade();
    out.curve = procCurve_;   // デバイスの表（p のものはホスト）
    proc_upload_gain(out, stream);
    return true;
}

bool CUDA_ImageProcess::proc_color_hdr(SplitTex in, SplitSurf out, int w, int h, const ProcParams& p, cudaStream_t stream)
{
    HdrGradeArgs a;
    if (!hdr_grade_args(p, a, stream)) return false;
    void* args[] = { &in, &out, &w, &h, &a };
    return launch_check(cudaLaunchKernel((const void*)proc_color_rgba16f_kernel, proc_pixel_grid(w, h), dim3(32, 8), args, 0, stream),
                        "proc_color_rgba16f_kernel");
}

// 表示用の縮小と表示ツール（出力 1 画素 1 スレッド）
bool CUDA_ImageProcess::display_shrink(const dispgpu::ViewArgs& a, void* dst, bool rgba16, bool hdr, cudaStream_t stream)
{
    dispgpu::ViewArgs arg = a;
    void* args[] = { &arg, &dst };
    const void* k = hdr ? (const void*)display_shrink_rgba16f_kernel
                  : rgba16 ? (const void*)display_shrink_rgba16_kernel : (const void*)display_shrink_rgba8_kernel;
    return launch_check(cudaLaunchKernel(k, proc_pixel_grid(a.small.w, a.small.h), dim3(32, 8), args, 0, stream), "display_shrink");
}

static bool launch_view(const void* k, const dispgpu::ViewArgs& a, const char* name, cudaStream_t stream)
{
    if (a.outW <= 0 || a.outH <= 0) return true;
    dispgpu::ViewArgs arg = a;
    void* args[] = { &arg };
    const dim3 block(dispgpu::kViewBX, dispgpu::kViewBY);
    const dim3 grid((a.outW + block.x - 1) / block.x, (a.outH + block.y - 1) / block.y);
    return launch_check(cudaLaunchKernel(k, grid, block, args, 0, stream), name);
}

bool CUDA_ImageProcess::display_view_hmd(const dispgpu::ViewArgs& a, bool rgba16, bool hdr, cudaStream_t stream)
{
    return launch_view(hdr ? (const void*)display_view_hmd_rgba16f_kernel
                       : rgba16 ? (const void*)display_view_hmd_rgba16_kernel : (const void*)display_view_hmd_rgba8_kernel, a, "display_view_hmd", stream);
}

bool CUDA_ImageProcess::hmd_shrink(const SplitTex& src, cudaSurfaceObject_t out, int w, int h, int k, bool hdr, cudaStream_t stream)
{
    SplitTex s = src;
    void* args[] = { &s, &out, &w, &h, &k };
    const dim3 block(dispgpu::kViewBX, dispgpu::kViewBY);
    const dim3 grid((w + block.x - 1) / block.x, (h + block.y - 1) / block.y);
    return launch_check(cudaLaunchKernel(hdr ? (const void*)hmd_shrink_hdr_kernel : (const void*)hmd_shrink_sdr_kernel, grid, block, args, 0, stream), "hmd_shrink");
}

bool CUDA_ImageProcess::display_view(const dispgpu::ViewArgs& a, bool rgba16, bool hdr, cudaStream_t stream)
{
    const void* k = a.vr.on ? (hdr ? (const void*)display_view_vr_rgba16f_kernel
                             : rgba16 ? (const void*)display_view_vr_rgba16_kernel : (const void*)display_view_vr_rgba8_kernel)
                  : hdr ? (const void*)display_view_rgba16f_kernel
                  : rgba16 ? (const void*)display_view_rgba16_kernel : (const void*)display_view_rgba8_kernel;
    return launch_view(k, a, "display_view", stream);
}

bool CUDA_ImageProcess::display_view_pack(cudaSurfaceObject_t src, uint8_t* dst, size_t pitch, int width, int height, bool is16, cudaStream_t stream)
{
    int wide = is16 ? 1 : 0;
    void* args[] = { &src, &dst, &pitch, &width, &height, &wide };
    dim3 block(32, 8);
    return launch_check(cudaLaunchKernel((const void*)display_view_pack_kernel, plane_grid(width, height, block), block, args, 0, stream),
                        "display_view_pack_kernel");
}

