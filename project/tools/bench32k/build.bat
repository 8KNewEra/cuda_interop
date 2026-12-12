@echo off
rem Build bench32k. Run from any command prompt in this folder.
rem CUDA 13.0 supports host compilers VS 2019-2022 only, so this script finds VS 2022 (same as the Qt Creator kit)
rem with vswhere and sets up its x64 environment. Uses the CUDA 13.0 bundled in 3rdparty (falls back to nvcc in PATH).
rem Note: paths contain "(x86)", so no expanded path is used inside ( ) blocks (the ")" would end the block).
setlocal
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" goto no_vswhere
set "VS2022="
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -products * -version [17.0^,18.0^) -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VS2022=%%i"
if not defined VS2022 goto no_vs2022
echo Using %VS2022%
rem If this prompt was already set up for another VS (e.g. a newer "Native Tools" prompt), clear that environment first:
rem vcvars64 of VS 2022 does not overwrite it (VCToolsInstallDir / INCLUDE stayed at the newer VS).
if defined __VSCMD_PREINIT_PATH set "PATH=%__VSCMD_PREINIT_PATH%"
for %%v in (VSCMD_VER VSCMD_ARG_HOST_ARCH VSCMD_ARG_TGT_ARCH VSCMD_ARG_app_plat VSINSTALLDIR VCINSTALLDIR VCIDEInstallDir VCToolsInstallDir VCToolsRedistDir VCToolsVersion VisualStudioVersion DevEnvDir INCLUDE LIB LIBPATH EXTERNAL_INCLUDE WindowsSdkDir WindowsSDKVersion WindowsSDKLibVersion UniversalCRTSdkDir UCRTVersion __VSCMD_PREINIT_PATH) do set "%%v="
call "%VS2022%\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 goto fail
rem Pass the VS 2022 cl.exe to nvcc explicitly (a newer VS already in PATH must not be picked up)
set "CCBIN=%VCToolsInstallDir%bin\Hostx64\x64"
if not exist "%CCBIN%\cl.exe" goto no_cl
echo cl.exe: %CCBIN%
echo "%CCBIN%" | findstr /i /c:"%VS2022%" >nul
if errorlevel 1 goto wrong_cl
set "NVCC=..\..\3rdparty\NVIDIAGPUComputingToolkit\CUDA\v13.0\bin\nvcc.exe"
if not exist "%NVCC%" set "NVCC=nvcc"
set "NVCOMP=..\..\3rdparty\nvcomp"
"%NVCC%" -ccbin "%CCBIN%" -O3 -std=c++17 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120 -Xcompiler "/utf-8 /EHsc" -I"%NVCOMP%\include" bench32k.cu bench_xfer.cu -o bench32k.exe -L"%NVCOMP%\lib" nvcomp.lib cuda.lib d3d11.lib dxgi.lib
if errorlevel 1 goto fail
rem nvCOMP DLL next to the exe (same one the app deploys)
copy /y "%NVCOMP%\bin\nvcomp64_6.dll" . >nul
echo Built bench32k.exe
endlocal
exit /b 0

:no_vswhere
echo vswhere.exe not found: %VSWHERE%
goto fail
:no_vs2022
echo Visual Studio 2022 C++ tools not found
goto fail
:no_cl
echo cl.exe not found in %CCBIN%
goto fail
:wrong_cl
echo cl.exe is not the one in %VS2022%. Run build.bat from a plain cmd.exe (not a Developer / Native Tools prompt).
:fail
endlocal
exit /b 1
