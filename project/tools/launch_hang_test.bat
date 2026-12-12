@echo off
rem ==========================================================================
rem  launch_hang_test.bat
rem  Starts cuda_interop.exe many times (RENDER_DEBUG=1) and counts how often
rem  it freezes right after start. Details: launch_hang_test.ps1
rem
rem  Usage:
rem      launch_hang_test.bat [runs] [Qt bin folder]
rem      launch_hang_test.bat 30 C:\Qt\6.10.3\msvc2022_64\bin
rem  The Qt bin folder is needed only if the exe cannot find the Qt DLLs
rem  (windeployqt not run). Qt Creator adds it to PATH when it starts the app.
rem ==========================================================================
setlocal
set "RUNS=%~1"
if "%RUNS%"=="" set "RUNS=30"
if "%~2"=="" (
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0launch_hang_test.ps1" -Runs %RUNS%
) else (
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0launch_hang_test.ps1" -Runs %RUNS% -QtBin "%~2"
)
pause
