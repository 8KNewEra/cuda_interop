@echo off
rem ==========================================================================
rem  capture_present_clock.bat
rem  Records PresentMon (present mode per frame) and nvidia-smi (clocks per GPU)
rem  at the same time, with wall-clock timestamps, so the moment the clock drops
rem  can be matched with the present mode.
rem
rem  Usage (run as Administrator; PresentMon needs it):
rem      capture_present_clock.bat [seconds]      default 90
rem  While it runs, type a word and press Enter to write a time mark
rem  (e.g. "drop", "a", "b", "c"). Type q and Enter to stop early.
rem
rem  Output: a new folder next to this bat:
rem      pm.csv     PresentMon (--date_time: date and time of each present)
rem      smi.csv    nvidia-smi every 500 ms
rem      marks.txt  your marks with the time
rem ==========================================================================
setlocal EnableDelayedExpansion

rem ---- edit these two if needed ----
set "PRESENTMON=PresentMon-2.6.0-x64.exe"
set "TARGET_EXE=cuda_interop.exe"

set "SECS=%~1"
if "%SECS%"=="" set "SECS=90"

set "STAMP=%DATE:~0,4%%DATE:~5,2%%DATE:~8,2%_%TIME:~0,2%%TIME:~3,2%%TIME:~6,2%"
set "STAMP=%STAMP: =0%"
set "OUT=%~dp0capture_%STAMP%"
mkdir "%OUT%"
echo Output folder: %OUT%
echo Target: %TARGET_EXE%   Duration: %SECS% s

rem ---- nvidia-smi: every 500 ms ----
start "smi" /b nvidia-smi --query-gpu=timestamp,index,pstate,clocks.gr,clocks.video,clocks.mem,utilization.gpu,utilization.decoder,clocks_event_reasons.active --format=csv -lms 500 -f "%OUT%\smi.csv"

rem ---- PresentMon: stops by itself after SECS ----
start "pm" /b "%PRESENTMON%" --process_name %TARGET_EXE% --output_file "%OUT%\pm.csv" --date_time --timed %SECS% --terminate_after_timed --no_console_stats

echo %DATE% %TIME% start> "%OUT%\marks.txt"
echo.
echo Recording. Type a mark and press Enter (q = stop).

:markloop
set "M="
set /p "M=mark> "
if /i "!M!"=="q" goto stop
if not "!M!"=="" (
    echo %DATE% !TIME! !M!>> "%OUT%\marks.txt"
    echo   marked at !TIME!: !M!
)
rem stop when PresentMon has finished
for %%P in ("%PRESENTMON%") do set "PMNAME=%%~nxP"
tasklist /fi "imagename eq !PMNAME!" | find /i "!PMNAME!" >nul || goto stop
goto markloop

:stop
echo %DATE% %TIME% stop>> "%OUT%\marks.txt"
for %%P in ("%PRESENTMON%") do set "PMNAME=%%~nxP"
taskkill /im "!PMNAME!" >nul 2>&1
rem nvidia-smi: stops every running nvidia-smi
taskkill /im nvidia-smi.exe /f >nul 2>&1
echo.
echo Done. Files are in %OUT%
endlocal
