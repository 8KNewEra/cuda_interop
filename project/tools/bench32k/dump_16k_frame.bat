@echo off
rem Dump one frame of a 16K 8-tile file (4x2 tiles of 3840x4320) as raw NV12: frame\tile0.nv12 .. tile7.nv12
rem Used by "bench32k store <gpu> <runs> file frame" (real content, because GPU memory compression depends on content).
rem Usage: dump_16k_frame.bat <16K 8-tile mp4> [seconds into the file]
setlocal
set "SRC=%~1"
set "SEC=%~2"
if "%SRC%"=="" goto usage
if "%SEC%"=="" set "SEC=30"
if not exist frame mkdir frame
for /l %%i in (0,1,7) do ffmpeg -y -v error -ss %SEC% -i "%SRC%" -map 0:v:%%i -frames:v 1 -pix_fmt nv12 -f rawvideo "frame\tile%%i.nv12"
dir frame
endlocal
exit /b 0
:usage
echo usage: dump_16k_frame.bat input.mp4 [seconds]
endlocal
exit /b 1
