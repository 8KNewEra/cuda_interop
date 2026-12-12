@echo off
rem Make a seam test file with 16 tiles (4x4). Default: 32K (30720x17280, tiles 7680x4320).
rem Usage: make_32k_seam_test.bat [8|10] [seconds] [tileW tileH]
rem   8 (default): yuv420p / HEVC Main, 10: yuv420p10le / HEVC Main10. seconds: default 2 (60 fps).
rem   tileW tileH: default 7680 4320. The largest the app opens is 8192 8192 (32768x32768):
rem       make_32k_seam_test.bat 8 2 8192 8192
rem       make_32k_seam_test.bat 10 2 8192 8192
rem Output: <W>x<H>_seam_test_<bits>bit.mp4 (W = 4 * tileW, H = 4 * tileH)
rem Needs ffmpeg (with hevc_nvenc) in PATH. Tiles are encoded losslessly so 1 px patterns survive.
rem The pattern is a function of the whole-image coordinate, so it must be continuous across
rem the tile seams (every tileW / tileH) and the plane seams of the full-size store (x=W/2, y=H/2):
rem   - background: R grows to the right, G grows downward
rem   - 1 px checkerboard in the 800x800 square at the center (phase must not jump at x=15360 / y=8640)
rem   - zone plate (circle r=2500 around the center): frequency rises toward the edge (checks downscale)
rem   - thin diagonal lines over the whole image (white: x-y, black: x+2y) crossing every seam
setlocal
set BITS=%~1
set SEC=%~2
if "%BITS%"=="" set BITS=8
if "%SEC%"=="" set SEC=2
set TW=%~3
set TH=%~4
if "%TW%"=="" set TW=7680
if "%TH%"=="" set TH=4320
set /a W=%TW%*4
set /a H=%TH%*4
set /a CX=%W%/2
set /a CY=%H%/2
set /a FRAMES=%SEC%*60
set /a LOOPN=%FRAMES%-1
if "%BITS%"=="10" (set PIX=yuv420p10le& set PROF=main10) else (set PIX=yuv420p& set PROF=main)
set OUT=%W%x%H%_seam_test_%BITS%bit.mp4

for /L %%i in (0,1,15) do call :tile %%i || exit /b 1

set INPUTS=
set MAPS=
setlocal enabledelayedexpansion
for /L %%i in (0,1,15) do (
  set INPUTS=!INPUTS! -i seam_tile%%i.mp4
  set MAPS=!MAPS! -map %%i:v
)
ffmpeg -y !INPUTS! !MAPS! -c copy "%OUT%"
if errorlevel 1 exit /b 1
endlocal
for /L %%i in (0,1,15) do del seam_tile%%i.mp4
echo done: %OUT%
endlocal
exit /b 0

:tile
set /a OX=(%1 %% 4)*%TW%
set /a OY=(%1 / 4)*%TH%
echo tile %1 (x=%OX% y=%OY%)
set P=st(0,X+%OX%);st(1,Y+%OY%);st(7,ld(0)-%CX%);st(8,ld(1)-%CY%);st(2,ld(7)*ld(7)+ld(8)*ld(8))
set S=if(lt(abs(ld(7)),400)*lt(abs(ld(8)),400),255*mod(ld(0)+ld(1),2),if(lt(mod(ld(0)-ld(1)+100000,509),2),255,if(lt(mod(ld(0)+2*ld(1),997),2),0,if(lt(ld(2),6250000),128+127*cos(0.0005*ld(2))
ffmpeg -y -f lavfi -i "color=c=black:s=%TW%x%TH%:r=60,format=gbrp,trim=end_frame=1,geq=r='%P%;%S%,40+150*ld(0)/%W%))))':g='%P%;%S%,40+150*ld(1)/%H%))))':b='%P%;%S%,90))))',loop=loop=%LOOPN%:size=1:start=0,format=%PIX%" -frames:v %FRAMES% -c:v hevc_nvenc -preset p7 -tune lossless -profile:v %PROF% -g 60 seam_tile%1.mp4
if errorlevel 1 (echo failed: tile %1 & exit /b 1)
exit /b 0
