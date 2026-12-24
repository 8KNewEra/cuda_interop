@echo off
rem Videos: CPU pixel formats, NVDEC codecs, tiled 8K/16K, broken tails. About 1 GB in total. Needs an NVIDIA GPU (NVENC).
rem   Options: --only name,...  --force  --list     (see README.md)
call "%~dp0_run.bat" video %*
exit /b %errorlevel%
