@echo off
rem 8K TIFF sequences (raw / LZW / Deflate / PackBits, strips / tiles, 8/16-bit, float). About 26 GB.
rem   Usage: make_tiff.bat [width height [frames]]   or   make_tiff.bat [frames]      ex: make_tiff.bat 3840 2160 48
rem   Options: --only name,...  --force  --list     (see README.md)
call "%~dp0_run.bat" tiff %*
exit /b %errorlevel%
