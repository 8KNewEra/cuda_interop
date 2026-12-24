@echo off
rem 8K PNG sequences (8/16-bit, clean and noisy). About 2.6 GB.
rem   Usage: make_png.bat [width height [frames]]   or   make_png.bat [frames]      ex: make_png.bat 3840 2160 48
rem   Options: --only name,...  --force  --list     (see README.md)
call "%~dp0_run.bat" png %*
exit /b %errorlevel%
