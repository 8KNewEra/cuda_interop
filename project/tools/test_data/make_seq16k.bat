@echo off
rem 16K (16384x12288) PNG sequences, RGBA and RGB. About 1.1 GB.
rem   Usage: make_seq16k.bat [frames]
rem   Options: --only name,...  --force  --list     (see README.md)
call "%~dp0_run.bat" seq16k %*
exit /b %errorlevel%
