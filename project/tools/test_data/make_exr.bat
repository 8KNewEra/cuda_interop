@echo off
rem 8K EXR sequences (none / ZIP / ZIPS / PIZ / DWAA / DWAB). About 9 GB. Takes a while.
rem   Usage: make_exr.bat [width height [frames]]   or   make_exr.bat [frames]      ex: make_exr.bat 3840 2160 48
rem   Options: --only name,...  --force  --list     (see README.md)
call "%~dp0_run.bat" exr %*
exit /b %errorlevel%
