@echo off
rem 8K JPEG sequences (4:2:0, 4:4:4, progressive). About 0.5 GB.
rem   Usage: make_jpg.bat [width height [frames]]   or   make_jpg.bat [frames]      ex: make_jpg.bat 3840 2160 48
rem   Options: --only name,...  --force  --list     (see README.md)
call "%~dp0_run.bat" jpg %*
exit /b %errorlevel%
