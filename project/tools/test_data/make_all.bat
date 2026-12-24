@echo off
rem Everything. About 73 GB. Use --frames N for fewer frames per sequence.
rem   Usage: make_all.bat [width height [frames]]   or   make_all.bat [frames]      ex: make_all.bat 3840 2160 48
rem   Options: --only name,...  --force  --list     (see README.md)
call "%~dp0_run.bat" all %*
exit /b %errorlevel%
