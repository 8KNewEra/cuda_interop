@echo off
rem 8K DPX sequences (8/10/12/16-bit). About 15 GB.
rem   Usage: make_dpx.bat [width height [frames]]   or   make_dpx.bat [frames]      ex: make_dpx.bat 3840 2160 48
rem   Options: --only name,...  --force  --list     (see README.md)
call "%~dp0_run.bat" dpx %*
exit /b %errorlevel%
