@echo off
rem Run make_data.py with its own Python environment (.venv next to this file, made on the first run).
rem   Usage: _run.bat <group> [width height [frames] | frames] [--only name,...] [--force] [--list]     (see README.md)
rem   Needs: Python 3.11 or later (python.org) and FFmpeg (..\..\3rdparty\ffmpeg\bin, or set FFMPEG=C:\path\ffmpeg.exe).
rem   Set NOPAUSE=1 to return without waiting for a key.
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if exist "%PY%" goto packages

set "BASE="
call :try 3.13
call :try 3.12
call :try 3.14
call :try 3.11
if not defined BASE python -c "import sys; sys.exit(sys.version_info < (3, 11))" >nul 2>nul && set "BASE=python"
if not defined BASE (
  echo Python 3.11 or later was not found. Install it from https://www.python.org/downloads/ and run this again.
  set RC=1
  goto end
)
echo Making the Python environment (.venv) with %BASE% ...
%BASE% -m venv .venv
if errorlevel 1 (set RC=1& goto end)

:packages
"%PY%" -c "import numpy, OpenEXR, tifffile, imagecodecs, PIL" >nul 2>nul
if not errorlevel 1 goto run
echo Installing packages (first run only) ...
"%PY%" -m pip install --disable-pip-version-check -q -r requirements.txt
if errorlevel 1 (
  echo Could not install the packages. Check the internet connection and run this again.
  set RC=1
  goto end
)

:run
"%PY%" make_data.py %*
set RC=%errorlevel%

:end
if not defined NOPAUSE pause
endlocal & exit /b %RC%

:try
if defined BASE goto :eof
py -%1 -c "" >nul 2>nul
if not errorlevel 1 set "BASE=py -%1"
goto :eof
