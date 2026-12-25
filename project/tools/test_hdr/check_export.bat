@echo off
chcp 65001 >nul
setlocal
set "PYTHONUTF8=1"
set "PY=%~dp0..\test_data\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
if "%~1"=="" (
  echo Drop saved PNG files onto this bat.
) else (
  "%PY%" "%~dp0check_export.py" %*
)
pause
