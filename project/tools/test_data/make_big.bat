@echo off
rem Single images of 30720x17280 and 32768x32768 in each format. About 17 GB.
rem   Options: --only name,...  --force  --list     (see README.md)
call "%~dp0_run.bat" big %*
exit /b %errorlevel%
