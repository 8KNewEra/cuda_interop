@echo off
rem 16 short videos for the CPU decoding pixel formats (ProRes, DNxHR, FFV1, 4:2:2 / 4:4:4, Bayer, ...). About 0.2 GB. No NVENC needed.
rem   Output: video\cpu_pixfmt      What to check: ..\pixfmt\README.md
rem   Options: --force  --list
call "%~dp0_run.bat" video --only cpu_pixfmt %*
exit /b %errorlevel%
