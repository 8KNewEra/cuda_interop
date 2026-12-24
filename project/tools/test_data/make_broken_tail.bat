@echo off
rem Videos whose tail (or all frames, or the middle of one tile) is broken inside an intact container. About 0.2 GB.
rem   Output: video\broken_tail, video\broken_tail_more      What to check: ..\broken_tail\README.md
rem   Options: --force  --list
call "%~dp0_run.bat" video --only broken_tail,broken_tail_more %*
exit /b %errorlevel%
