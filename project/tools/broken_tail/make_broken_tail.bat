@echo off
rem The files are made by ..\test_data\make_broken_tail.bat (output: ..\test_data\video). This is a shortcut to it.
rem To break other files by hand: python make_broken_tail.py in.mp4 out.mp4 [frames] [--start N] [--stream K]   (see README.md)
call "%~dp0..\test_data\make_broken_tail.bat" %*
exit /b %errorlevel%
