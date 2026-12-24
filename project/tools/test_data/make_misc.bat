@echo off
rem Small files for checking how things open (numbering, alpha, EXR layers, palette PNG, ...). Under 0.1 GB. Start with this one.
rem   Options: --only name,...  --force  --list     (see README.md)
call "%~dp0_run.bat" misc %*
exit /b %errorlevel%
