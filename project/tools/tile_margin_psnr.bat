@echo off
rem ==========================================================================
rem  tile_margin_psnr.bat
rem  Runs tile_margin_psnr.ps1 (PSNR / SSIM of a tiled video against a reference,
rem  for the whole frame and around the tile seams). See docs/ENCODE_CORE.md 4.3.
rem  PowerShell scripts are blocked by default, so this starts it with
rem  -ExecutionPolicy Bypass for this run only (no system setting is changed).
rem
rem  Usage:
rem      tile_margin_psnr.bat -Ref ref.mp4 -Test out_m16.mp4 -Frames 300
rem  (tile layout and margin are read from the test video; -Cols / -Rows / -Margin override them)
rem ==========================================================================
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tile_margin_psnr.ps1" %*
pause
