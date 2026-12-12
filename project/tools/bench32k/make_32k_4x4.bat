@echo off
rem Make a 32K (30720x17280) test file with 16 tiles (4x4, 7680x4320 each) from the 16K 8-tile file.
rem Usage: make_32k_4x4.bat <16K 8-tile mp4> [seconds]
rem Needs ffmpeg (with hevc_nvenc) in PATH. Each 32K tile is a 2x upscale of the matching 16K region.
setlocal
set SRC=%~1
set SEC=%~2
if "%SRC%"=="" (echo usage: make_32k_4x4.bat input.mp4 [seconds] & exit /b 1)
if "%SEC%"=="" set SEC=10
ffmpeg -y -t %SEC% -i "%SRC%" -filter_complex "[0:v:0]split=2[s0a][s0b];[s0a]crop=3840:2160:0:0,scale=7680:4320:flags=lanczos[t0];[s0b]crop=3840:2160:0:2160,scale=7680:4320:flags=lanczos[t4];[0:v:1]split=2[s1a][s1b];[s1a]crop=3840:2160:0:0,scale=7680:4320:flags=lanczos[t1];[s1b]crop=3840:2160:0:2160,scale=7680:4320:flags=lanczos[t5];[0:v:2]split=2[s2a][s2b];[s2a]crop=3840:2160:0:0,scale=7680:4320:flags=lanczos[t2];[s2b]crop=3840:2160:0:2160,scale=7680:4320:flags=lanczos[t6];[0:v:3]split=2[s3a][s3b];[s3a]crop=3840:2160:0:0,scale=7680:4320:flags=lanczos[t3];[s3b]crop=3840:2160:0:2160,scale=7680:4320:flags=lanczos[t7];[0:v:4]split=2[s4a][s4b];[s4a]crop=3840:2160:0:0,scale=7680:4320:flags=lanczos[t8];[s4b]crop=3840:2160:0:2160,scale=7680:4320:flags=lanczos[t12];[0:v:5]split=2[s5a][s5b];[s5a]crop=3840:2160:0:0,scale=7680:4320:flags=lanczos[t9];[s5b]crop=3840:2160:0:2160,scale=7680:4320:flags=lanczos[t13];[0:v:6]split=2[s6a][s6b];[s6a]crop=3840:2160:0:0,scale=7680:4320:flags=lanczos[t10];[s6b]crop=3840:2160:0:2160,scale=7680:4320:flags=lanczos[t14];[0:v:7]split=2[s7a][s7b];[s7a]crop=3840:2160:0:0,scale=7680:4320:flags=lanczos[t11];[s7b]crop=3840:2160:0:2160,scale=7680:4320:flags=lanczos[t15]" -map [t0] -map [t1] -map [t2] -map [t3] -map [t4] -map [t5] -map [t6] -map [t7] -map [t8] -map [t9] -map [t10] -map [t11] -map [t12] -map [t13] -map [t14] -map [t15] -an -c:v hevc_nvenc -preset p4 -rc vbr -cq 24 -b:v 0 -g 60 "32K60p_4x4tile.mp4"
endlocal
