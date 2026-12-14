# Compare a tiled video (optionally with tile margins) against a reference video.
# Prints PSNR / SSIM for the whole frame and for bands around the tile seams.
# See docs/ENCODE_CORE.md 4.3. ASCII only.
#
# Usage (PowerShell):
#   .\tools\tile_margin_psnr.ps1 -Ref ref.mp4 -Test out_m16.mp4 -Frames 300
#   -Ref       reference video (the video that was played when saving). A tiled file (several video streams, no margin)
#              is stitched; its layout comes from the number of streams.
#   -Test      video to check. The tile layout comes from the number of video streams (1/2/4/8/16 = 1x1/2x1/2x2/4x2/4x4)
#              and the margin from the comment tag cmv-tile-margin= (no tag = 0). -Cols / -Rows / -Margin override them.
#   -Band      half width of the seam band in pixels (default 32: the band is 64 pixels wide, centered on each seam).
#   -Frames    number of frames to compare (from the start of the test video).
#   -RefStart  frame number in the reference where the test video starts (when the saved range did not start at 0).
#   -Snap      frame number to save as PNG (reference, test, and 4x difference, scaled to 1920 wide) instead of measuring.
#              Use it to check that the two videos show the same picture (alignment, tile order).
#   Frames are matched by their order, not by timestamps (the two files use different time bases).
#   -Ffmpeg    path to ffmpeg.exe (default: tools\bench32k\ffmpeg.exe next to this script).

param(
    [Parameter(Mandatory = $true)][string]$Ref,
    [Parameter(Mandatory = $true)][string]$Test,
    [int]$Cols = 0,
    [int]$Rows = 0,
    [int]$Margin = -1,
    [int]$RefCols = 0,
    [int]$RefRows = 0,
    [int]$Band = 32,
    [int]$Frames = 300,
    [int]$RefStart = 0,
    [int]$Snap = -1,
    [string]$Ffmpeg = ""
)

$ErrorActionPreference = "Stop"
if ($Ffmpeg -eq "") { $Ffmpeg = Join-Path $PSScriptRoot "bench32k\ffmpeg.exe" }
if (-not (Test-Path $Ffmpeg)) { throw "ffmpeg not found: $Ffmpeg" }
$ffprobe = Join-Path (Split-Path $Ffmpeg) "ffprobe.exe"
if (-not (Test-Path $ffprobe)) { throw "ffprobe not found: $ffprobe" }

# Size of the first video stream (encoded tile size)
function Get-StreamSize([string]$path) {
    $s = & $ffprobe -v error -select_streams v:0 -show_entries stream=width,height -of csv=p=0 $path
    $p = $s.Trim().Split(",")
    return @([int]$p[0], [int]$p[1])
}

# Where the inner part starts inside an encoded tile (same as cuda_kernels/tile_layout.h tileInnerOffset)
function Inner-Offset([int]$idx, [int]$n, [int]$m) {
    if ($n -le 1 -or $m -le 0) { return 0 }
    if ($idx -eq 0) { return 0 }
    if ($idx -eq $n - 1) { return 2 * $m }
    return $m
}

# Filter that crops each tile of input $in to its inner part and stacks them into one frame labeled $out
#   $skip: frames to drop from the start. Every tile is renumbered by frame order (setpts=N) so that the reference and
#   the test match frame by frame even though their time bases differ.
function Stitch-Filter([int]$in, [int]$cols, [int]$rows, [int]$margin, [int]$encW, [int]$encH, [string]$out, [int]$skip) {
    $mx = 0; if ($cols -gt 1) { $mx = $margin }
    $my = 0; if ($rows -gt 1) { $my = $margin }
    $iw = $encW - 2 * $mx
    $ih = $encH - 2 * $my
    $n = $cols * $rows
    $parts = @()
    $labels = ""
    $layout = @()
    for ($q = 0; $q -lt $n; $q++) {
        $c = $q % $cols
        $r = [math]::Floor($q / $cols)
        $cx = Inner-Offset $c $cols $mx
        $cy = Inner-Offset $r $rows $my
        $parts += "[${in}:v:${q}]trim=start_frame=${skip},setpts=N,settb=1/120,crop=${iw}:${ih}:${cx}:${cy}[${out}t${q}]"
        $labels += "[${out}t${q}]"
        $layout += "$($c * $iw)_$($r * $ih)"
    }
    if ($n -eq 1) {
        $parts += "[${out}t0]null[${out}]"
    } else {
        $parts += "${labels}xstack=inputs=${n}:layout=$($layout -join '|')[${out}]"
    }
    return @{ Filter = ($parts -join ";"); W = $iw * $cols; H = $ih * $rows; IW = $iw; IH = $ih }
}

# Number of video streams -> columns x rows (same as cuda_kernels/tile_layout.h tileGrid)
function Get-Grid([string]$path) {
    $n = (& $ffprobe -v error -select_streams v -show_entries stream=index -of csv=p=0 $path | Measure-Object).Count
    switch ($n) {
        1  { return @(1, 1) }
        2  { return @(2, 1) }
        4  { return @(2, 2) }
        8  { return @(4, 2) }
        16 { return @(4, 4) }
        default { throw "unsupported number of video streams in ${path}: $n" }
    }
}

# Margin written by the encoder in the comment tag (cmv-tile-margin=16). No tag = 0
function Get-Margin([string]$path) {
    $c = & $ffprobe -v error -show_entries format_tags=comment -of default=nw=1:nk=1 $path
    if ($c -match "cmv-tile-margin=(\d+)") { return [int]$Matches[1] }
    return 0
}

$tg = Get-Grid $Test
if ($Cols -le 0) { $Cols = $tg[0] }
if ($Rows -le 0) { $Rows = $tg[1] }
if ($Margin -lt 0) { $Margin = Get-Margin $Test }
$rg = Get-Grid $Ref
if ($RefCols -le 0) { $RefCols = $rg[0] }
if ($RefRows -le 0) { $RefRows = $rg[1] }
$refSize  = Get-StreamSize $Ref
$testSize = Get-StreamSize $Test

$R = Stitch-Filter 0 $RefCols $RefRows 0 $refSize[0] $refSize[1] "R" $RefStart
$T = Stitch-Filter 1 $Cols $Rows $Margin $testSize[0] $testSize[1] "T" 0
if ($R.W -ne $T.W -or $R.H -ne $T.H) { throw "size mismatch: ref $($R.W)x$($R.H), test $($T.W)x$($T.H)" }
$W = $T.W; $H = $T.H

# Snap mode: save one frame of each (and the difference x4) as PNG next to the test video, then stop
if ($Snap -ge 0) {
    $base = [System.IO.Path]::ChangeExtension($Test, $null).TrimEnd(".")
    $sf = @($R.Filter, $T.Filter)
    $sf += "[R]select=eq(n\,${Snap}),scale=1920:-2,split[Ra][Rb]"
    $sf += "[T]select=eq(n\,${Snap}),scale=1920:-2,split[Ta][Tb]"
    $sf += "[Rb][Tb]blend=all_mode=difference,lutyuv=y=val*4:u=128:v=128[D]"
    $ErrorActionPreference = "Continue"
    & $Ffmpeg -hide_banner -nostats -y -i $Ref -i $Test -filter_complex ($sf -join ";") `
        -map "[Ra]" -frames:v 1 "${base}.snap${Snap}.ref.png" `
        -map "[Ta]" -frames:v 1 "${base}.snap${Snap}.test.png" `
        -map "[D]"  -frames:v 1 "${base}.snap${Snap}.diff.png" 2>&1 | ForEach-Object { "$_" } | Select-String -Pattern "Error|error" | ForEach-Object { $_.Line }
    Write-Host "saved: ${base}.snap${Snap}.ref.png / .test.png / .diff.png (diff: black = same)"
    exit 0
}

# Compare two labels with psnr and ssim (each filter gets its own copy)
function Compare-Pair([string]$a, [string]$b, [string]$name) {
    $script:g += "[${a}]split[${a}p][${a}s]"
    $script:g += "[${b}]split[${b}p][${b}s]"
    $script:g += "[${a}p][${b}p]psnr[${name}p]"
    $script:g += "[${a}s][${b}s]ssim[${name}s]"
    $script:outs += "${name}p"
    $script:outs += "${name}s"
}

# Seam bands: vertical seams stacked side by side, horizontal seams stacked top to bottom
$g = @($R.Filter, $T.Filter)
$g += "[R]split=3[Rf][Rv0][Rh0]"
$g += "[T]split=3[Tf][Tv0][Th0]"
$outs = @()
Compare-Pair "Rf" "Tf" "full"
$bw = 2 * $Band
if ($Cols -gt 1) {
    foreach ($side in @("R", "T")) {
        $lab = ""
        $g += "[${side}v0]split=$($Cols - 1)" + ((1..($Cols - 1) | ForEach-Object { "[${side}vs$_]" }) -join "")
        for ($k = 1; $k -lt $Cols; $k++) {
            $x0 = $k * $T.IW - $Band
            $g += "[${side}vs$k]crop=${bw}:${H}:${x0}:0[${side}vc$k]"
            $lab += "[${side}vc$k]"
        }
        if ($Cols -eq 2) { $g += "${lab}null[${side}v]" } else { $g += "${lab}hstack=inputs=$($Cols - 1)[${side}v]" }
    }
    Compare-Pair "Rv" "Tv" "vband"
} else {
    $g += "[Rv0]nullsink"; $g += "[Tv0]nullsink"
}
if ($Rows -gt 1) {
    foreach ($side in @("R", "T")) {
        $lab = ""
        $g += "[${side}h0]split=$($Rows - 1)" + ((1..($Rows - 1) | ForEach-Object { "[${side}hs$_]" }) -join "")
        for ($k = 1; $k -lt $Rows; $k++) {
            $y0 = $k * $T.IH - $Band
            $g += "[${side}hs$k]crop=${W}:${bw}:0:${y0}[${side}hc$k]"
            $lab += "[${side}hc$k]"
        }
        if ($Rows -eq 2) { $g += "${lab}null[${side}h]" } else { $g += "${lab}vstack=inputs=$($Rows - 1)[${side}h]" }
    }
    Compare-Pair "Rh" "Th" "hband"
} else {
    $g += "[Rh0]nullsink"; $g += "[Th0]nullsink"
}

$filter = $g -join ";"
$maps = @()
foreach ($o in $outs) { $maps += @("-map", "[$o]", "-frames:v", "$Frames", "-f", "null", "-") }

Write-Host "ref : $Ref ($($refSize[0])x$($refSize[1]) x $RefCols x $RefRows)"
Write-Host "test: $Test ($($testSize[0])x$($testSize[1]) x $Cols x $Rows, margin $Margin)"
Write-Host "frame $W x $H, seam band $bw px, $Frames frames"
Write-Host "order of results: full, vband (vertical seams), hband (horizontal seams); PSNR then SSIM for each"

$ffargs = @("-hide_banner", "-nostats", "-i", $Ref, "-i", $Test, "-filter_complex", $filter) + $maps
# ffmpeg writes its log to stderr. Windows PowerShell 5.1 turns stderr lines of a native command into errors,
# so do not stop on them here; keep the whole log in a file next to the test video and print only the results.
$ErrorActionPreference = "Continue"
$log = [System.IO.Path]::ChangeExtension($Test, ".psnr.log")
& $Ffmpeg @ffargs 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $log | Select-String -Pattern "PSNR y:|SSIM Y:" | ForEach-Object { $_.Line }
if ($LASTEXITCODE -ne 0) { Write-Host "ffmpeg failed (exit $LASTEXITCODE). See the log: $log" }
else { Write-Host "full log: $log" }
