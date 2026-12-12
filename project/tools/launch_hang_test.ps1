# ==========================================================================
#  launch_hang_test.ps1
#  Starts cuda_interop.exe many times with RENDER_DEBUG=1 and checks whether
#  it freezes right after start (GuiStallWatch hang, docs/RENDER_CORE.md 9).
#
#  One run:
#    1. start the exe (RENDER_DEBUG=1, CUDA_VIEWER_LOG_FILE = run_NN\app.log;
#       render_stalls.txt and the CSVs go to the same run_NN folder)
#    2. wait -WaitSec seconds
#    3. hang = no main window, or the window does not answer (Responding = false)
#    4. close the window normally. If it does not exit in -CloseSec, that is
#       a hang at exit (CLOSE_HANG): handled like a hang (see below)
#
#  On the first hang (at start or at exit) the script stops and LEAVES THE APP RUNNING, so you can
#  make a dump: Task Manager > Details > cuda_interop.exe > right click >
#  "Create dump file". Use -KeepGoing to only count hangs (hung app is killed).
#
#  Usage (from launch_hang_test.bat, or):
#    powershell -ExecutionPolicy Bypass -File launch_hang_test.ps1 [-Runs 30]
#        [-WaitSec 10] [-Exe path] [-QtBin path] [-KeepGoing]
#
#  Output: folder hang_test_<date>_<time> next to this script
#    result.csv              one line per run
#    run_NN\app.log          app log (qInfo / qWarning)
#    run_NN\render_stalls.txt and the other RENDER_DEBUG files of that run
#
#  How many runs: if the old build hangs at rate p, the new build needs about
#  3 / p runs with no hang (p = 10% -> 30 runs) to say "fixed" with 95%.
# ==========================================================================
param(
    [int]$Runs = 30,
    [int]$WaitSec = 10,
    [int]$CloseSec = 15,
    [string]$Exe = "",
    [string]$QtBin = "",
    [switch]$KeepGoing
)

$ErrorActionPreference = "Stop"

if ($Exe -eq "") {
    # tools -> project -> cuda_interop -> build\release
    $Exe = Join-Path $PSScriptRoot "..\..\build\release\cuda_interop.exe"
}
$Exe = (Resolve-Path $Exe).Path
$exeDir = Split-Path $Exe -Parent
if ($QtBin -ne "") { $env:PATH = "$QtBin;$env:PATH" }
$env:RENDER_DEBUG = "1"

$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$out = Join-Path $PSScriptRoot "hang_test_$stamp"
New-Item -ItemType Directory -Path $out | Out-Null
$csv = Join-Path $out "result.csv"
"run,start,result,window,responding,exit_code,close" | Out-File -FilePath $csv -Encoding ascii

$name = [IO.Path]::GetFileNameWithoutExtension($Exe)
if (Get-Process -Name $name -ErrorAction SilentlyContinue) {
    Write-Host "$name is already running. Close it first." -ForegroundColor Red
    exit 1
}

Write-Host "exe    : $Exe"
Write-Host "runs   : $Runs  (wait $WaitSec s each)"
Write-Host "output : $out"
Write-Host ""

$hangs = 0
$done = 0

for ($i = 1; $i -le $Runs; $i++) {
    $tag = "{0:D3}" -f $i
    $runDir = Join-Path $out "run_$tag"
    New-Item -ItemType Directory -Path $runDir | Out-Null
    $env:CUDA_VIEWER_LOG_FILE = Join-Path $runDir "app.log"

    $start = Get-Date -Format "HH:mm:ss"
    $p = Start-Process -FilePath $Exe -WorkingDirectory $exeDir -PassThru
    $null = $p.Handle   # keep the handle, or ExitCode stays empty after exit
    Start-Sleep -Seconds $WaitSec
    $p.Refresh()

    $window = $false
    $responding = $false
    if (-not $p.HasExited) {
        $window = ($p.MainWindowHandle -ne [IntPtr]::Zero)
        $responding = $window -and $p.Responding
    }

    $result = "ok"
    if ($p.HasExited) { $result = "exited" }
    elseif (-not $responding) { $result = "HANG" }


    $close = "-"
    $exitCode = ""
    if ($result -eq "HANG" -and -not $KeepGoing) {
        $hangs++
        $done++
        "$i,$start,$result,$window,$responding,,left running" | Out-File -FilePath $csv -Append -Encoding ascii
        Write-Host ("run {0,3}: HANG (window={1}, responding={2})" -f $i, $window, $responding) -ForegroundColor Red
        Write-Host ""
        Write-Host "The app is left running (PID $($p.Id))." -ForegroundColor Yellow
        Write-Host "Make a dump now: Task Manager > Details > $name.exe > right click > Create dump file"
        Write-Host "Then close it yourself."
        break
    }

    if (-not $p.HasExited) {
        if ($responding) { [void]$p.CloseMainWindow() }
        if ($p.WaitForExit($CloseSec * 1000)) {
            $close = "normal"
        } elseif (-not $KeepGoing) {
            $hangs++
            $done++
            "$i,$start,CLOSE_HANG,$window,$responding,,left running" | Out-File -FilePath $csv -Append -Encoding ascii
            Write-Host ("run {0,3}: CLOSE_HANG (did not exit in {1} s after close)" -f $i, $CloseSec) -ForegroundColor Red
            Write-Host ""
            Write-Host "The app is left running (PID $($p.Id))." -ForegroundColor Yellow
            Write-Host "Make a dump now: Task Manager > Details > $name.exe > right click > Create dump file"
            Write-Host "Then close it yourself."
            break
        } else {
            Stop-Process -Id $p.Id -Force
            $p.WaitForExit()
            $close = "killed"
        }
    }
    $exitCode = $p.ExitCode
    if ($result -eq "HANG" -or $close -eq "killed") { $hangs++ }
    $done++

    "$i,$start,$result,$window,$responding,$exitCode,$close" | Out-File -FilePath $csv -Append -Encoding ascii
    $color = "Gray"
    if ($result -ne "ok" -or $close -ne "normal") { $color = "Red" }
    Write-Host ("run {0,3}: {1,-6} close={2,-6} exit={3}" -f $i, $result, $close, $exitCode) -ForegroundColor $color

    Start-Sleep -Seconds 2   # let the GPUs and the driver settle
}

Write-Host ""
Write-Host "hangs: $hangs / $done runs" -ForegroundColor Cyan
Write-Host "result: $csv"
