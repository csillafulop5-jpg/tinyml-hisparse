# Run from any directory. Reuse -RunDir to skip successfully completed traces.
[CmdletBinding()]
param(
    [string]$RunDir,
    [switch]$K4096,
    [switch]$MultidocSmallK,
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
if ($K4096 -and $MultidocSmallK) { throw 'Choose either -K4096 or -MultidocSmallK, not both.' }
$repo = Split-Path $PSScriptRoot -Parent
Set-Location $repo
$python = Join-Path $repo '.venv/Scripts/python.exe'
if (-not (Test-Path $python)) { throw "Missing Python environment: $python" }

# One Python process at a time, with numerical-library thread counts limited.
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:PYTHONUNBUFFERED = '1'
$domains = @('code', 'icl')
$ks = @(512, 1024)
if ($K4096) {
    $domains = @('code', 'icl', 'multidoc')
    $ks = @(4096)
}
if ($MultidocSmallK) { $domains = @('multidoc') }
$tasks = @(
    foreach ($domain in $domains) {
        foreach ($k in $ks) {
            $folder = Join-Path $repo "traces/$domain-k$k/traces"
            $files = @(Get-ChildItem -LiteralPath $folder -Filter '*.npz' -File | Sort-Object Name)
            if ($files.Count -ne 30) { throw "Expected 30 traces in $folder; found $($files.Count). No jobs started." }
            foreach ($file in $files) {
                [pscustomobject]@{ Group = "$domain-k$k"; Trace = $file.FullName; Name = $file.BaseName }
            }
        }
    }
)
if (-not $RunDir) { $RunDir = "results/local_k_sweep_$(Get-Date -Format yyyyMMdd_HHmmss)_$PID" }
if (-not [System.IO.Path]::IsPathRooted($RunDir)) { $RunDir = Join-Path $repo $RunDir }
$RunDir = [System.IO.Path]::GetFullPath($RunDir)
Write-Host "$($tasks.Count) traces; one process at a time; eight policies; ratios 1, 1.5, 2, 3, 4."
Write-Host "Results: $RunDir"
$selection = ''
if ($K4096) { $selection = ' -K4096' }
if ($MultidocSmallK) { $selection = ' -MultidocSmallK' }
Write-Host "Resume with: powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_local_k_sweep.ps1$selection -RunDir `"$RunDir`""
if ($DryRun) { return }

New-Item -ItemType Directory -Force -Path $RunDir | Out-Null
$failed = 0
$index = 0
foreach ($task in $tasks) {
    $index++
    $taskDir = Join-Path $RunDir "$($task.Group)/$($task.Name)"
    $marker = Join-Path $taskDir 'completed.txt'
    if (Test-Path $marker) {
        Write-Host "[$index/$($tasks.Count)] Already completed: $($task.Group)/$($task.Name)"
        continue
    }
    New-Item -ItemType Directory -Force -Path $taskDir | Out-Null
    # Never reuse an evaluator output directory, even after an interrupted run.
    $attempt = 'attempt_' + [guid]::NewGuid().ToString('N')
    $out = Join-Path $taskDir $attempt
    $log = Join-Path $taskDir "$attempt.log"
    Write-Host "[$index/$($tasks.Count)] Starting $($task.Group)/$($task.Name)"
    $timer = [System.Diagnostics.Stopwatch]::StartNew()
    # Windows PowerShell can treat redirected native stderr as an error record.
    $ErrorActionPreference = 'Continue'
    try {
        & $python -u scripts/evaluate.py --traces $task.Trace --policies lfu lru-2 arc s3-fifo LeCar attention-recency --ratios 1 1.5 2 3 4 --out $out 2>&1 | Tee-Object -FilePath $log
        $code = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = 'Stop'
    }
    $timer.Stop()
    if ($code -eq 0) {
        Set-Content -LiteralPath $marker -Value $out
        Write-Host "Completed in $($timer.Elapsed)."
    } else {
        $failed++
        Write-Warning "Failed (exit $code). See $log. Continuing with the next trace."
    }
}
Write-Host "Batch finished. Failed this invocation: $failed. Results: $RunDir"
if ($failed) { exit 1 }
