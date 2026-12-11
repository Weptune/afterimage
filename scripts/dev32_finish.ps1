# Finish the dev32 baseline training, then run the dev33 development-world evaluation.
# Locked Cohorts C and D are not touched. Run from anywhere:
#   powershell -NoProfile -ExecutionPolicy Bypass -File C:\Users\abhin\afterimage\scripts\dev32_finish.ps1
#
# 1. Waits until no dev32_train_baselines process is running (the seeds started earlier).
# 2. Trains every seed that is still missing a step-003000.pt, two seeds at a time on the GPU
#    (five concurrent runs crashed with cuDNN/cuBLAS errors on the 4 GB card), then retries
#    any failure once on its own.
# 3. Runs scripts.dev33_eval_baselines_and_angles on the CPU venv with 6 workers.
# Logs: runs\dev32-baselines\logs\ and docs\evidence\dev32-baselines-and-angles\jobs\

$ErrorActionPreference = "Continue"
Set-Location (Split-Path -Parent $PSScriptRoot)

$gpuPy = ".\.venv\Scripts\python.exe"
$cpuPy = ".\.venv-cpu\Scripts\python.exe"
$root = "runs\dev32-baselines"
$logDir = "$root\logs"
$evDir = "docs\evidence\dev32-baselines-and-angles"
$variants = @("plain-nogate", "task-wholeframe", "fixed-heading-cone")
$seeds = @(1729, 1730, 1731, 1732, 1733)
New-Item -ItemType Directory -Force $logDir, $evDir | Out-Null
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"
$env:PYTHONUNBUFFERED = "1"

function Note($msg) {
    $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $msg"
    Write-Host $line
    Add-Content -Path "$logDir\finish.log" -Value $line
}

function Test-SeedDone([int]$s) {
    foreach ($v in $variants) {
        if (-not (Test-Path "$root\$v\s$s\sequence\step-003000.pt")) { return $false }
    }
    return $true
}

function Get-Trainers {
    @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
        Where-Object { $_.CommandLine -match "dev32_train_baselines" })
}

function Start-Trainer([int]$s, [string]$tag) {
    Start-Process -FilePath $gpuPy `
        -ArgumentList @("-u", "-m", "scripts.dev32_train_baselines", "--seed", "$s") `
        -RedirectStandardOutput "$logDir\train_s$s$tag.log" `
        -RedirectStandardError "$logDir\train_s$s$tag.err" `
        -NoNewWindow -PassThru
}

Note "dev32_finish started"

# 1. Wait for trainers started by the earlier session
while ((Get-Trainers).Count -gt 0) {
    $done = @($seeds | Where-Object { Test-SeedDone $_ })
    Note "waiting for running trainers; seeds complete: $($done -join ',')"
    Start-Sleep -Seconds 120
}

# 2. Train missing seeds, two at a time, then retry failures one at a time
$todo = @($seeds | Where-Object { -not (Test-SeedDone $_) })
Note "seeds to train: $($todo -join ',')"
for ($i = 0; $i -lt $todo.Count; $i += 2) {
    $batch = @($todo[$i..([Math]::Min($i + 1, $todo.Count - 1))])
    Note "training seeds $($batch -join ',')"
    $procs = @(foreach ($s in $batch) { Start-Trainer $s "" })
    $procs | Wait-Process
}
$retry = @($seeds | Where-Object { -not (Test-SeedDone $_) })
foreach ($s in $retry) {
    Note "retrying seed $s alone"
    Start-Trainer $s "_retry" | Wait-Process
}
$missing = @($seeds | Where-Object { -not (Test-SeedDone $_) })
if ($missing.Count -gt 0) {
    Note "WARNING: seeds still missing after retry: $($missing -join ','); evaluating the rest"
}

# 3. Evaluate on development worlds (CPU, 6 workers; resumable)
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
Note "starting dev33 evaluation"
& $cpuPy -u -m scripts.dev33_eval_baselines_and_angles all --workers 6 2>&1 |
    ForEach-Object { "$_" } | Tee-Object -FilePath "$evDir\run_all.log"
Note "dev33 evaluation finished (exit $LASTEXITCODE); summary at $evDir\summary.json"
