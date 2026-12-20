# Run from the repository root. Reuse the previous pilot's train and validation clips.
param([switch]$ScoreOnly)
$ErrorActionPreference = 'Stop'
$base = 'runs/gen2-residual-v1'
$docs = 'docs/evidence/afterimage-gen2-residual'
$panel = 'sandbox/test-output/gen2-residual-v1'
$python = '.\.venv\Scripts\python.exe'
function Invoke-ExperimentCommand {
    param([string]$Program)
    & $Program @args
    if ($LASTEXITCODE -ne 0) { throw "Failed $Program $args" }
}
if (!$ScoreOnly) {
    if ((Test-Path "$base/train.jsonl") -or (Test-Path "$docs/training.json") -or (Test-Path "$panel/test/manifest.json")) {
        throw 'Existing residual experiment. Use -ScoreOnly or a separate clean reproduction workspace.'
    }
    New-Item -ItemType Directory -Force $base | Out-Null
    $plan = Get-Content "$docs/plan.json" -Raw | ConvertFrom-Json
    Invoke-ExperimentCommand node sandbox/pilot/gen2-residual/targets.mjs
    Invoke-ExperimentCommand $python -B -m afterimage_wm.gen2_residual.train
    $previous = @($env:DIVERSE_OUT, $env:DIVERSE_SEEDS, $env:DIVERSE_TEST_OFFSET)
    try {
        $env:DIVERSE_OUT = 'gen2-residual-v1'
        $env:DIVERSE_SEEDS = [string]$plan.testCount
        for ($seed = $plan.testOffset; ; $seed += $plan.testCount) {
            $env:DIVERSE_TEST_OFFSET = [string]$seed
            $log = "$base/panel-$seed.log"
            node sandbox/pilot/diverse/build.mjs test *> $log
            if ($LASTEXITCODE -eq 0) {break}
            if (!(Select-String -Path $log -SimpleMatch 'Duplicate visible query')) {throw "See $log"}
        }
    } finally {
        $env:DIVERSE_OUT, $env:DIVERSE_SEEDS, $env:DIVERSE_TEST_OFFSET = $previous
    }
    Invoke-ExperimentCommand $python -B -m afterimage_wm.gen2_residual.evaluate
}
Invoke-ExperimentCommand node sandbox/pilot/gen2-residual/compare.mjs
Invoke-ExperimentCommand $python -B -m afterimage_wm.gen2_residual.verify
Invoke-ExperimentCommand $python -B -m afterimage_wm.gen2_residual.consistency
Invoke-ExperimentCommand $python -B -m afterimage_wm.gen2_residual.figure
