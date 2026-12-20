# Run from the repository root after the paired inference pass.
$ErrorActionPreference = 'Stop'
$dir = 'sandbox/test-output/gen2-pilot-v1'
$docs = 'docs/evidence/afterimage-gen2-pilot'
function Invoke-PilotNode {
    & node @args
    if ($LASTEXITCODE -ne 0) { throw "Failed $args" }
}
$previous = $env:DIVERSE_OUT
try {
    $env:DIVERSE_OUT = 'gen2-pilot-v1'
    Invoke-PilotNode sandbox/pilot/diverse/evaluate.mjs test "$dir/estimator.jsonl" "$dir/learnedSelect.jsonl" "$dir/analytic.jsonl" "$dir/learned.jsonl" "--report=$docs/results.json"
    Invoke-PilotNode sandbox/pilot/gen2-pilot/compare.mjs
    foreach ($method in 'nominal','match') {
        Invoke-PilotNode sandbox/pilot/diverse/predict.mjs "$dir/test" $method "$dir/$method.jsonl"
    }
    Invoke-PilotNode sandbox/pilot/diverse/evaluate.mjs test "$dir/nominal.jsonl" "$dir/match.jsonl" "--report=$docs/controls.json"
} finally {
    $env:DIVERSE_OUT = $previous
}
