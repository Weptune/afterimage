param(
    [ValidateSet("cuda", "cpu")][string]$Device = "cuda",
    [string]$TorchWheel,
    [switch]$SkipUpstream
)
$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
Set-Location (Split-Path -Parent $PSScriptRoot)
function Invoke-Checked {
    param([string]$Command, [Parameter(ValueFromRemainingArguments = $true)][string[]]$Arguments)
    & $Command @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Command failed with exit code $LASTEXITCODE" }
}
if ($Device -eq "cuda") {
    Invoke-Checked nvidia-smi "--query-gpu=name,driver_version,memory.total,memory.free" "--format=csv"
}
$Environment = if ($Device -eq "cuda") { ".venv" } else { ".venv-cpu" }
$Python = "$Environment/Scripts/python.exe"
if (!(Test-Path $Python)) {
    Invoke-Checked py -3.10 -m venv $Environment
}
if ($TorchWheel) {
    Invoke-Checked $Python -m pip install --disable-pip-version-check --no-cache-dir $TorchWheel
} elseif ($Device -eq "cuda") {
    Invoke-Checked $Python -m pip install --disable-pip-version-check --no-cache-dir "torch==2.6.0+cu124" --index-url "https://download.pytorch.org/whl/cu124"
} else {
    Invoke-Checked $Python -m pip install --disable-pip-version-check --no-cache-dir "torch==2.6.0"
}
Invoke-Checked $Python -m pip install --disable-pip-version-check --no-cache-dir -r requirements.txt
Invoke-Checked $Python -m pip check
Invoke-Checked $Python -c "import torch; d=torch.device('$Device'); assert torch.__version__.split('+')[0]=='2.6.0'; assert d.type=='cpu' or torch.version.cuda=='12.4'; x=torch.ones((32,32),device=d); assert (x@x)[0,0].item()==32; print(torch.__version__, d, torch.cuda.get_device_properties(0) if d.type=='cuda' else 'CPU operation passed'); print(torch.cuda.mem_get_info() if d.type=='cuda' else '')"
if (!$SkipUpstream) {
    $Commit = "2ae370b49c6105fd3d2c391b3ec42e69b0ca9e0a"
    if (!(Test-Path upstream/mini-dreamer/.git)) {
        Invoke-Checked git clone --no-checkout https://github.com/tomaszwi66/mini-dreamer-world-model.git upstream/mini-dreamer
        Invoke-Checked git -C upstream/mini-dreamer checkout --detach $Commit
    }
    $Head = Invoke-Checked git -C upstream/mini-dreamer rev-parse HEAD
    $Changes = Invoke-Checked git -C upstream/mini-dreamer status --porcelain --untracked-files=no
    if ($Head -ne $Commit -or $Changes) { throw "Expected a clean upstream checkout at $Commit" }
}
