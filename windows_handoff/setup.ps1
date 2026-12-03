$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot
$env:PIP_CACHE_DIR = Join-Path $ProjectRoot '.cache\pip'
$env:TORCH_HOME = Join-Path $ProjectRoot '.cache\torch'
$env:TEMP = Join-Path $ProjectRoot '.cache\tmp'
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Force $env:TEMP | Out-Null

if (-not (Test-Path '.venv\Scripts\python.exe')) {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        & py -3.13 -m venv .venv
    } elseif (Get-Command python -ErrorAction SilentlyContinue) {
        & python -c "import sys; assert sys.version_info[:2] == (3, 13), 'Python 3.13 required'"
        if ($LASTEXITCODE -ne 0) { throw 'Install Python 3.13 x64 first.' }
        & python -m venv .venv
    } else { throw 'Install Python 3.13 x64 first, then reopen the terminal.' }
    if ($LASTEXITCODE -ne 0) { throw 'Could not create Python 3.13 environment.' }
}
$Python = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
& $Python -c "import sys; assert sys.version_info[:2] == (3, 13); assert sys.maxsize > 2**32"
if ($LASTEXITCODE -ne 0) { throw 'Python 3.13 x64 required.' }
& $Python -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw 'pip upgrade failed.' }
# Official Windows CUDA 12.6 wheels; keep the torch / torchvision pair together.
& $Python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
if ($LASTEXITCODE -ne 0) { throw 'CUDA PyTorch installation failed.' }
& $Python -m pip install -r requirements-dev.txt psutil
if ($LASTEXITCODE -ne 0) { throw 'Project dependency installation failed.' }
& $Python -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Dependency conflicts found.' }
Write-Host 'Environment ready. Next: read windows_handoff/README.md and run preflight.'
