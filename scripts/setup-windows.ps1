param([switch]$Whisper)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
$env:UV_CACHE_DIR = Join-Path $PWD '.cache/uv'
$env:UV_PYTHON_INSTALL_DIR = Join-Path $PWD '.cache/python'
if ($Whisper) { uv sync --locked --python 3.11 --extra whisper }
else { uv sync --locked --python 3.11 }
if ($LASTEXITCODE) { exit $LASTEXITCODE }
