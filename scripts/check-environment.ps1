Set-Location (Split-Path -Parent $PSScriptRoot)
git rev-parse --short HEAD
uv --version
ffmpeg -version | Select-Object -First 1
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv
}
if (Test-Path .venv/Scripts/plug-play.exe) {
    .venv/Scripts/plug-play.exe info
    .venv/Scripts/python.exe -c "import importlib.util; m=importlib.util.find_spec('torch'); print('optional torch absent') if not m else exec('import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())')"
}
