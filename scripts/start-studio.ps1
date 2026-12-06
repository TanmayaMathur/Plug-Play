param([int]$Port=8766)
Set-Location (Split-Path -Parent $PSScriptRoot)
& .venv/Scripts/plug-play.exe serve --port $Port
exit $LASTEXITCODE
