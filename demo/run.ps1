param(
    [ValidateSet('auto', 'cpu', 'cuda')][string]$Device = 'auto',
    [int]$Port = 8000,
    [switch]$Rebuild
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Push-Location $projectRoot
try {
    if (-not (Test-Path -LiteralPath "$PSScriptRoot/frontend/node_modules")) {
        Push-Location "$PSScriptRoot/frontend"
        try { npm ci; if ($LASTEXITCODE -ne 0) { throw 'npm ci failed' } }
        finally { Pop-Location }
    }
    if ($Rebuild -or -not (Test-Path -LiteralPath "$PSScriptRoot/frontend/dist/index.html")) {
        Push-Location "$PSScriptRoot/frontend"
        try { npm run build; if ($LASTEXITCODE -ne 0) { throw 'Frontend build failed' } }
        finally { Pop-Location }
    }
    $env:ARENA_DEVICE = $Device
    $env:PYTHONIOENCODING = 'utf-8'
    Write-Host "Language Lab: http://127.0.0.1:$Port" -ForegroundColor Cyan
    Write-Host 'Press Ctrl+C to stop.'
    python -m uvicorn demo.backend.app:app --host 127.0.0.1 --port $Port
}
finally { Pop-Location }
