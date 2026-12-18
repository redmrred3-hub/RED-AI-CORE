# RED AI Local Windows 11 Installation & Verification Script
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

Write-Host "=== RED AI LOCAL INSTALLER ===" -ForegroundColor Cyan
if (-not (Test-Path ".venv")) {
    python -m venv .venv
}

$Py = Join-Path $RepoRoot ".venv\Scripts\python.exe"
& $Py -m pip install --upgrade pip
& $Py -m pip install -r (Join-Path $RepoRoot "requirements.txt")

Write-Host "Running RED AI health check..." -ForegroundColor Cyan
& $Py (Join-Path $RepoRoot "scripts\health_check.py")

Write-Host "`nSetup complete!" -ForegroundColor Green
Write-Host "Start Browser Studio: .venv\Scripts\python.exe browser\server.py"
Write-Host "Start Gradio App:     .venv\Scripts\python.exe browser\app.py"
