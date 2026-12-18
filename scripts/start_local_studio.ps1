param(
    [string]$HostAddress = "127.0.0.1",
    [int]$Port = 7860,
    [string]$Mode = "studio"
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

$PythonExe = @(
    (Join-Path $RepoRoot ".venv\Scripts\python.exe"),
    (Join-Path (Split-Path $RepoRoot -Parent) ".red_ai_venv\Scripts\python.exe")
) | Where-Object { Test-Path $_ } | Select-Object -First 1

if (-not $PythonExe) {
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd) { $PythonExe = $cmd.Source }
}

if (-not $PythonExe) {
    Write-Error "Python interpreter not found. Run .\scripts\install_local.ps1 first or ensure Python is in PATH."
    exit 1
}

$env:PYTHONPATH = $RepoRoot

Write-Host "Starting RED AI CORE Local Studio ($Mode)..." -ForegroundColor Cyan
Write-Host "Python : $PythonExe" -ForegroundColor DarkGray
Write-Host "URL    : http://${HostAddress}:${Port}" -ForegroundColor Green
Write-Host ""

& $PythonExe -m browser.app --mode $Mode --host $HostAddress --port $Port
exit $LASTEXITCODE
