# Start the whole system locally, each part in its own PowerShell window:
#   FloodSense API  -> http://localhost:<ApiPort>/docs
#   Dashboard       -> http://localhost:<DashPort>
#   CityTwin 3D     -> http://localhost:<TwinPort>/?flood=1   (its /api calls are proxied to the API)
#
# Usage (from the floodsense folder):
#   powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1 -ApiPort 8010 -TwinPort 5175
# Close the three windows to stop everything.
param(
  [int]$ApiPort = 8000,
  [int]$DashPort = 3001,
  [int]$TwinPort = 5174,
  [string]$CityTwinDir = (Join-Path (Split-Path $PSScriptRoot -Parent) "..\citytwin")
)
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$py = Join-Path $root ".venv-swmm\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python" }
$twinWeb = Join-Path (Resolve-Path $CityTwinDir) "web"

function Test-PortFree([int]$p) { -not (Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue) }
foreach ($p in @($ApiPort, $DashPort, $TwinPort)) {
  if (-not (Test-PortFree $p)) { Write-Host "Port $p is already in use. Close what uses it, or pick another port with -ApiPort/-DashPort/-TwinPort." -ForegroundColor Red; exit 1 }
}
foreach ($d in @((Join-Path $root "dashboard\node_modules"), (Join-Path $twinWeb "node_modules"))) {
  if (-not (Test-Path $d)) { Write-Host "Missing $d : run 'npm install' in that folder first." -ForegroundColor Red; exit 1 }
}

$origins = "http://localhost:$DashPort,http://127.0.0.1:$DashPort,http://localhost:$TwinPort"
Start-Process powershell -WorkingDirectory $root -ArgumentList "-NoExit", "-Command",
  "`$host.UI.RawUI.WindowTitle='FloodSense API :$ApiPort'; `$env:CORS_ORIGINS='$origins'; & '$py' -m uvicorn app.main:app --port $ApiPort"
Start-Process powershell -WorkingDirectory (Join-Path $root "dashboard") -ArgumentList "-NoExit", "-Command",
  "`$host.UI.RawUI.WindowTitle='Dashboard :$DashPort'; `$env:VITE_API_URL='http://localhost:$ApiPort'; npx vite --port $DashPort --strictPort"
Start-Process powershell -WorkingDirectory $twinWeb -ArgumentList "-NoExit", "-Command",
  "`$host.UI.RawUI.WindowTitle='CityTwin :$TwinPort'; `$env:FLOODSENSE_API='http://localhost:$ApiPort'; npx vite --port $TwinPort --strictPort"

Write-Host ""
Write-Host "Starting... give it ~10 seconds, then open:" -ForegroundColor Green
Write-Host "  API docs   http://localhost:$ApiPort/docs"
Write-Host "  Dashboard  http://localhost:$DashPort"
Write-Host "  3D twin    http://localhost:$TwinPort/?flood=1"
