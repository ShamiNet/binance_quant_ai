$ErrorActionPreference = "Stop"

$BackendDir = "C:\Users\shami\Apps\WINDO\binance_quant_ai"
$FrontendDir = "C:\Users\shami\Apps\WINDO\binance_quant_ui"
$PythonExe = Join-Path $BackendDir ".venv\Scripts\python.exe"
$HealthUrl = "http://127.0.0.1:8555/health"

Write-Host "====================================================" -ForegroundColor Cyan
Write-Host "   Binance Spot Quantitative AI Trading Platform    " -ForegroundColor Yellow
Write-Host "====================================================" -ForegroundColor Cyan

# 1. Check if FastAPI backend is already running on port 8555
$serverRunning = $false
try {
    $resp = Invoke-RestMethod -Uri $HealthUrl -TimeoutSec 2
    if ($resp.status -eq "ok") {
        $serverRunning = $true
        Write-Host "[OK] Backend server is already running on port 8555." -ForegroundColor Green
    }
}
catch {
    $serverRunning = $false
}

if (-not $serverRunning) {
    if (-not (Test-Path $PythonExe)) {
        Write-Host "[ERROR] Virtual environment not found at: $PythonExe" -ForegroundColor Red
        exit 1
    }

    Write-Host "[1/2] Starting FastAPI backend server in a separate window..." -ForegroundColor Yellow
    $BackendCmd = "cd '$BackendDir'; & '$PythonExe' -m uvicorn api.server:app --host 127.0.0.1 --port 8555"
    Start-Process -FilePath "powershell.exe" -ArgumentList "-NoExit", "-Command", $BackendCmd -WorkingDirectory $BackendDir

    Write-Host "      Waiting for backend health check..." -ForegroundColor Gray
    for ($i = 0; $i -lt 25; $i++) {
        Start-Sleep -Seconds 1
        try {
            $check = Invoke-RestMethod -Uri $HealthUrl -TimeoutSec 2
            if ($check.status -eq "ok") {
                $serverRunning = $true
                Write-Host "[OK] Backend server is online and ready." -ForegroundColor Green
                break
            }
        }
        catch {
            # Still starting up
        }
    }
}

if (-not $serverRunning) {
    Write-Host "[ERROR] Could not connect to backend on port 8555." -ForegroundColor Red
    exit 1
}

# 2. Launch Flutter Windows Desktop UI
Write-Host "[2/2] Launching Flutter Windows Desktop UI..." -ForegroundColor Yellow
Set-Location $FrontendDir
$ReleaseExe = Join-Path $FrontendDir "build\windows\x64\runner\Release\binance_quant_ui.exe"

if (Test-Path $ReleaseExe) {
    Start-Process -FilePath $ReleaseExe
    Write-Host "[OK] Release desktop executable launched." -ForegroundColor Green
}
else {
    flutter run -d windows
}