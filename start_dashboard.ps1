Set-Location $PSScriptRoot
$env:PYTHONPATH = "src;."
Write-Host "Starting Autonomous DevOps Command Center on http://127.0.0.1:8000/dashboard ..." -ForegroundColor Cyan
Start-Process "http://127.0.0.1:8000/dashboard"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
