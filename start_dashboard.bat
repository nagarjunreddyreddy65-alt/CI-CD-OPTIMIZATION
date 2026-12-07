@echo off
cd /d "%~dp0"
set PYTHONPATH=src;.
echo Starting Autonomous DevOps Command Center on http://127.0.0.1:8000/dashboard ...
start "" "http://127.0.0.1:8000/dashboard"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
