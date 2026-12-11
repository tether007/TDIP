@echo off
rem One-click local demo. No network needed: everything runs on this laptop at localhost.
cd /d "%~dp0"

if not exist "frontend\dist\index.html" (
  echo Building the frontend once...
  pushd frontend
  call npm install
  call npm run build
  popd
)

echo Starting Thermal Sim at http://localhost:8000  (close this window to stop)
start "" "http://localhost:8000"
cd backend
.venv\Scripts\python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
