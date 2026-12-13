@echo off
setlocal
cd /d "%~dp0"

rem ---------- project root = the folder this file lives in ----------
set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
set "VIDEO_ROOT=%ROOT%"

if not exist ".venv\Scripts\python.exe" (
  echo Python environment not found - run INSTALL.bat first.
  pause
  exit /b 1
)

echo Starting AI Media Studio on http://127.0.0.1:8765
echo (ComfyUI backend auto-starts on http://127.0.0.1:8188)
start "" http://127.0.0.1:8765
.venv\Scripts\python.exe app.py
pause
