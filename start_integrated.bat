@echo off
rem Release: 2026.11.14-online-reviewed-submit
cd /d "%~dp0"
".venv\Scripts\python.exe" "integrated_app.py" --agent-assisted-submit --conversation-auto-submit --conversation-gpu-only --test-mode
if errorlevel 1 (
  echo.
  echo Assistant failed to start. See artifacts for diagnostic logs.
  pause
)
