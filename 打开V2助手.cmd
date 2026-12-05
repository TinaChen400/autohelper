@echo off
cd /d "%~dp0"
start "" "%~dp0.venv\Scripts\pythonw.exe" "%~dp0launch_v2.py" --conversation-auto-submit --conversation-gpu-only --test-mode
