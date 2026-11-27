@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo 本机双人对话离线验收：不会操作远程窗口或实体鼠标。
".venv\Scripts\python.exe" "audio_lab\test_conversation_workflow_offline.py"
if errorlevel 1 echo 验收未通过，请查看 artifacts 中的日志。
pause
