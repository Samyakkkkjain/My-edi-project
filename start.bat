@echo off
title Student Event Registration
cd /d "%~dp0"
echo.
echo   Server starting at: http://127.0.0.1:8000
echo   Press Ctrl+C to stop.
echo.
start http://127.0.0.1:8000
cd backend
"%~dp0.venv\Scripts\python.exe" run.py
pause
