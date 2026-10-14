@echo off
title Deepfake Detection V2 - presentation server
cd /d "%~dp0"

echo.
echo   Deepfake Detection V2 - research story
echo   Serving at http://localhost:8080
echo.
echo   Keep this window OPEN while presenting.
echo   Press Ctrl+C or close this window to stop.
echo.

REM open the browser a moment later, without blocking the server below
start "" /min powershell -NoProfile -Command "Start-Sleep -Seconds 2; Start-Process 'http://localhost:8080'"

python serve.py 8080

REM if python exits immediately, keep the window up so the error is readable
if errorlevel 1 (
  echo.
  echo   Server failed to start. If the port is already in use, close the other
  echo   server window, or run:  python serve.py 8081
  echo.
  pause
)
