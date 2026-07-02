@echo off
REM One-click launcher for the Smart Traffic AI dashboard
cd /d "%~dp0"
"%LOCALAPPDATA%\Programs\Python\Python312\python.exe" "%~dp0smart_traffic_dashboard.py"
if errorlevel 1 (
    echo.
    echo The app exited with an error. Read the message above.
    pause
)
