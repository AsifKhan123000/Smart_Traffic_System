@echo off
REM Launch the Smart Traffic AI web dashboard.
REM Starts the server FIRST (so the AI model begins loading immediately), then
REM opens the browser only once the server is actually listening.
cd /d "%~dp0"

echo Starting Smart Traffic AI server (loading the AI model)...
start "Smart Traffic AI server" "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" "%~dp0web_app.py"

echo Waiting for the server to come up...
:waitloop
timeout /t 1 /nobreak >nul
curl -s -o nul http://127.0.0.1:8000/api/stats
if errorlevel 1 goto waitloop

echo Server is up - opening the dashboard.
start "" http://127.0.0.1:8000
