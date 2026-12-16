@echo off
cd /d "%~dp0.."
echo ====================================================================
echo  EAS SPS PINN Command Studio — Offline Desktop App Launcher
echo ====================================================================
if /I "%~1"=="--sync" (
    where git >nul 2>nul
    if %ERRORLEVEL%==0 (
        echo [SYNC] Menyinkronkan revisi terbaru dari GitHub (origin/main)...
        git pull --ff-only origin main
    )
)
if exist "%~dp0..\EAS_PINN_Studio.exe" (
    echo [APP] Menjalankan EAS_PINN_Studio.exe ^(Mode Offline-Ready^)...
    start "" "%~dp0..\EAS_PINN_Studio.exe"
    exit /b 0
)
set "PYEXE=python"
if exist "%~dp0..\.venv\Scripts\python.exe" set "PYEXE=%~dp0..\.venv\Scripts\python.exe"
echo [SRV] Menjalankan fallback Python dashboard\server.py di port 8050...
"%PYEXE%" dashboard\server.py --port 8050
pause
