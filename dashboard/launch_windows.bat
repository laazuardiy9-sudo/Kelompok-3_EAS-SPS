@echo off
cd /d "%~dp0.."
echo ====================================================================
echo  EAS SPS PINN Command Studio — Sync GitHub ^& Desktop App Launcher
echo ====================================================================
where git >nul 2>nul
if %ERRORLEVEL%==0 (
    echo [SYNC] Menyinkronkan revisi terbaru dari GitHub (origin/main)...
    git pull --ff-only origin main
)
if exist "%~dp0..\EAS_PINN_Studio.exe" (
    echo [APP] Menjalankan EAS_PINN_Studio.exe...
    start "" "%~dp0..\EAS_PINN_Studio.exe"
    exit /b 0
)
echo [SRV] Menjalankan fallback Python dashboard\server.py di port 8050...
python dashboard\server.py --port 8050
pause
