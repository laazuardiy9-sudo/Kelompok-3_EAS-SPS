@echo off
setlocal
title EAS SPS PINN Command Studio — Offline Launcher
cd /d "%~dp0"

if /I "%~1"=="--web" goto RUN_PYTHON
if exist "EAS_PINN_Studio.exe" (
    start "" "EAS_PINN_Studio.exe"
    exit /b 0
)

:RUN_PYTHON
set "PYEXE=python"
if exist ".venv\Scripts\python.exe" set "PYEXE=.venv\Scripts\python.exe"
echo ====================================================================
echo  EAS SPS PINN Command Studio — Mode Offline Langsung
echo  Tekan Ctrl+C di jendela ini untuk menghentikan server lokal.
echo ====================================================================
"%PYEXE%" dashboard\server.py --port 8050
if errorlevel 1 (
    echo.
    echo [ERR] Gagal menyalakan server Python. Pastikan Python / .venv tersedia.
    pause
)
