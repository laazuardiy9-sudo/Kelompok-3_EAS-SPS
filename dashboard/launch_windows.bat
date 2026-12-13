@echo off
cd /d "%~dp0.."
echo Memulai EAS SPS PINN Engineer Dashboard di http://127.0.0.1:8050/ ...
python dashboard\server.py --port 8050
pause
