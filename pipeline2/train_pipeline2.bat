@echo off
title AECI Pipeline 2 - training the stress model
cd /d "%~dp0"
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" indicconformer
if errorlevel 1 (echo Could not activate the conda environment "indicconformer". & pause & exit /b 1)
set PYTHONUNBUFFERED=1
set HF_HUB_DOWNLOAD_TIMEOUT=120
set HF_HUB_ETAG_TIMEOUT=60
echo ============================================================
echo  Training the Pipeline 2 stress model (about 30-60 minutes)
echo  Keep the charger plugged in. The PC is kept awake automatically.
echo  If it stops for any reason, just run this file again: it continues.
echo  Log: %~dp0logs\train_latest.log
echo ============================================================
python train\train_stress.py all
if errorlevel 1 (echo. & echo TRAINING STOPPED WITH AN ERROR - see logs\train_latest.log & pause & exit /b 1)
echo.
echo Done. Results: %~dp0work\stress_eval\report.md
pause
