@echo off
title AECI - fine-tuning PANNs for emergency sounds
cd /d "%~dp0"
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" indicconformer
if errorlevel 1 (echo Could not activate the conda environment "indicconformer". & pause & exit /b 1)
set PYTHONUNBUFFERED=1
set PYTHONIOENCODING=utf-8
echo ============================================================
echo  Fine-tuning PANNs (fire, glass, siren, alarm, scream/cry)
echo  About 45-90 minutes on the RTX 3050. Keep the charger plugged in.
echo  The PC is kept awake automatically. If it stops, run this file again.
echo  Log: %~dp0logs\panns_ft_latest.log
echo ============================================================
python train\finetune_panns.py all %*
if errorlevel 1 (echo. & echo STOPPED WITH AN ERROR - see logs\panns_ft_latest.log & pause & exit /b 1)
echo.
echo Done. Results: %~dp0work\panns_ft\report.md
pause
