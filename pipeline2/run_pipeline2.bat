@echo off
title AECI Pipeline 2 - live call (voice only)
cd /d "%~dp0"
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" indicconformer
if errorlevel 1 (echo Could not activate the conda environment "indicconformer". & pause & exit /b 1)
set PYTHONUNBUFFERED=1
rem   run_pipeline2.bat                    live call with the microphone
rem   run_pipeline2.bat --file call.wav    analyse one recording
rem   run_pipeline2.bat --list-devices     show microphones, then use --device N
python -m p2.live %*
pause
