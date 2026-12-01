@echo off
title AECI Pipeline 2 - comparative study (Pipeline 1 vs Pipeline 2 vs fused)
cd /d "%~dp0"
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" indicconformer
if errorlevel 1 (echo Could not activate the conda environment "indicconformer". & pause & exit /b 1)
set PYTHONUNBUFFERED=1
rem Close the AECI app / bridge first: Pipeline 1 needs the GPU for its LLM.
rem Default: 50 distress + 50 calm RAVDESS clips. Other options:
rem   run_compare.bat --preset asvp_test --per-class 40
rem   run_compare.bat --manifest my_clips.csv          (columns: path,label,group)
if "%~1"=="" (python compare\compare_pipelines.py --preset ravdess --per-class 50) else (python compare\compare_pipelines.py %*)
pause
