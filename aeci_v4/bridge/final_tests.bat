@echo off
title AECI v4 - final end-to-end tests (real models)
REM Same settings as run_bridge.bat (the live bridge). Close the AECI app first so the GPU is free.
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" indicconformer
if errorlevel 1 (echo Could not activate the conda environment "indicconformer". & pause & exit /b 1)
if not defined AECI_OLD_DIR set AECI_OLD_DIR=D:\aeci_distress_vram\aeci_fixed_merged
if not defined AECI_SERVICE_LORA set AECI_SERVICE_LORA=D:\Final_year_project\claude_finetune\service_recommender_v2_lora
set AECI_ASR_DEVICE=cpu
set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
set AECI_IH_CLF=models\implicit_clf_v5
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
cd /d "%AECI_OLD_DIR%"
echo ============================================================
echo  8 scripted calls through every real model (about 10-15 minutes)
echo ============================================================
python "%~dp0final_tests.py"
echo.
echo Report: %~dp0logs\final_tests.md
pause
