@echo off
title AECI Pipeline 2 - tune the whisper cue, compare hand-set vs learned fusion, re-score RAVDESS
cd /d "%~dp0"
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" indicconformer
if errorlevel 1 (echo Could not activate the conda environment "indicconformer". & pause & exit /b 1)
set PYTHONUNBUFFERED=1
echo [1/4] Pipeline 2 on 300 CREMA-D validation clips (tuning set)
python compare\compare_pipelines.py --preset cremad_val --per-class 150 --skip-p1
if errorlevel 1 goto :fail
echo [2/4] Pipeline 2 on 300 ASVP-ESD validation clips (screams, pain, crying)
python compare\compare_pipelines.py --preset asvp_val --per-class 150 --skip-p1
if errorlevel 1 goto :fail
echo [3/4] Choosing the whisper weight (CREMA-D validation) + hand-set vs learned fusion
python compare\retune_fusion.py --tune cremad_val_150 --apply --learned
if errorlevel 1 goto :fail
echo [4/4] Re-scoring the RAVDESS comparison with the new setting (saved results, no model re-run)
python compare\compare_pipelines.py --preset ravdess --per-class 50 --skip-p1 --skip-p2
if errorlevel 1 goto :fail
echo.
echo Done.
echo   Before: work\compare\ravdess_50\report_before_retune.md
echo   After:  work\compare\ravdess_50\report.md
echo   Learned vs hand-set fusion: work\compare\learned_vs_handset_fusion.md
pause
exit /b 0
:fail
echo STOPPED WITH AN ERROR - see logs\compare_latest.log
pause
exit /b 1
