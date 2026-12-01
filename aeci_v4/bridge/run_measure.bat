@echo off
REM Phase 0: time one scripted call through the OLDER pipeline (real model) and record the GPU peak.
REM Run in the OLDER environment (indicconformer). Add --no-qgen to measure without the model-written-question step.
if not defined AECI_OLD_DIR set AECI_OLD_DIR=D:\aeci_distress_vram\aeci_fixed_merged
if not defined AECI_SERVICE_LORA set AECI_SERVICE_LORA=D:\Final_year_project\claude_finetune\service_recommender_v2_lora
set AECI_ASR_DEVICE=cpu
set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
set AECI_IH_CLF=models\implicit_clf_v5
if not exist "%AECI_OLD_DIR%\aeci_pipeline.py" (
  echo.
  echo ERROR: older project not found at %AECI_OLD_DIR%
  echo Set the real folder first, for example:  set AECI_OLD_DIR=E:\path\to\aeci_fixed_merged
  exit /b 1
)
cd /d "%AECI_OLD_DIR%"
python "%~dp0measure_turn_latency.py" %*
