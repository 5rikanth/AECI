@echo off
REM Starts the local bridge to the OLDER AECI project. Run it in the OLDER environment (indicconformer).
REM The older project is imported unchanged; nothing in its folder is edited.
REM Edit AECI_OLD_DIR if your folder is elsewhere.
if not defined AECI_OLD_DIR set AECI_OLD_DIR=D:\aeci_distress_vram\aeci_fixed_merged
if not defined AECI_SERVICE_LORA set AECI_SERVICE_LORA=D:\Final_year_project\claude_finetune\service_recommender_v2_lora
set AECI_ASR_DEVICE=cpu
set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
set AECI_IH_CLF=models\implicit_clf_v5
REM The older project's own relative paths (models\...) resolve from its folder:
if not exist "%AECI_OLD_DIR%\aeci_pipeline.py" (
  echo.
  echo ERROR: older project not found at %AECI_OLD_DIR%
  echo Set the real folder first, for example:  set AECI_OLD_DIR=E:\path\to\aeci_fixed_merged
  exit /b 1
)
cd /d "%AECI_OLD_DIR%"
echo Older project: %AECI_OLD_DIR%
echo Implicit-help model: %AECI_IH_CLF%
REM Auto-restart: if the bridge process crashes (exit code not 0), start it again, up to 5 times. The dashboard
REM reconnects by itself and rebuilds the call from the whole conversation (replay). Ctrl+C / closing stops it.
REM Every run writes bridge\logs\bridge_<time>.log (also native crashes) - send that file if something fails.
set RESTARTS=0
:run_bridge
python "%~dp0aeci_bridge.py" --warmup %*
set CODE=%ERRORLEVEL%
if "%CODE%"=="0" goto bridge_end
set /a RESTARTS+=1
echo.
echo [run_bridge] the bridge STOPPED with exit code %CODE% - see the newest file in %~dp0logs
if %RESTARTS% GTR 5 goto bridge_give_up
echo [run_bridge] restarting in 5 seconds (restart %RESTARTS% of 5) ...
timeout /t 5 /nobreak >nul
goto run_bridge
:bridge_give_up
echo [run_bridge] stopped after 5 restarts. Close other programs (Chrome, Ollama, Docker) and run start_aeci.bat again.
:bridge_end
