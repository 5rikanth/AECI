@echo off
REM One-click start for AECI v4 ENGLISH (Whisper, English only) + Pipeline 2 voice add-on.
REM  1. Finds AECI windows left running from earlier (they hold the ports and GBs of memory) and offers to stop them.
REM  2. Finds known background memory hogs (Ollama, Docker Desktop, WSL) and offers to close them. ASKS FIRST for each.
REM     Nothing else is touched: your browser, editors and documents are left alone.
REM  3. Starts the bridge (older AECI, env indicconformer), waits until it answers, then starts the dashboard (env aeci_conv).
setlocal EnableDelayedExpansion
set "ROOT=%~dp0"
set "CONDA_BAT=%USERPROFILE%\anaconda3\condabin\conda.bat"
if not exist "%CONDA_BAT%" set "CONDA_BAT=%USERPROFILE%\miniconda3\condabin\conda.bat"
if not exist "%CONDA_BAT%" (
  echo Cannot find conda.bat under %USERPROFILE%\anaconda3 or miniconda3.
  pause
  exit /b 1
)

echo.
echo === AECI v4 ENGLISH (Whisper + voice add-on, dispatcher layout) ===
echo.
echo === 1/3  AECI still running from before? ===
call :stop_port 8765 "an earlier AECI bridge"
call :stop_port 8501 "an earlier AECI dashboard"

echo.
echo === 2/3  Background programs that hold a lot of memory ===
call :stop_image "ollama app.exe" "Ollama (tray app)"
call :stop_image "ollama.exe" "Ollama model server (can hold several GB of memory)"
call :stop_image "Docker Desktop.exe" "Docker Desktop"
call :stop_wsl
echo Left alone: your browser, editors and other apps. Close heavy browser tabs yourself if memory is tight.

echo.
echo === 3/3  Starting AECI ===
if not exist "D:\aeci_distress_vram\aeci_fixed_merged\aeci_pipeline.py" if not defined AECI_OLD_DIR (
  echo WARNING: the older project was not found on D:. Plug in the SSD, or set AECI_OLD_DIR first.
)
start "AECI bridge" cmd /k "call "%CONDA_BAT%" activate indicconformer && call "%ROOT%bridge\run_bridge.bat""
echo Waiting for the bridge to load the model (up to 3 minutes)...
set /a tries=0
:wait
curl -s -o nul http://127.0.0.1:8765/health && goto bridge_up
set /a tries+=1
if !tries! geq 90 (
  echo.
  echo *** The bridge did not answer. The TRAINED MODELS are NOT running ***
  echo     ^(extractor, V2 LoRA services, implicit-help, question planner^).
  echo     Look at the "AECI bridge" window for the error ^(out of memory, missing package, ...^).
  choice /C WRN /M "W = keep waiting, R = start the dashboard on RULES ONLY anyway, N = stop here"
  if errorlevel 3 exit /b 1
  if errorlevel 2 goto start_dash
  set /a tries=0
  goto wait
)
timeout /t 2 /nobreak >nul
goto wait
:bridge_up
echo Bridge is up - trained models are running.
:start_dash
start "AECI dashboard" cmd /k "call "%ROOT%conversational_agent\run_conda.bat""
echo Dashboard starting at http://localhost:8501 . Close the old browser tab first if you had one open.
endlocal
exit /b 0


:stop_image
REM %1 = image name, %2 = description
tasklist /FI "IMAGENAME eq %~1" 2>nul | find /I "%~1" >nul || exit /b 0
choice /C YN /M "%~2 is running. Close it to free memory"
if errorlevel 2 exit /b 0
taskkill /IM "%~1" /F >nul 2>&1 && echo   closed %~1
exit /b 0

:stop_wsl
tasklist 2>nul | find /I "vmmem" >nul || exit /b 0
choice /C YN /M "WSL / Docker's Linux VM (vmmem) is using memory. Shut it down (wsl --shutdown)"
if errorlevel 2 exit /b 0
wsl --shutdown && echo   WSL shut down
exit /b 0

:stop_port
REM %1 = port, %2 = description
set "PID="
for /f "tokens=5" %%p in ('netstat -ano ^| findstr /C:":%~1 " ^| findstr /C:"LISTENING"') do set "PID=%%p"
if not defined PID exit /b 0
choice /C YN /M "Port %~1 is held by process !PID! (probably %~2 left running). Stop it"
if errorlevel 2 exit /b 0
taskkill /PID !PID! /F >nul 2>&1 && echo   stopped process !PID!
exit /b 0
