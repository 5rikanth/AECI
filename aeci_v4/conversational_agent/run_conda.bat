@echo off
REM Start the AECI Conversational Agent dashboard (http://localhost:8501) in the aeci_conv env.
setlocal
cd /d "%~dp0"
set "CONDA_BAT=%USERPROFILE%\anaconda3\condabin\conda.bat"
if not exist "%CONDA_BAT%" set "CONDA_BAT=%USERPROFILE%\miniconda3\condabin\conda.bat"
set USE_TF=0
set USE_TORCH=1
set PYTHONIOENCODING=utf-8
call "%CONDA_BAT%" run -n aeci_conv --no-capture-output python -m streamlit run dashboard\app.py
endlocal
