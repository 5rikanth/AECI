@echo off
REM ============================================================
REM  AECI Conversational Agent - one-time setup in its OWN conda env
REM  Double-click, or run from PowerShell / Anaconda Prompt:
REM      .\setup_conda.bat
REM  Does not touch your base or indicconformer environments.
REM ============================================================
setlocal
cd /d "%~dp0"

set "CONDA_BAT=%USERPROFILE%\anaconda3\condabin\conda.bat"
if not exist "%CONDA_BAT%" set "CONDA_BAT=%USERPROFILE%\miniconda3\condabin\conda.bat"
if not exist "%CONDA_BAT%" (
  echo [ERROR] conda.bat not found under %USERPROFILE%\anaconda3 or miniconda3.
  echo         Open "Anaconda Prompt" and run:  conda create -n aeci_conv python=3.12 -y
  exit /b 1
)

echo.
echo === 1/4  Create environment aeci_conv (Python 3.12) if missing ===
call "%CONDA_BAT%" env list | findstr /b /c:"aeci_conv " >nul
if errorlevel 1 (
  call "%CONDA_BAT%" create -n aeci_conv python=3.12 -y
  if errorlevel 1 ( echo [ERROR] env creation failed & exit /b 1 )
) else (
  echo aeci_conv already exists - reusing it.
)

echo.
echo === 2/4  Install pinned packages (CPU PyTorch; takes several minutes) ===
call "%CONDA_BAT%" run -n aeci_conv --no-capture-output python -m pip install --upgrade pip
call "%CONDA_BAT%" run -n aeci_conv --no-capture-output python -m pip install -r requirements.txt
if errorlevel 1 ( echo [ERROR] pip install failed - see messages above & exit /b 1 )

echo.
echo === 3/4  PANNs Cnn14 weights (skipped if present) ===
call "%CONDA_BAT%" run -n aeci_conv --no-capture-output python -c "import os,urllib.request as u; d=os.path.join(os.path.expanduser('~'),'panns_data'); os.makedirs(d,exist_ok=True); f=[('Cnn14_mAP=0.431.pth','https://zenodo.org/record/3987831/files/Cnn14_mAP%%3D0.431.pth?download=1'),('class_labels_indices.csv','https://storage.googleapis.com/us_audioset/youtube_corpus/v1/csv/class_labels_indices.csv')]; [ (print('present:',n) if os.path.exists(os.path.join(d,n)) else (print('downloading',n), u.urlretrieve(url, os.path.join(d,n)))) for n,url in f ]"

echo.
echo === 4/4  Whisper small.en speech model (downloads once) ===
call "%CONDA_BAT%" run -n aeci_conv --no-capture-output python -c "from faster_whisper import WhisperModel; WhisperModel('small.en', device='cpu', compute_type='int8'); print('ASR model ready')"

echo.
echo === Import check ===
call "%CONDA_BAT%" run -n aeci_conv --no-capture-output python -c "import numpy, librosa, torch, torchlibrosa, faster_whisper, silero_vad, pyttsx3, peft, transformers, streamlit, sounddevice, soundfile, onnxruntime; print('numpy', numpy.__version__, '| torch', torch.__version__, '| ALL IMPORTS OK')"

echo.
echo Setup finished. Start the dashboard with:  run_conda.bat
echo NOTE: set services.model.adapter_path in config\default.yaml to your LoRA folder,
echo       or switch the service model off in the dashboard sidebar.
endlocal
