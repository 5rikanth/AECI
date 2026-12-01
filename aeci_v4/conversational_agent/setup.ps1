# One-time setup: virtual environment, dependencies, test data.
# Run from the project folder:  powershell -ExecutionPolicy Bypass -File .\setup.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Test-Path .venv)) { py -3.12 -m venv .venv }
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# PANNs Cnn14 weights (327 MB) - skipped if already present in %USERPROFILE%\panns_data
$panns = Join-Path $env:USERPROFILE "panns_data"
New-Item -ItemType Directory -Force $panns | Out-Null
if (-not (Test-Path "$panns\Cnn14_mAP=0.431.pth")) {
    Invoke-WebRequest "https://zenodo.org/record/3987831/files/Cnn14_mAP%3D0.431.pth?download=1" -OutFile "$panns\Cnn14_mAP=0.431.pth"
}
if (-not (Test-Path "$panns\class_labels_indices.csv")) {
    Invoke-WebRequest "https://storage.googleapis.com/us_audioset/youtube_corpus/v1/csv/class_labels_indices.csv" -OutFile "$panns\class_labels_indices.csv"
}

# faster-whisper small.en (~480 MB, downloaded once into the Hugging Face cache)
.\.venv\Scripts\python.exe -c "from faster_whisper import WhisperModel; WhisperModel('small.en', device='cpu', compute_type='int8'); print('ASR model ready')"

# Test audio: ESC-50 (~600 MB) + Wikimedia Commons clips + speech/event mixtures
New-Item -ItemType Directory -Force data\downloads, data\esc50_extract | Out-Null
if (-not (Test-Path data\esc50_extract\ESC-50-master)) {
    Invoke-WebRequest "https://github.com/karoldvl/ESC-50/archive/refs/heads/master.zip" -OutFile data\downloads\ESC-50-master.zip
    Expand-Archive data\downloads\ESC-50-master.zip -DestinationPath data\esc50_extract
}
.\.venv\Scripts\python.exe tools\fetch_test_audio.py
.\.venv\Scripts\python.exe tools\make_mixtures.py
Write-Host "Setup complete."
