# Full test suite (about 10 minutes on CPU; the end-to-end audio tests need the ASR model and Windows TTS)
Set-Location $PSScriptRoot
$env:PYTHONIOENCODING = "utf-8"
.\.venv\Scripts\python.exe -m pytest tests -rs -p no:cacheprovider
# fast subset without end-to-end audio:  .\.venv\Scripts\python.exe -m pytest tests -m "not slow"
