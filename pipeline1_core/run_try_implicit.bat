@echo off
cd /d "%~dp0"
call conda activate indicconformer
python try_implicit.py %*
pause
