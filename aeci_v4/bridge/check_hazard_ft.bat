@echo off
title AECI v4 - check fine-tuned PANNs
cd /d "%~dp0"
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" indicconformer
set PYTHONIOENCODING=utf-8
python check_hazard_ft.py
echo.
echo Results: %~dp0logs\hazard_ft_check.md
pause
