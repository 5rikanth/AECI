@echo off
cd /d "%~dp0"
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" indicconformer
python tools\make_submission_zip.py > eval_data\zip_run.log 2>&1
exit
