@echo off
cd /d "%~dp0"
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" indicconformer
echo === gpu === > eval_data\checks.log
nvidia-smi --query-gpu=name,memory.used,memory.total,driver_version --format=csv >> eval_data\checks.log 2>&1
echo === pytest full === >> eval_data\checks.log
python -m pytest tests -q -p no:cacheprovider >> eval_data\checks.log 2>&1
echo === done === >> eval_data\checks.log
exit
