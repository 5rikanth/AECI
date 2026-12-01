@echo off
cd /d "%~dp0"
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" indicconformer
echo === 1.5B judge (cached) === > eval_data\ih_llm.log
python tools\eval_implicit_help.py --llm >> eval_data\ih_llm.log 2>&1
echo === 3B judge === >> eval_data\ih_llm.log
python tools\eval_implicit_help.py --llm --model Qwen/Qwen2.5-3B-Instruct >> eval_data\ih_llm.log 2>&1
echo === done === >> eval_data\ih_llm.log
exit
