@echo off
cd /d "%~dp0"
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" indicconformer
echo === install bitsandbytes === > eval_data\ih_llm3b.log
pip install -U bitsandbytes >> eval_data\ih_llm3b.log 2>&1
echo === 3B judge === >> eval_data\ih_llm3b.log
python -c "import bitsandbytes; print(\"bnb\", bitsandbytes.__version__)" >> eval_data\ih_llm3b.log 2>&1
python tools\eval_implicit_help.py --llm --model Qwen/Qwen2.5-3B-Instruct >> eval_data\ih_llm3b.log 2>&1
echo === done === >> eval_data\ih_llm3b.log
exit
