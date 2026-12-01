@echo off
cd /d "%~dp0"
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" indicconformer
set PYTHONIOENCODING=utf-8
echo === rules + learned, all languages === > eval_data\ih_combined.log
python tools\eval_implicit_help.py >> eval_data\ih_combined.log 2>&1
echo === rules + learned, English only === >> eval_data\ih_combined.log
python tools\eval_implicit_help.py --lang en >> eval_data\ih_combined.log 2>&1
echo === rules only, English only === >> eval_data\ih_combined.log
set AECI_IH_CLF=off
python tools\eval_implicit_help.py --lang en >> eval_data\ih_combined.log 2>&1
echo === tests === >> eval_data\ih_combined.log
python -m pytest tests\test_implicit_learned.py tests\test_implicit_help.py tests\test_real_call_pizza_dv.py tests\test_real_call_calgary.py tests\test_false_emergency.py tests\test_followup.py -q -p no:cacheprovider >> eval_data\ih_combined.log 2>&1
echo === done === >> eval_data\ih_combined.log
exit
