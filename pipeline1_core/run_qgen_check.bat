@echo off
cd /d "%~dp0"
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" indicconformer
echo === tests === > eval_data\qgen_run.log
python -m pytest tests\test_question_generator.py tests\test_pretext_yes.py tests\test_question_planner.py tests\test_false_emergency.py -q -p no:cacheprovider >> eval_data\qgen_run.log 2>&1
echo === real model === >> eval_data\qgen_run.log
python tools\eval_question_generator.py >> eval_data\qgen_run.log 2>&1
echo === done === >> eval_data\qgen_run.log
exit
