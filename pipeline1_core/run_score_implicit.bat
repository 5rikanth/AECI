@echo off
cd /d "%~dp0"
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" indicconformer
set PYTHONIOENCODING=utf-8
echo === score saved model === > eval_data\ih_score.log
python tools\train_implicit_clf.py --eval-only >> eval_data\ih_score.log 2>&1
echo === done === >> eval_data\ih_score.log
exit
