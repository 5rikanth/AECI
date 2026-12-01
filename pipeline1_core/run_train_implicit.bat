@echo off
cd /d "%~dp0"
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" indicconformer
echo === train roberta-base === > eval_data\ih_train.log
python tools\train_implicit_clf.py --model roberta-base --epochs 3 >> eval_data\ih_train.log 2>&1
echo === done === >> eval_data\ih_train.log
exit
