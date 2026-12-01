@echo off
REM Round 2 of the implicit-help classifier: wider data, label-overlap fix, hard negatives.
REM Writes the NEW model to models\implicit_clf_v2 (the first model in models\implicit_clf is kept).
REM Takes roughly 1-1.5 hours on the RTX 3050. Log: eval_data\train_implicit_v2.log
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" indicconformer
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set TOKENIZERS_PARALLELISM=false
echo === generating v2 data === > eval_data\train_implicit_v2.log
python tools\gen_implicit_data.py --n 14000 --out eval_data\ih_train_v2 >> eval_data\train_implicit_v2.log 2>&1
echo === training === >> eval_data\train_implicit_v2.log
python tools\train_implicit_clf.py --data eval_data\ih_train_v2 --out models\implicit_clf_v2 --model roberta-base --epochs 3 --report eval_data\implicit_clf_v2_report.md >> eval_data\train_implicit_v2.log 2>&1
echo === rules+learned on hand-written 100 (v2 model) === >> eval_data\train_implicit_v2.log
set AECI_IH_CLF=models\implicit_clf_v2
python tools\eval_implicit_help.py --lang en >> eval_data\train_implicit_v2.log 2>&1
echo === rules+learned on challenge set (v2 model) === >> eval_data\train_implicit_v2.log
python tools\eval_implicit_help.py --data eval_data\ih_challenge_v2.json -v >> eval_data\train_implicit_v2.log 2>&1
echo === rules+learned on challenge set (v1 model) === >> eval_data\train_implicit_v2.log
set AECI_IH_CLF=models\implicit_clf
python tools\eval_implicit_help.py --data eval_data\ih_challenge_v2.json -v >> eval_data\train_implicit_v2.log 2>&1
echo === rules only on challenge set === >> eval_data\train_implicit_v2.log
set AECI_IH_CLF=off
python tools\eval_implicit_help.py --data eval_data\ih_challenge_v2.json >> eval_data\train_implicit_v2.log 2>&1
echo === done === >> eval_data\train_implicit_v2.log
exit
