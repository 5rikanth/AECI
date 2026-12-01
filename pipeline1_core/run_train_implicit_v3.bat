@echo off
REM Round 3 of the implicit-help classifier: extra hard negatives (pranks, pocket dials, line checks, information questions,
REM incidents near shops) + the learned-detector veto in the rules.  New model: models\implicit_clf_v3 (v1 and v2 are kept).
REM Log: eval_data\train_implicit_v3.log   (about 5-10 minutes on the RTX 3050)
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" indicconformer
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set TOKENIZERS_PARALLELISM=false
echo === generating v3 data === > eval_data\train_implicit_v3.log
python tools\gen_implicit_data.py --n 14000 --out eval_data\ih_train_v3 >> eval_data\train_implicit_v3.log 2>&1
echo === training === >> eval_data\train_implicit_v3.log
python tools\train_implicit_clf.py --data eval_data\ih_train_v3 --out models\implicit_clf_v3 --model roberta-base --epochs 3 --report eval_data\implicit_clf_v3_report.md >> eval_data\train_implicit_v3.log 2>&1
for %%M in (implicit_clf_v3 implicit_clf_v2 implicit_clf) do (
  echo === rules+learned %%M : challenge v3 === >> eval_data\train_implicit_v3.log
  set AECI_IH_CLF=models\%%M
  python tools\eval_implicit_help.py --data eval_data\ih_challenge_v3.json -v >> eval_data\train_implicit_v3.log 2>&1
  echo === rules+learned %%M : challenge v2 === >> eval_data\train_implicit_v3.log
  python tools\eval_implicit_help.py --data eval_data\ih_challenge_v2.json >> eval_data\train_implicit_v3.log 2>&1
  echo === rules+learned %%M : hand-written 100, English === >> eval_data\train_implicit_v3.log
  python tools\eval_implicit_help.py --lang en >> eval_data\train_implicit_v3.log 2>&1
)
echo === rules only : challenge v3 === >> eval_data\train_implicit_v3.log
set AECI_IH_CLF=off
python tools\eval_implicit_help.py --data eval_data\ih_challenge_v3.json >> eval_data\train_implicit_v3.log 2>&1
echo === tests === >> eval_data\train_implicit_v3.log
set AECI_IH_CLF=models\implicit_clf_v3
python -m pytest tests -q -k "implicit or followup or learned or real_call or call_flow" >> eval_data\train_implicit_v3.log 2>&1
echo === done === >> eval_data\train_implicit_v3.log
exit
