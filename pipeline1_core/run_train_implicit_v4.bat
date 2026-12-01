@echo off
REM Round 4: question-polarity fix in the generator ("Are you safe?"-"Yes" is reassuring, "Are you in danger?"-"Yes" is not).
REM New model: models\implicit_clf_v4 (v1, v2, v3 are kept).
REM Log: eval_data\train_implicit_v4.log   (about 5-10 minutes on the RTX 3050)
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" indicconformer
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set TOKENIZERS_PARALLELISM=false
echo === generating v4 data === > eval_data\train_implicit_v4.log
python tools\gen_implicit_data.py --n 14000 --out eval_data\ih_train_v4 >> eval_data\train_implicit_v4.log 2>&1
echo === training === >> eval_data\train_implicit_v4.log
python tools\train_implicit_clf.py --data eval_data\ih_train_v4 --out models\implicit_clf_v4 --model roberta-base --epochs 3 --report eval_data\implicit_clf_v4_report.md >> eval_data\train_implicit_v4.log 2>&1
for %%M in (implicit_clf_v4 implicit_clf_v3 implicit_clf) do (
  echo === rules+learned %%M : challenge v3 === >> eval_data\train_implicit_v4.log
  set AECI_IH_CLF=models\%%M
  python tools\eval_implicit_help.py --data eval_data\ih_challenge_v3.json -v >> eval_data\train_implicit_v4.log 2>&1
  echo === rules+learned %%M : challenge v2 === >> eval_data\train_implicit_v4.log
  python tools\eval_implicit_help.py --data eval_data\ih_challenge_v2.json >> eval_data\train_implicit_v4.log 2>&1
  echo === rules+learned %%M : hand-written 100, English === >> eval_data\train_implicit_v4.log
  python tools\eval_implicit_help.py --lang en >> eval_data\train_implicit_v4.log 2>&1
)
echo === rules only : challenge v3 === >> eval_data\train_implicit_v4.log
set AECI_IH_CLF=off
python tools\eval_implicit_help.py --data eval_data\ih_challenge_v3.json >> eval_data\train_implicit_v4.log 2>&1
echo === tests === >> eval_data\train_implicit_v4.log
set AECI_IH_CLF_TEST=models\implicit_clf_v4
python -m pytest tests -q -k "implicit or followup or learned or real_call or call_flow" >> eval_data\train_implicit_v4.log 2>&1
echo === done === >> eval_data\train_implicit_v4.log
exit
