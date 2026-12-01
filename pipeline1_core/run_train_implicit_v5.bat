@echo off
REM Round 5: hard negatives (information look-ups answered "No, I only need X"), hard positives (cannot-talk then denial; denial plus
REM "please send someone"), bare denial + pretext labelled "possible", and the AECI question wording ("A yes or a no is enough.").
REM New model: models\implicit_clf_v5.  models\implicit_clf (active) and implicit_clf_v4 are NOT touched. Nothing is promoted automatically.
REM Log: eval_data\train_implicit_v5.log (about 6-12 minutes on the RTX 3050).  Report: eval_data\compare_v4_v5.md
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" indicconformer
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set TOKENIZERS_PARALLELISM=false
echo === generating v5 data === > eval_data\train_implicit_v5.log
python tools\gen_implicit_data.py --n 14000 --out eval_data\ih_train_v5 >> eval_data\train_implicit_v5.log 2>&1
echo === data checks === >> eval_data\train_implicit_v5.log
python tools\check_implicit_data.py eval_data\ih_train_v5 >> eval_data\train_implicit_v5.log 2>&1
if errorlevel 1 (
  echo DATA CHECK FAILED - training skipped. See eval_data\train_implicit_v5.log
  echo DATA CHECK FAILED - training skipped >> eval_data\train_implicit_v5.log
  pause
  exit /b 1
)
echo === training === >> eval_data\train_implicit_v5.log
python tools\train_implicit_clf.py --data eval_data\ih_train_v5 --out models\implicit_clf_v5 --model roberta-base --epochs 3 --report eval_data\implicit_clf_v5_report.md >> eval_data\train_implicit_v5.log 2>&1
echo === comparison v4 vs v5 === >> eval_data\train_implicit_v5.log
python tools\compare_implicit_models.py models\implicit_clf_v4 models\implicit_clf_v5 --out eval_data\compare_v4_v5.md >> eval_data\train_implicit_v5.log 2>&1
echo === tests (v5 for the model-dependent tests) === >> eval_data\train_implicit_v5.log
set AECI_IH_CLF_TEST=models\implicit_clf_v5
python -m pytest tests -q -k "implicit or followup or learned or real_call or call_flow or service_affirmation" >> eval_data\train_implicit_v5.log 2>&1
echo === done === >> eval_data\train_implicit_v5.log
echo.
echo Finished. Read eval_data\compare_v4_v5.md (v4 vs v5 on the same hand-written sets) before deciding anything.
pause
