@echo off
cd /d "%~dp0"
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" indicconformer
echo === embed === > eval_data\clf_run.log
python tools\train_distress_clf.py embed --manifest eval_data\manifest.csv eval_data\manifest_cremad.csv --out eval_data\emb.npz >> eval_data\clf_run.log 2>&1
echo === eval === >> eval_data\clf_run.log
python tools\train_distress_clf.py eval --emb eval_data\emb.npz >> eval_data\clf_run.log 2>&1
echo === done === >> eval_data\clf_run.log
echo Finished. You can close this window.
pause
