@echo off
cd /d "%~dp0"
if not exist .venv\installed.txt (
  python -m venv .venv && .venv\Scripts\python -m pip install -r requirements.txt && echo ok> .venv\installed.txt || goto :fail
)
if exist data\private\statement_1\train (
  if not exist build\model.pkl (.venv\Scripts\python train.py data\private\statement_1 || goto :fail)
) else (
  if not exist build\model_sample.pkl (.venv\Scripts\python make_sample.py && .venv\Scripts\python train.py data\sample --feeder-days 12000 || goto :fail)
)
echo Open http://127.0.0.1:8001  (the logins are printed below)
.venv\Scripts\python -m uvicorn app:app --port 8001
goto :eof
:fail
echo Setup failed. See the message above.
pause
