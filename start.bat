@echo off
setlocal
title Fraud Sentinel
cd /d "%~dp0"

echo.
echo  ==============================================
echo     Fraud Sentinel - credit card fraud detection
echo  ==============================================
echo.

rem ---- 1. find Python ----------------------------------------------------
set "PY="
where python >nul 2>nul && set "PY=python"
if not defined PY (where py >nul 2>nul && set "PY=py -3")
if not defined PY (
  echo [!] Python was not found. Install it from https://www.python.org/downloads/
  echo     and tick "Add python.exe to PATH" during setup.
  pause
  exit /b 1
)
%PY% --version

rem ---- 2. install packages only if something is missing -------------------
%PY% -c "import flask, pandas, numpy, joblib" >nul 2>nul
if errorlevel 1 (
  echo.
  echo [1/3] Installing required packages - first time only ...
  %PY% -m pip install --upgrade pip
  %PY% -m pip install flask pandas numpy joblib matplotlib
  %PY% -m pip install scikit-learn imbalanced-learn xgboost
  echo     ^(If scikit-learn or xgboost is blocked on this PC, that's fine: the app uses its built-in numpy engine.^)
) else (
  echo [1/3] Packages already installed.
)

rem ---- 3. train once -------------------------------------------------------
if not exist "models\best_model.joblib" (
  echo.
  echo [2/3] Training the model - about 1 minute ...
  %PY% main.py
  if errorlevel 1 (
    echo [!] Training failed. See the message above.
    pause
    exit /b 1
  )
) else (
  echo [2/3] Model found.
)

rem ---- 4. start the app and open the browser ------------------------------
echo.
echo [3/3] Starting the web app at http://127.0.0.1:5000
echo       Sign in:  admin / Admin@123     or     analyst / Analyst@123
echo       Keep this window open. Press Ctrl+C to stop.
echo.
start "" cmd /c "timeout /t 4 >nul & start http://127.0.0.1:5000"
%PY% run.py --demo
pause
