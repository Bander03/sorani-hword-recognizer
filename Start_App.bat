@echo off
rem ===========================================================================
rem  Sorani-HWord Recognizer - double-click to start the web application.
rem  1. finds Python (project .venv, Anaconda/Miniconda, or python on PATH)
rem  2. offers to install missing packages into a private .venv folder
rem  3. downloads missing or damaged weight files and checks all three
rem  4. starts the server and opens http://127.0.0.1:7860 in your browser
rem ===========================================================================
setlocal
title Sorani-HWord Recognizer
cd /d "%~dp0"
echo.
echo  Sorani-HWord Recognizer
echo  -----------------------

set "PY="
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if not defined PY for %%D in ("%ProgramData%\Anaconda3" "%USERPROFILE%\anaconda3" "%LOCALAPPDATA%\anaconda3" "%ProgramData%\miniconda3" "%USERPROFILE%\miniconda3" "%LOCALAPPDATA%\miniconda3") do (
  if not defined PY if exist "%%~D\python.exe" (
    call "%%~D\Scripts\activate.bat" "%%~D" >nul 2>&1
    set "PY=%%~D\python.exe"
  )
)
if not defined PY (
  python -c "import sys" >nul 2>&1 && set "PY=python"
)
if not defined PY (
  echo  Python was not found. Install Python 3.10 or newer from https://www.python.org
  echo  ^(tick "Add python.exe to PATH"^) or Anaconda, then double-click this file again.
  pause
  exit /b 1
)
echo  Python: %PY%

"%PY%" -c "import torch, torchvision, cv2, flask, rapidfuzz" >nul 2>&1
if errorlevel 1 goto install
goto weights

:install
echo.
echo  Some required packages are missing ^(PyTorch, OpenCV, Flask, RapidFuzz^).
choice /C YN /M " Install them now into a private folder .venv (download of about 1 GB)"
if errorlevel 2 (
  echo  Nothing was installed. The app cannot start without these packages.
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" "%PY%" -m venv .venv || goto failed
".venv\Scripts\python.exe" -m pip install --upgrade pip || goto failed
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto failed
set "PY=.venv\Scripts\python.exe"

:weights
echo.
echo  Checking the trained weights ...
"%PY%" tools\download_weights.py || goto failed

:run
set "OPEN=--open"
if defined NO_BROWSER set "OPEN="
echo.
"%PY%" app.py %OPEN% %*
if errorlevel 1 goto failed
exit /b 0

:failed
echo.
echo  Something went wrong - see the messages above.
pause
exit /b 1
