@echo off
setlocal
cd /d "%~dp0"
title Camera Commands Setup

where py >nul 2>nul
if %errorlevel%==0 (
    set "PY=py"
) else (
    set "PY=python"
)

echo.
echo ==========================================
echo          CAMERA COMMANDS SETUP
echo ==========================================
echo.

if not exist ".venv\Scripts\python.exe" (
    echo Creating Python virtual environment...
    %PY% -m venv .venv
    if errorlevel 1 (
        echo ERROR: Could not create the virtual environment.
        echo Install 64-bit Python 3.11, 3.12, or 3.13 and enable Add Python to PATH.
        pause
        exit /b 1
    )
)

set "VENV_PY=.venv\Scripts\python.exe"

echo Installing required packages...
"%VENV_PY%" -m pip install --upgrade pip
if errorlevel 1 (
    echo ERROR: pip could not be updated. Check your internet connection.
    pause
    exit /b 1
)
"%VENV_PY%" -m pip install -r requirements.txt
if errorlevel 1 (
    echo ERROR: Package installation failed. Check the message above.
    pause
    exit /b 1
)

if not exist "models" mkdir "models"
if not exist "models\hand_landmarker.task" (
    echo Downloading the official MediaPipe hand-tracking model...
    powershell -NoProfile -ExecutionPolicy Bypass -Command "try { Invoke-WebRequest -Uri 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task' -OutFile 'models/hand_landmarker.task' -UseBasicParsing; exit 0 } catch { Write-Host $_; exit 1 }"
    if errorlevel 1 (
        if exist "models\hand_landmarker.task" del "models\hand_landmarker.task"
        echo ERROR: Could not download the hand model.
        echo Check your internet connection, then run this file again.
        pause
        exit /b 1
    )
    if not exist "models\hand_landmarker.task" (
        echo ERROR: The hand model download did not create the expected file.
        pause
        exit /b 1
    )
)

echo.
echo Starting Camera Commands...
"%VENV_PY%" -m camera_commands.app
if errorlevel 1 (
    echo.
    echo Camera Commands closed with an error. Read the message above.
)
pause
