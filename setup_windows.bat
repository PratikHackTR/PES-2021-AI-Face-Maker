@echo off
chcp 65001 >nul
echo ================================================
echo  PESFaceMaker — Windows Environment Setup
echo ================================================
if not exist ".venv" (
    echo [1/3] Creating Python virtual environment (.venv)...
    python -m venv .venv
)
echo [2/3] Installing GUI & core dependencies...
call ".venv\Scripts\python.exe" -m pip install --upgrade pip
call ".venv\Scripts\python.exe" -m pip install -r requirements.txt
if not exist "config.json" (
    echo [3/3] Creating config.json from config.example.json...
    copy /Y "config.example.json" "config.json" >nul
)
echo.
echo Setup complete! Run run_gui.bat to launch PESFaceMaker.
pause
