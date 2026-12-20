@echo off
chcp 65001 >nul
echo ================================================
echo  Building PESFaceMaker_Setup.exe (PyInstaller)
echo ================================================
set PY=.venv\Scripts\python.exe
if not exist "%PY%" set PY=python

"%PY%" -m pip show pyinstaller >nul 2>&1
if errorlevel 1 (
    echo Installing PyInstaller...
    "%PY%" -m pip install pyinstaller
)

"%PY%" -m PyInstaller --noconfirm --clean --onefile --windowed --uac-admin ^
    --name PESFaceMaker_Setup ^
    --icon assets/app_icon.ico ^
    --add-data "assets/app_icon.ico;assets" ^
    --add-data "assets/app_icon.png;assets" ^
    --paths installer ^
    installer/setup_gui.py

if errorlevel 1 (
    echo Build FAILED!
    exit /b 1
)
echo.
echo Build succeeded: dist\PESFaceMaker_Setup.exe
