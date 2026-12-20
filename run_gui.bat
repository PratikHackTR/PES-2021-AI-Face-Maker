@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m gui.main
) else (
    "C:\Users\BurakPH\AppData\Roaming\uv\python\cpython-3.11.16-windows-x86_64-none\python.exe" -m gui.main
)
pause
