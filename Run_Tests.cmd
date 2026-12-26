@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set PYTHONUTF8=1
if not exist ".venv\Scripts\python.exe" goto setup
".venv\Scripts\python.exe" -c "from PySide6.QtWidgets import QApplication; import psutil, numpy, sklearn, pandas" >nul 2>nul
if not errorlevel 1 goto run
:setup
call Setup_CyberGuard.cmd
if errorlevel 1 goto fail
:run
".venv\Scripts\python.exe" run_experiments.py
if errorlevel 1 goto fail
echo Done. Open the results folder.
pause
exit /b 0
:fail
echo Tests did not complete successfully. Read the error above.
pause
exit /b 1
