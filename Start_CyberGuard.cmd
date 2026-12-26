@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" goto setup
".venv\Scripts\python.exe" -c "from PySide6.QtWidgets import QApplication; import psutil, numpy, sklearn, pandas" >nul 2>nul
if not errorlevel 1 goto launch
:setup
call Setup_CyberGuard.cmd
if errorlevel 1 goto fail
:launch
".venv\Scripts\python.exe" main.py
if errorlevel 1 goto fail
exit /b 0
:fail
pause
exit /b 1
