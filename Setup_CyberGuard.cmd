@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if exist ".venv\Scripts\python.exe" goto install
echo Creating Python virtual environment...
where py >nul 2>nul
if errorlevel 1 goto python_fallback
py -3.12 -m venv .venv
if not errorlevel 1 goto install
py -3.13 -m venv .venv
if not errorlevel 1 goto install
:python_fallback
python -m venv .venv
if errorlevel 1 goto fail
:install
echo Installing required packages. Internet connection is required.
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto fail
echo Setup complete.
exit /b 0
:fail
echo Setup failed. Check Python, internet connection and write permissions.
exit /b 1
