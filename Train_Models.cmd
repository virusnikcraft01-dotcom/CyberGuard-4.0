@echo off
setlocal
cd /d "%~dp0"
echo Frozen models are already included. No retraining is required.
echo Reproduction: see train_mixed.py and train_hgb32_study.py in the project.
echo If conducting a new experiment, use a separate output directory.
pause
