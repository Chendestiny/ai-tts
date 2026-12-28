@echo off
chcp 65001 >nul
setlocal
rem Windows training entry: forwards to main.py train (auto-selects CPU / GPU venv).
rem Example: train.cmd --data-dir data\voice --exp-name myvoice --device gpu
rem          train.cmd --exp-name myvoice --device cpu --epochs-s2 2 --epochs-s1 2
where python >nul 2>nul
if errorlevel 1 (
  echo ERROR: python not found in PATH. Install Python 3.11 first.
  exit /b 1
)
python "%~dp0main.py" train %*