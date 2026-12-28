@echo off
chcp 65001 >nul
setlocal
rem Zero-shot TTS. Default CPU; add --device cuda for GPU.
rem Examples: say.cmd 一二 "你好" / say.cmd --list / say.cmd --device cuda 一二 "你好"
set "PY=%~dp0GPT-SoVITS\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" "%~dp0main.py" say %*