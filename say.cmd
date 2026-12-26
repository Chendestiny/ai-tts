@echo off
chcp 65001 >nul
rem Say a line with a character voice (GPT-SoVITS zero-shot, CPU). Wrapper for test\say.py
rem Examples:  say.cmd <voice> "<text>"   /   say.cmd --list   /   say.cmd "<natural sentence with voice + text>"
"%~dp0GPT-SoVITS\.venv\Scripts\python.exe" "%~dp0test\say.py" %*