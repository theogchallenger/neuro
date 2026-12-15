@echo off
cd /d "%~dp0"
if not exist "%USERPROFILE%\.neuro\venv" (
    python -m venv "%USERPROFILE%\.neuro\venv"
)
"%USERPROFILE%\.neuro\venv\Scripts\pip.exe" install --quiet -e .
start "" http://127.0.0.1:8765
"%USERPROFILE%\.neuro\venv\Scripts\python.exe" neuro_sensory_demo.py
pause
