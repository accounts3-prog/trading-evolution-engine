@echo off
REM Start the dashboard. Pass "simulation" as the first argument to view the simulator database.
set VENV=%USERPROFILE%\.venvs\tee
set MODE=%1
if "%MODE%"=="" set MODE=paper
cd /d "%~dp0\.."
"%VENV%\Scripts\python.exe" -m streamlit run dashboard\app.py -- --mode %MODE%
