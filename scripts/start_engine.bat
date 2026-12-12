@echo off
REM Start the paper-trading engine. Edit VENV if you created the virtualenv elsewhere.
set VENV=%USERPROFILE%\.venvs\tee
cd /d "%~dp0\.."
"%VENV%\Scripts\python.exe" main.py check || (echo Paper verification failed - not starting. & exit /b 1)
"%VENV%\Scripts\python.exe" main.py run
