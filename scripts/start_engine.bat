@echo off
REM Start the paper-trading engine. Edit VENV if you created the virtualenv elsewhere.
REM Exit codes: 2 = not a paper account, 3 = no connection, 4 = already running.
setlocal
set "VENV=%USERPROFILE%\.venvs\tee"
cd /d "%~dp0\.."
"%VENV%\Scripts\python.exe" main.py check
if errorlevel 1 goto failed
"%VENV%\Scripts\python.exe" main.py run
exit /b %ERRORLEVEL%
:failed
set "CODE=%ERRORLEVEL%"
echo The check failed - not starting.
exit /b %CODE%
