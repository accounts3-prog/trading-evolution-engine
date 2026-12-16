@echo off
REM Start both bots and the dashboard, each in its own minimised window. Safe to run again: a bot that is
REM already running is not started twice.
start "US stocks bot" /min "%~dp0start_bot_when_online.bat" us
if exist "%~dp0..\.env.crypto" start "Crypto bot" /min "%~dp0start_bot_when_online.bat" crypto
netstat -ano -p TCP | findstr /c:":8501 " | findstr LISTENING >nul && exit /b 0
set STREAMLIT_SERVER_HEADLESS=true
set STREAMLIT_SERVER_PORT=8501
start "Dashboard - http://localhost:8501" /min "%~dp0start_dashboard.bat"
exit /b 0
