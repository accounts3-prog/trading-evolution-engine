@echo off
REM Crypto dashboard on http://localhost:8502 (the stock dashboard uses 8501).
set TEE_MARKET=crypto
set STREAMLIT_SERVER_PORT=8502
call "%~dp0start_dashboard.bat" %1
