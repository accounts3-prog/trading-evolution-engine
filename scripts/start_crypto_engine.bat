@echo off
REM Start the CRYPTO paper-trading engine (24/7). Runs alongside the stock bot.
set TEE_MARKET=crypto
call "%~dp0start_engine.bat"
