@echo off
REM Used by start_all.bat. Starts one bot (us or crypto) and tries again every minute while there is no connection.
REM It retries only connection problems: a failed paper-account check stops here.
set TEE_MARKET=%1
:again
call "%~dp0start_engine.bat"
if not "%ERRORLEVEL%"=="3" goto done
echo No connection to Alpaca yet. Trying again in one minute...
ping -n 61 127.0.0.1 >nul
goto again
:done
echo.
echo This bot is not running in this window. You can close it.
