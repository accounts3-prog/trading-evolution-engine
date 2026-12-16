@echo off
REM Stop starting the bots at sign-in. Bots that are running now keep running.
powershell -NoProfile -Command "$l = Join-Path ([Environment]::GetFolderPath('Startup')) 'Trading bots.lnk'; if (Test-Path $l) { Remove-Item $l }; 'Automatic start is OFF.'"
