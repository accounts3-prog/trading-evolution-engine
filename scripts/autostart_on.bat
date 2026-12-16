@echo off
REM Start both bots and the dashboard at every Windows sign-in (a shortcut in your Startup folder).
set "TARGET=%~dp0start_all.bat"
powershell -NoProfile -Command "$l = Join-Path ([Environment]::GetFolderPath('Startup')) 'Trading bots.lnk'; $s = (New-Object -ComObject WScript.Shell).CreateShortcut($l); $s.TargetPath = $env:TARGET; $s.WindowStyle = 7; $s.Save(); if (Test-Path $l) { 'Automatic start is ON.' } else { 'Could not turn it on.'; exit 1 }"
