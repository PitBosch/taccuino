@echo off
rem Taccuino installer for Windows: double-click it. Per-user, no administrator rights.
rem It runs install.ps1 from GitHub (read it at https://github.com/PitBosch/taccuino/blob/master/install.ps1).
rem The release workflow pins TACCUINO_REF to the release tag.
set "TACCUINO_REF=master"
powershell -NoProfile -ExecutionPolicy ByPass -Command "irm https://raw.githubusercontent.com/PitBosch/taccuino/%TACCUINO_REF%/install.ps1 | iex"
echo.
pause
