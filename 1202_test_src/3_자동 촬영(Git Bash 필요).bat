@echo off
chcp 65001 > nul
title ExitGuard interval capture
cd /d "%~dp0"
if not exist "C:\Program Files\Git\bin\bash.exe" (echo Git for Windows is needed for this one: https://git-scm.com  -- or use "2_수동 촬영.bat". & pause & exit /b 1)
set CAP_ROOT=%~dp0dataset
set /p S=Session name (letters/numbers, e.g. s01):
set /p SEC=Seconds (0 = photos only, 30 photos) [60]:
if "%SEC%"=="" set SEC=60
set /p EVERY=Photo interval seconds (0 = no photos) [1.0]:
if "%EVERY%"=="" set EVERY=1.0
set /p T=Cameras (A B RGB) [A B RGB]:
if "%T%"=="" set T=A B RGB
set /p TAG=Memo (scene, seats, people, light):
"C:\Program Files\Git\bin\bash.exe" -lc "cd \"$(cygpath '%~dp0')\" && CAP_ROOT=\"$(cygpath '%CAP_ROOT%')\" bash collect.sh '%S%' '%SEC%' '%EVERY%' '%T%' '%TAG%'"
echo.
pause
