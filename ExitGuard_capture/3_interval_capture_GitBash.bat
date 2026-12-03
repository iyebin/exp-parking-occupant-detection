@echo off
chcp 65001 > nul
title ExitGuard interval capture
cd /d "%~dp0"
if not exist "C:\Program Files\Git\bin\bash.exe" (echo Git for Windows is needed for this one: https://git-scm.com  -- or use "2_manual_capture.bat". & pause & exit /b 1)
set CAP_ROOT=%~dp0dataset
set /p S=Session name (letters/numbers, e.g. s01):
set /p SEC=Seconds (0 = photos only, 30 photos) [60]:
if "%SEC%"=="" set SEC=60
set /p EVERY=Photo interval seconds (0 = no photos) [1.0]:
if "%EVERY%"=="" set EVERY=1.0
set /p T=Cameras (names in pis.txt, e.g. A B) [all]:
set /p TAG=Memo (scene, seats, people, light):
echo -- Exposure (Enter = auto). Dark car park: fps 15, exposure 66666, gain 4, awb lock
set /p FPS=FPS [30]:
if "%FPS%"=="" set FPS=30
set /p EXP=Exposure us (0 = auto) [0]:
if "%EXP%"=="" set EXP=0
set /p GAIN=Gain (0 = auto) [0]:
if "%GAIN%"=="" set GAIN=0
set /p AWB=White balance (auto / lock / r,b) [auto]:
if "%AWB%"=="" set AWB=auto
set /p MODEL=Live detection model in ~/models on the Pi (Enter = none, e.g. v4_E2_640x192.onnx):
set /p CONF=Detection score threshold [0.45]:
if "%CONF%"=="" set CONF=0.45
"C:\Program Files\Git\bin\bash.exe" -lc "cd \"$(cygpath '%~dp0')\" && CAP_ROOT=\"$(cygpath '%CAP_ROOT%')\" CAP_FPS='%FPS%' CAP_EXP='%EXP%' CAP_GAIN='%GAIN%' CAP_AWB='%AWB%' CAP_MODEL='%MODEL%' CAP_CONF='%CONF%' bash collect.sh '%S%' '%SEC%' '%EVERY%' '%T%' '%TAG%'"
echo.
pause
