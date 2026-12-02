@echo off
chcp 65001 > nul
title ExitGuard manual capture (SPACE = photo, q = quit)
cd /d "%~dp0"
set CAP_ROOT=%~dp0dataset
set CAP_S=
set CAP_T=
set CAP_V=
set CAP_TAG=
set /p CAP_S=Session name (letters/numbers, e.g. s01):
set /p CAP_T=Cameras (A B RGB) [A B RGB]:
set /p CAP_V=Record video too? (y/n) [y]:
set /p CAP_TAG=Memo (scene, seats, people, light):
python manual.py
echo.
pause
