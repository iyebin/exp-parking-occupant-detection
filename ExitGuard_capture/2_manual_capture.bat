@echo off
chcp 65001 > nul
title ExitGuard manual capture (SPACE = photo, q = quit)
cd /d "%~dp0"
set CAP_ROOT=%~dp0dataset
set CAP_S=
set CAP_T=
set CAP_V=
set CAP_TAG=
set CAP_FPS=
set CAP_EXP=
set CAP_GAIN=
set CAP_AWB=
set CAP_MODEL=
set CAP_CONF=
set /p CAP_S=Session name (letters/numbers, e.g. s01):
set /p CAP_T=Cameras (names in pis.txt, e.g. A B) [all]:
set /p CAP_V=Record video too? (y/n) [y]:
set /p CAP_TAG=Memo (scene, seats, people, light):
echo.
echo -- Exposure (Enter = auto). Dark car park: fps 15, exposure 66666, gain 4, awb lock
echo    Exposure in steps of 8333 avoids light flicker: 25000 33333 50000 66666 83333
set /p CAP_FPS=FPS [30]:
set /p CAP_EXP=Exposure us (0 = auto) [0]:
set /p CAP_GAIN=Gain (0 = auto) [0]:
set /p CAP_AWB=White balance (auto / lock / r,b) [auto]:
echo.
echo -- Live detection (run "4_model_setup.bat" once first). Enter = no detection
set /p CAP_MODEL=Model file in ~/models on the Pi (e.g. v4_E2_640x192.onnx):
set /p CAP_CONF=Detection score threshold [0.45]:
python manual.py
echo.
pause
