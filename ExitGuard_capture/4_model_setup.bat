@echo off
chcp 65001 > nul
title ExitGuard - put the detection model on the Pis
cd /d "%~dp0"
echo Copies an ONNX model to ~/models on each Pi and installs onnxruntime + opencv there (first time only).
echo The Pis need internet for the first install. Do this BEFORE going to the car park.
echo.
set CAP_MODEL_PATH=
set CAP_T=
set /p CAP_MODEL_PATH=ONNX file on this laptop (drag the file here, then Enter):
set /p CAP_T=Cameras (names in pis.txt, e.g. A B) [all]:
python setup_model.py
echo.
pause
