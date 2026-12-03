@echo off
chcp 65001 > nul
title ExitGuard capture - first setup
cd /d "%~dp0"
if not exist pis.txt (echo pis.txt not found. It lists the Pi addresses, e.g. A=10.24.111.82 & pause & exit /b 1)
echo Pi addresses (from pis.txt):
findstr /r "^[A-Za-z][A-Za-z0-9]*=" pis.txt
echo.
echo == 1/3 Python check
where python >nul 2>nul || (echo Python not found. Install Python 3 from python.org with "Add python.exe to PATH" checked, then run this again. & pause & exit /b 1)
python --version
echo.
echo == 2/3 Install opencv-python, numpy
python -m pip install --upgrade opencv-python numpy
echo.
echo == 3/3 SSH key for the Pis
where ssh >nul 2>nul || (echo ssh not found. Windows Settings - Apps - Optional features - add "OpenSSH Client". & pause & exit /b 1)
if not exist "%USERPROFILE%\.ssh" mkdir "%USERPROFILE%\.ssh"
if not exist "%USERPROFILE%\.ssh\id_ed25519" ssh-keygen -q -t ed25519 -N "" -f "%USERPROFILE%\.ssh\id_ed25519"
echo Each Pi asks for its password once (user: linux). Type it and press Enter (nothing shows while typing).
for /f "usebackq tokens=1,2 delims== " %%a in (`findstr /r "^[A-Za-z][A-Za-z0-9]*=" pis.txt`) do (
  echo -- %%a %%b
  type "%USERPROFILE%\.ssh\id_ed25519.pub" | ssh -o StrictHostKeyChecking=accept-new -o ConnectTimeout=5 linux@%%b "mkdir -p ~/.ssh && chmod 700 ~/.ssh && cat >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys && echo '   key added on' $(hostname)"
)
echo.
echo == Check (each Pi should print OK and its host name without asking a password)
for /f "usebackq tokens=1,2 delims== " %%a in (`findstr /r "^[A-Za-z][A-Za-z0-9]*=" pis.txt`) do (
  ssh -o BatchMode=yes -o ConnectTimeout=5 linux@%%b "echo '   OK %%a' $(hostname)" || echo    FAIL %%a %%b
)
echo.
echo Done. Use "2_manual_capture.bat" from now on.
pause
