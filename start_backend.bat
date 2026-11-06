@echo off
setlocal
chcp 65001 >nul
title Research Agent Backend (port 8001)

set "ROOT=%~dp0"
set "BACKEND=%ROOT%backend"
set "PYTHON=%ROOT%.venv\Scripts\python.exe"

if not exist "%PYTHON%" (
    echo [ERROR] Python venv not found:
    echo         %PYTHON%
    echo Run setup first, or create the venv at D:\bb\.venv.
    pause
    exit /b 1
)

if not exist "%BACKEND%\run.py" (
    echo [ERROR] backend\run.py not found:
    echo         %BACKEND%\run.py
    pause
    exit /b 1
)

rem Stop an existing backend that is still listening on port 8001.
for /f "tokens=5" %%P in ('netstat -ano ^| findstr ":8001" ^| findstr "LISTENING"') do (
    echo [INFO] Stopping existing process on port 8001 ^(PID %%P^) ...
    taskkill /PID %%P /F >nul 2>&1
)

cd /d "%BACKEND%"

echo.
echo ============================================
echo  Research Agent backend
echo  URL: http://127.0.0.1:8001/
echo  Stop with Ctrl+C
echo ============================================
echo.

"%PYTHON%" run.py

set "EXIT_CODE=%ERRORLEVEL%"
echo.
echo [INFO] Backend exited with code %EXIT_CODE%.
pause
exit /b %EXIT_CODE%
