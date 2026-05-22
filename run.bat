@echo off
REM ─────────────────────────────────────────────────
REM Procedural Terrain Engine — Windows quick start
REM ─────────────────────────────────────────────────

echo.
echo ╔══════════════════════════════════════╗
echo ║   PROCEDURAL TERRAIN ENGINE v1.0    ║
echo ╚══════════════════════════════════════╝
echo.

where python >nul 2>nul
if %ERRORLEVEL% neq 0 (
    echo ERROR: python not found. Install Python 3.9+ and add to PATH.
    pause
    exit /b 1
)

set SCRIPT_DIR=%~dp0
set VENV_DIR=%SCRIPT_DIR%.venv

if not exist "%VENV_DIR%" (
    echo Creating virtual environment...
    python -m venv "%VENV_DIR%"
)

call "%VENV_DIR%\Scripts\activate.bat"
echo Virtual environment activated.

echo Installing dependencies...
pip install --quiet --upgrade pip
pip install --quiet -r "%SCRIPT_DIR%requirements.txt"
echo Dependencies installed.

cd "%SCRIPT_DIR%backend"

REM Kill any stale instance on port 8000
for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":8000"') do (
    taskkill /F /PID %%a >nul 2>nul
)

timeout /t 1 /nobreak >nul

echo.
echo Backend starting at http://localhost:8000
echo Open frontend: %SCRIPT_DIR%frontend\index.html
echo.
echo Press Ctrl+C to stop.
echo.

uvicorn main:app --host 0.0.0.0 --port 8000 --reload
pause
