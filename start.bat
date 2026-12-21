@echo off
setlocal enabledelayedexpansion
title Football Intelligence - Quant App

REM Switch to the exact folder where this .bat file is located
cd /d "%~dp0"

REM Optional: load .env variables if present (ignores comment lines)
if exist ".env" (
    for /f "usebackq tokens=1,* delims==" %%A in (".env") do (
        set "line=%%A"
        if not "!line!"=="" if not "!line:~0,1!"=="#" (
            set "%%A=%%B"
        )
    )
)

REM Check if .venv exists
if not exist ".venv\Scripts\activate.bat" (
    echo [ERROR] Virtual environment .venv not found in this folder.
    echo Create it with: python -m venv .venv
    echo Then install dependencies: .venv\Scripts\pip install -r requirements.txt
    pause
    exit /b 1
)

REM Activate .venv and start Streamlit
call ".venv\Scripts\activate.bat"

REM Verify streamlit is available inside the venv
where streamlit >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Streamlit is not installed in .venv.
    echo Run: pip install streamlit
    pause
    exit /b 1
)

echo Starting Football Intelligence Quant App...
streamlit run app.py --server.headless false

if errorlevel 1 (
    echo.
    echo [ERROR] Streamlit exited with an error.
    pause
    exit /b %errorlevel%
)

endlocal