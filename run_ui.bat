@echo off
echo ========================================
echo Pedestrian Detection System - UI Launcher
echo ========================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python 3.8+ and try again
    pause
    exit /b 1
)

REM Check if virtual environment exists
if exist ".venv\Scripts\activate.bat" (
    echo Activating virtual environment...
    call .venv\Scripts\activate.bat
) else (
    echo WARNING: Virtual environment not found
    echo Consider creating one with: python -m venv .venv
)

REM Check if requirements are installed
echo Checking dependencies...
python -c "import streamlit, plotly" >nul 2>&1
if errorlevel 1 (
    echo Installing dependencies...
    pip install -r requirements.txt
    if errorlevel 1 (
        echo ERROR: Failed to install dependencies
        pause
        exit /b 1
    )
)

REM Check if demo data exists
if not exist "data\models" (
    echo Demo data not found. Running demo setup...
    python demo_setup.py
    if errorlevel 1 (
        echo WARNING: Demo setup failed, but continuing...
    )
)

echo.
echo Starting Streamlit UI...
echo The web interface will open in your browser.
echo Press Ctrl+C to stop the server.
echo.

REM Launch the UI
python run_ui.py

pause
