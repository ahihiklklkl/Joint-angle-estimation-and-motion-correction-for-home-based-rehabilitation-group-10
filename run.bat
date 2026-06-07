@echo off
echo Rehabilitation Monitor
echo ----------------------
echo.

:: Check if venv exists
if not exist "venv\Scripts\activate.bat" (
    echo Creating virtual environment...
    python -m venv venv
    if errorlevel 1 (
        echo ERROR: Python not found. Install Python 3.8-3.11 from python.org
        pause
        exit /b 1
    )
)

:: Activate and install deps
call venv\Scripts\activate.bat
pip install -r requirements.txt --quiet

echo Starting squat mode. Press H for instructions.
echo.
python rehab_monitor.py --exercise squat %*
pause
