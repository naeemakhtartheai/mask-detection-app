@echo off
REM One-click setup and launch for Windows: starts the API and the web app
cd /d "%~dp0"
where node >nul 2>nul || (echo Node.js is required: https://nodejs.org & pause & exit /b 1)
if not exist backend\venv (
  py -3.12 -m venv backend\venv 2>nul || python -m venv backend\venv
)
backend\venv\Scripts\python -m pip install --upgrade pip
backend\venv\Scripts\pip install -r backend\requirements.txt || (echo Installation failed. & pause & exit /b 1)
start "MaskSense API" /D "%~dp0backend" cmd /k venv\Scripts\python app.py
cd frontend
call npm install
call npm start
