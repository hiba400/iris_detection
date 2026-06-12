@echo off
echo Initializing Iris Recognition System...

echo Starting Iris Recognition Backend (API Server)...
start "API Server" cmd /k "IF EXIST venv\Scripts\activate.bat (call venv\Scripts\activate.bat & echo [VENV ACTIVATED]) else (echo [NO VENV FOUND]) & echo Python version: & python --version & python api_server.py"

echo Starting Iris Recognition Frontend (HTTP Server)...
start "HTTP Server" cmd /k "IF EXIST venv\Scripts\activate.bat (call venv\Scripts\activate.bat) & python -m http.server 8000"

echo Servers are starting... Opening browser!
timeout /t 3 > nul
start http://localhost:8000
