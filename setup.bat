@echo off
REM Setup script for RAG Q&A System
REM Installs Ollama and pulls Mistral 7B model automatically

echo ========================================
echo RAG Q&A System - Automated Setup
echo ========================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python 3.8+ from https://python.org
    pause
    exit /b 1
)

echo [1/5] Python detected
echo.

REM Install Python dependencies
echo [2/5] Installing Python dependencies...
pip install -r requirements.txt
if errorlevel 1 (
    echo ERROR: Failed to install Python dependencies
    pause
    exit /b 1
)
echo.

REM Check if Ollama is installed
echo [3/5] Checking for Ollama...
where ollama >nul 2>&1
if errorlevel 1 (
    echo Ollama not found. Installing Ollama...
    echo.
    echo Please download and install Ollama from:
    echo https://ollama.ai/download
    echo.
    echo After installation, please run this script again.
    pause
    exit /b 1
) else (
    echo Ollama is already installed
)
echo.

REM Start Ollama service
echo [4/5] Starting Ollama service...
start /B ollama serve >nul 2>&1
timeout /t 3 /nobreak >nul
echo.

REM Pull Mistral 7B model
echo [5/5] Pulling Mistral 7B model (this may take a few minutes)...
ollama pull mistral:7b
if errorlevel 1 (
    echo ERROR: Failed to pull Mistral model
    echo Make sure Ollama service is running
    pause
    exit /b 1
)
echo.

echo ========================================
echo Setup Complete!
echo ========================================
echo.
echo You can now use the RAG system:
echo.
echo 1. Ingest documents:
echo    python simple_rag.py --ingest ./documents
echo.
echo 2. Ask questions:
echo    python simple_rag.py --question "Your question" --load-existing
echo.
echo 3. Run evaluation:
echo    python evaluation.py
echo.
pause
