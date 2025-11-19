#!/bin/bash
# Setup script for RAG Q&A System (Linux/Mac)
# Installs Ollama and pulls Mistral 7B model automatically

echo "========================================"
echo "RAG Q&A System - Automated Setup"
echo "========================================"
echo ""

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "ERROR: Python 3 is not installed"
    echo "Please install Python 3.8+ from https://python.org"
    exit 1
fi

echo "[1/5] Python detected"
echo ""

# Install Python dependencies
echo "[2/5] Installing Python dependencies..."
pip3 install -r requirements.txt
if [ $? -ne 0 ]; then
    echo "ERROR: Failed to install Python dependencies"
    exit 1
fi
echo ""

# Check if Ollama is installed
echo "[3/5] Checking for Ollama..."
if ! command -v ollama &> /dev/null; then
    echo "Ollama not found. Installing Ollama..."
    echo ""
    
    # Detect OS
    if [[ "$OSTYPE" == "linux-gnu"* ]]; then
        curl -fsSL https://ollama.ai/install.sh | sh
    elif [[ "$OSTYPE" == "darwin"* ]]; then
        echo "Please download and install Ollama from:"
        echo "https://ollama.ai/download"
        echo ""
        echo "After installation, run this script again."
        exit 1
    fi
else
    echo "Ollama is already installed"
fi
echo ""

# Start Ollama service
echo "[4/5] Starting Ollama service..."
ollama serve > /dev/null 2>&1 &
sleep 3
echo ""

# Pull Mistral 7B model
echo "[5/5] Pulling Mistral 7B model (this may take a few minutes)..."
ollama pull mistral:7b
if [ $? -ne 0 ]; then
    echo "ERROR: Failed to pull Mistral model"
    echo "Make sure Ollama service is running"
    exit 1
fi
echo ""

echo "========================================"
echo "Setup Complete!"
echo "========================================"
echo ""
echo "You can now use the RAG system:"
echo ""
echo "1. Ingest documents:"
echo "   python3 simple_rag.py --ingest ./documents"
echo ""
echo "2. Ask questions:"
echo "   python3 simple_rag.py --question \"Your question\" --load-existing"
echo ""
echo "3. Run evaluation:"
echo "   python3 evaluation.py"
echo ""
