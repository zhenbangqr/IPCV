#!/bin/bash

echo "========================================"
echo "Pedestrian Detection System - UI Launcher"
echo "========================================"
echo

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "ERROR: Python 3 is not installed or not in PATH"
    echo "Please install Python 3.8+ and try again"
    exit 1
fi

# Check if virtual environment exists
if [ -f ".venv/bin/activate" ]; then
    echo "Activating virtual environment..."
    source .venv/bin/activate
else
    echo "WARNING: Virtual environment not found"
    echo "Consider creating one with: python3 -m venv .venv"
fi

# Check if requirements are installed
echo "Checking dependencies..."
python3 -c "import streamlit, plotly" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "Installing dependencies..."
    pip install -r requirements.txt
    if [ $? -ne 0 ]; then
        echo "ERROR: Failed to install dependencies"
        exit 1
    fi
fi

# Check if demo data exists
if [ ! -d "data/models" ]; then
    echo "Demo data not found. Running demo setup..."
    python3 demo_setup.py
    if [ $? -ne 0 ]; then
        echo "WARNING: Demo setup failed, but continuing..."
    fi
fi

echo
echo "Starting Streamlit UI..."
echo "The web interface will open in your browser."
echo "Press Ctrl+C to stop the server."
echo

# Launch the UI
python3 run_ui.py
