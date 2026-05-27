#!/bin/bash

set -e

echo "Updating system packages"
sudo apt update

echo "Installing system dependencies (pip, tkinter)"
sudo apt install -y python3-venv python3-pip python3-tk

echo "Creating virtual environment"
python3 -m venv venv

echo "Activating virtual environment"
source venv/bin/activate

echo "Installing Python dependencies"
if [ -f "requirements.txt" ]; then
    pip install -r requirements.txt
fi

echo "Running application"
python main.py
