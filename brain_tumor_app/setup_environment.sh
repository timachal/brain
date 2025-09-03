#!/bin/bash

# Brain Tumor Detection AI - Setup Script
# This script sets up the complete environment for the application

echo "🧠 Brain Tumor Detection AI - Environment Setup"
echo "=============================================="

# Check if we're in the correct directory
if [ ! -f "src/main.py" ]; then
    echo "❌ Error: Please run this script from the brain_tumor_app directory"
    echo "   Current directory: $(pwd)"
    echo "   Expected files: src/main.py, requirements.txt"
    exit 1
fi

# Check if Python 3.11+ is available
python_version=$(python3 --version 2>&1 | grep -oP '\d+\.\d+' | head -1)
if [ -z "$python_version" ]; then
    echo "❌ Error: Python 3 not found. Please install Python 3.11 or higher"
    exit 1
fi

echo "✅ Found Python $python_version"

# Create virtual environment
echo "🔧 Creating virtual environment..."
python3 -m venv venv

# Check if virtual environment was created
if [ ! -d "venv" ]; then
    echo "❌ Error: Failed to create virtual environment"
    exit 1
fi

echo "✅ Virtual environment created"

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "📦 Upgrading pip..."
pip install --upgrade pip

# Install dependencies
echo "📦 Installing dependencies..."
pip install tensorflow==2.19.0 opencv-python pillow numpy matplotlib seaborn scikit-learn flask flask-cors

# Generate requirements.txt
echo "📝 Generating requirements.txt..."
pip freeze > requirements.txt

echo "✅ Environment setup complete!"
echo ""
echo "📋 Next Steps:"
echo "1. Place your tumor_model.h5 file in this directory"
echo "2. Run: ./start_app.sh (or source venv/bin/activate && python src/main.py)"
echo "3. Open browser to http://localhost:5000"
echo ""
echo "🎉 Your Brain Tumor Detection AI is ready to use!"

