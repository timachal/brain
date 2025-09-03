#!/bin/bash

# Brain Tumor Detection AI - Deployment Script
# This script helps you start the Flask application easily

echo "🧠 Brain Tumor Detection AI - Starting Application..."
echo "=================================================="

# Check if we're in the correct directory
if [ ! -f "src/main.py" ]; then
    echo "❌ Error: Please run this script from the brain_tumor_app directory"
    echo "   Current directory: $(pwd)"
    echo "   Expected files: src/main.py, tumor_model.h5"
    exit 1
fi

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "❌ Error: Virtual environment not found"
    echo "   Please ensure the venv directory exists"
    exit 1
fi

# Check if model file exists
if [ ! -f "tumor_model.h5" ]; then
    echo "❌ Error: Model file 'tumor_model.h5' not found"
    echo "   Please ensure the model file is in the root directory"
    exit 1
fi

echo "✅ Environment checks passed"

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source venv/bin/activate

# Check if activation was successful
if [ "$VIRTUAL_ENV" = "" ]; then
    echo "❌ Error: Failed to activate virtual environment"
    exit 1
fi

echo "✅ Virtual environment activated: $VIRTUAL_ENV"

# Install/update dependencies
echo "📦 Checking dependencies..."
pip install -q -r requirements.txt

# Start the Flask application
echo "🚀 Starting Flask application..."
echo ""
echo "🌐 Application will be available at:"
echo "   - Local: http://localhost:5000"
echo "   - Network: http://0.0.0.0:5000"
echo ""
echo "📝 To stop the application, press Ctrl+C"
echo ""
echo "=================================================="

# Run the Flask app
python src/main.py

