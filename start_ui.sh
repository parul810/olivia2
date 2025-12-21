#!/bin/bash

# Launch script for OLIVIA V2 Gradio UI

echo "================================================"
echo "  🏥 OLIVIA V2 - Radiology Booking Assistant"
echo "================================================"
echo ""

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "⚠️  Virtual environment not found!"
    echo "Creating virtual environment..."
    python3 -m venv venv
    echo "✓ Virtual environment created"
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Check if requirements are installed
if ! python -c "import gradio" 2>/dev/null; then
    echo "📦 Installing requirements..."
    pip install -r requirements.txt
    echo "✓ Requirements installed"
fi

# Check for .env file
if [ ! -f ".env" ]; then
    echo ""
    echo "⚠️  WARNING: .env file not found!"
    echo "Please create a .env file with your OpenAI API key:"
    echo ""
    echo "OPENAI_API_KEY=your_api_key_here"
    echo "LANGCHAIN_TRACING_V2=true"
    echo "LANGCHAIN_API_KEY=your_langsmith_key_here"
    echo "LANGCHAIN_PROJECT=olivia-v2"
    echo ""
    read -p "Press Enter to continue anyway, or Ctrl+C to exit and create .env file..."
fi

# Launch Gradio app
echo ""
echo "🚀 Starting OLIVIA V2 Gradio Interface..."
echo ""
python gradio_app.py
