#!/bin/bash
# Start OmniVinci Service
# Usage: bash start_service.sh

echo "Starting OmniVinci Service..."
echo "================================"
echo ""

# Activate virtual environment
echo "Activating virtual environment..."
source /home/naresh/venvs/omnivinci/bin/activate

# Check if dependencies are installed
echo "Checking dependencies..."
python -c "import fastapi, transformers, torch" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "Installing dependencies..."
    pip install -r requirements.txt
fi

echo ""
echo "Starting server on port 8001..."
echo "Access the service at: http://localhost:8001"
echo "API documentation at: http://localhost:8001/docs"
echo ""
echo "Press Ctrl+C to stop the service"
echo "================================"
echo ""

# Start the service
python app.py


