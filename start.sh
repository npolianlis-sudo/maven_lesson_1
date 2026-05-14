#!/bin/bash

echo "Starting Golf Swing Tracker..."

if [ ! -d "backend" ] || [ ! -d "frontend" ]; then
    echo "Error: run this script from the maven_lesson_1 directory"
    exit 1
fi

cd backend
.venv/bin/uvicorn main:app --host 0.0.0.0 --port 8000 --reload &
BACKEND_PID=$!
echo "Backend started (PID $BACKEND_PID)"
echo ""
echo "App running at: http://localhost:8000"
echo ""
echo "Press Ctrl+C to stop"

cleanup() {
    echo "Stopping..."
    kill $BACKEND_PID 2>/dev/null
    exit 0
}
trap cleanup SIGINT SIGTERM
wait
