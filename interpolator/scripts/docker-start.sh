#!/bin/bash
# Start the Docker stack

cd "$(dirname "$0")/.." || exit 1

echo "Starting Docker containers..."
docker-compose up -d

if [ $? -eq 0 ]; then
    echo "Containers started successfully"
    echo ""
    echo "Services:"
    echo "  - Frontend: http://localhost:3000"
    echo "  - Backend API: http://localhost:8000"
    echo "  - API Docs: http://localhost:8000/docs"
    echo ""
    echo "To view logs: ./scripts/docker-logs.sh"
    echo "To stop: ./scripts/docker-stop.sh"
else
    echo "Failed to start containers"
    exit 1
fi
