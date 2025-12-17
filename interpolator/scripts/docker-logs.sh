#!/bin/bash
# View Docker container logs

cd "$(dirname "$0")/.." || exit 1

# If argument provided, show logs for specific service
if [ -n "$1" ]; then
    echo "Showing logs for $1..."
    docker-compose logs -f "$1"
else
    echo "Showing logs for all services (Ctrl+C to exit)..."
    echo "Tip: Use './docker-logs.sh backend' or './docker-logs.sh frontend' for specific service"
    echo ""
    docker-compose logs -f
fi
