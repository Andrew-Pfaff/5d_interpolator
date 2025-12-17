#!/bin/bash
# Script to run tests inside Docker container

cd /app/backend || exit 1

echo "Running unit tests in Docker..."
python -m pytest -v --tb=short

if [ $? -eq 0 ]; then
    echo "All unit tests passed!"
    echo ""
    echo "Running integration test..."
    python /app/scripts/integration_test.py
    
    if [ $? -eq 0 ]; then
        echo ""
        echo "==================================="
        echo "ALL TESTS PASSED (Unit + Integration)"
        echo "==================================="
    else
        echo "Integration test failed"
        exit 1
    fi
else
    echo "Some unit tests failed. See output above."
    exit 1
fi
