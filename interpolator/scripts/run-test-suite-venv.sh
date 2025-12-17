#!/bin/bash
# Script to run the test suite in venv

# Navigate to backend directory
cd "$(dirname "$0")/../backend" || exit 1

# Activate virtual environment if it exists
if [ -d "../../cw_venv" ]; then
    source ../../cw_venv/bin/activate
fi

# Run pytest with coverage and verbose output
echo "Running unit tests..."
python -m pytest -v --tb=short

# Check exit code
if [ $? -eq 0 ]; then
    echo "All unit tests passed!"
    echo ""
    echo "Running integration test..."
    python ../scripts/integration_test.py
    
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
