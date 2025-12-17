#!/bin/bash
# Build Sphinx docs locally (WSL/Linux)

# Get the location of the script itself
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

DOCS_DIR="$SCRIPT_DIR/../docs"

# Navigate to docs
cd "$DOCS_DIR" || { echo "Error: Could not find docs folder at $DOCS_DIR"; exit 1; }

# Run Sphinx
echo "Building docs locally in: $(pwd)"
make clean
make html

if [ $? -eq 0 ]; then
    echo "---------------------------------------"
    echo "Success! View docs at:"
    echo "file://$DOCS_DIR/build/html/index.html"
    echo "---------------------------------------"
else
    echo "Build failed. Check for missing dependencies (sphinx, sphinx-rtd-theme)."
    exit 1
fi