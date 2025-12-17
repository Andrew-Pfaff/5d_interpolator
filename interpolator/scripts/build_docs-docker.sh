#!/bin/bash
# Build Sphinx docs in Docker

cd /app/docs || exit 1

make clean
make html

if [ $? -eq 0 ]; then
    echo "Documentation built successfully"
    echo "Output: /app/docs/build/html/index.html"
else
    echo "Documentation build failed"
    exit 1
fi