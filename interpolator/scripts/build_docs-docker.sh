#!/bin/bash
# This version assumes it is running inside the container environment

# Navigate to the absolute path defined in your Docker setup
cd /docs || { echo "Directory /docs not found"; exit 1; }


mkdir -p build
chmod -R 777 build

make clean
make html

if [ $? -eq 0 ]; then
    chmod -R 777 build
    echo "Documentation built successfully."
    echo "Output: /docs/build/html/index.html"
else
    echo "Documentation build failed."
    exit 1
fi