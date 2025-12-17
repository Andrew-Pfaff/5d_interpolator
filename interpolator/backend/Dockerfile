# Multi-stage Dockerfile for FastAPI backend
FROM python:3.12-slim as base

# Set environment variables
ENV PYTHONPATH=/app
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Install system dependencies
RUN apt-get update && apt-get install -y \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create app directory
WORKDIR /app

# Development stage
FROM base as development
# Copy all files
COPY . .
# Install the package in editable mode
RUN pip install --no-cache-dir -e .
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]

# Production stage
FROM base as production
# Copy all files
COPY . .

# Install PyTorch CPU-only first (before installing package to avoid dependency conflicts)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Install the package (torch is already installed, so it will be skipped)
RUN pip install --no-cache-dir .

# Create non-root user
RUN addgroup --system --gid 1001 appgroup && \
    adduser --system --uid 1001 --gid 1001 --no-create-home appuser

# Change ownership of the app directory
RUN chown -R appuser:appgroup /app
USER appuser

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Expose port
EXPOSE 8000

# Start the application
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
