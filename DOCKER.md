# Docker Setup Guide

## Quick Start

### 1. Build and Start Services
```bash
docker-compose up --build
``` 

Or simply start services
```bash
docker-compose up
```

Access the application:
- **Frontend**: http://localhost:3000
- **Backend API**: http://localhost:8000
- **API Health**: http://localhost:8000/health

### 2. Stop Services
```bash
docker-compose down
```

### 3. View Logs
```bash
# All services
docker-compose logs -f

# Backend only
docker-compose logs -f backend

# Frontend only
docker-compose logs -f frontend
```

## Docker Commands
### Utility Scripts (Inside Docker)
# Build documentation
docker-compose run --rm backend /app/scripts/build_docs-docker.sh

# Run the test suite
docker-compose run --rm backend /app/scripts/run-test-suite-docker.sh


### Build Images
```bash
# Build both
docker-compose build

# Build backend only
docker-compose build backend

# Build frontend only
docker-compose build frontend
```

### Run in Detached Mode
```bash
docker-compose up -d
```

### Check Service Status
```bash
docker-compose ps
```

### Clean Up
```bash
# Stop and remove containers
docker-compose down

# Remove containers and volumes
docker-compose down -v

# Remove everything including images
docker-compose down --rmi all
```

## Architecture

### Backend (FastAPI)
- **Image**: Python 3.12-slim
- **Port**: 8000
- **Health Check**: `/health` endpoint
- **Multi-stage**: development and production builds

### Frontend (Next.js)
- **Image**: Node 20-alpine
- **Port**: 3000
- **Standalone Output**: Optimized production build
- **Depends On**: Backend health check

### Network
- **Bridge network**: `signal-lab-network`
- Services can communicate using container names

## Troubleshooting

### Port Already in Use
```bash
# Find and kill process using port 3000
lsof -ti:3000 | xargs kill -9

# Find and kill process using port 8000
lsof -ti:8000 | xargs kill -9
```

### Rebuild from Scratch
```bash
docker-compose down --rmi all
docker-compose build --no-cache
docker-compose up
```

### View Container Logs
```bash
docker logs signal-lab-backend
docker logs signal-lab-frontend
```

### Access Container Shell
```bash
# Backend
docker exec -it signal-lab-backend /bin/sh

# Frontend
docker exec -it signal-lab-frontend /bin/sh
```

## Development vs Production

### Development Mode
Edit `docker-compose.yml` to use development target:
```yaml
backend:
  build:
    target: production
```

This enables hot-reload for development.

### Production Mode (Default)
Uses optimized production builds with:
- No source maps
- Optimized dependencies
- Non-root users
- Health checks

## Environment Variables

### Frontend
- `NEXT_PUBLIC_API_URL`: Backend API URL (default: http://localhost:8000)
- `NODE_ENV`: production
- `NEXT_TELEMETRY_DISABLED`: 1

### Backend
- `PYTHONPATH`: /app
- `PYTHONUNBUFFERED`: 1

## File Exclusions

`.dockerignore` files prevent unnecessary files from being copied:

- **Frontend**: node_modules, .next, .git, etc.
- **Backend**: __pycache__, venv, tests, logs, etc.

This reduces image size and build time.
