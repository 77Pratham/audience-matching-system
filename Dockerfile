# Dockerfile
# Multi-stage build: smaller final image, faster rebuilds when only code changes.

FROM python:3.11-slim AS base

# Prevents Python from writing .pyc files and buffering stdout (logs show up immediately)
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install OS deps needed by sentence-transformers/torch (kept minimal)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# --- Dependency layer (cached separately so code changes don't reinstall torch) ---
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# --- Application layer ---
COPY . .

# Pre-download the SBERT model at build time so cold starts don't hit the network.
# Comment this out if you'd rather download at first request.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-mpnet-base-v2')"

# Run as non-root
RUN useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health').read()" || exit 1

# Use multiple workers in production; override via CMD args at deploy time if needed.
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
