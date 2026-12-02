# --- 1. Dashboard build -------------------------------------------------------
FROM node:22-slim AS frontend
WORKDIR /src/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# --- 2. Runtime ------------------------------------------------------------------
FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    TOCC_API__HOST=0.0.0.0
# OpenCV runtime libraries.
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app

# CPU-only PyTorch keeps the image small; for NVIDIA use the CUDA index instead.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN pip install torch torchvision --index-url ${TORCH_INDEX}

COPY pyproject.toml README.md ./
COPY backend ./backend
RUN pip install .

COPY configs ./configs
COPY --from=frontend /src/frontend/dist ./frontend/dist

# Model weights are downloaded on first start into /root/.roboflow (mount a volume to keep them).
RUN useradd --create-home tocc && mkdir -p /app/data && chown -R tocc /app
USER tocc
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health')"
CMD ["tocc", "run"]
