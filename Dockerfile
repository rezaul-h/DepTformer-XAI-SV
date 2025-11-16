# ============================================================
# Build args (override at build time if needed)
#   docker build --build-arg PYTHON_VERSION=3.10 -t depressor:cpu .
#   docker build --build-arg USE_CUDA=true -t depressor:cuda .
# ============================================================
ARG PYTHON_VERSION=3.10
ARG USE_CUDA=false

# ============================================================
# Base image (CPU by default, CUDA when USE_CUDA=true)
# ============================================================
FROM python:${PYTHON_VERSION}-slim AS base
ARG USE_CUDA

# If you want CUDA-enabled training/inference, uncomment the next
# two lines and build with: --build-arg USE_CUDA=true
# Note: Match CUDA/PyTorch wheels accordingly in requirements.
# FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04 AS base
# ARG USE_CUDA=true

# ============================================================
# System deps and Python setup
# ============================================================
ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    # Hugging Face cache locations (mounted/overridable)
    HF_HOME=/opt/hf \
    TRANSFORMERS_CACHE=/opt/hf/transformers \
    TORCH_HOME=/opt/torch \
    # App defaults
    APP_HOME=/app \
    PORT=8000 \
    # Flask/Gunicorn
    FLASK_ENV=production

# Minimal OS deps needed by common ML libs & building wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
      bash ca-certificates curl git build-essential \
      gcc g++ libffi-dev \
      # for matplotlib / font rendering
      libfreetype6 libjpeg62-turbo libpng16-16 \
    && rm -rf /var/lib/apt/lists/*

# Create cache dirs & non-root user
RUN mkdir -p ${APP_HOME} ${HF_HOME} ${TRANSFORMERS_CACHE} ${TORCH_HOME} \
    && useradd -m -u 1000 appuser \
    && chown -R appuser:appuser ${APP_HOME} ${HF_HOME} ${TRANSFORMERS_CACHE} ${TORCH_HOME}

WORKDIR ${APP_HOME}

# ============================================================
# Dependencies layer
# Keep this separate for better caching.
# The Dockerfile supports either requirements.txt or pyproject.toml.
# ============================================================
# Copy only dependency manifests first
COPY requirements.txt* pyproject.toml* poetry.lock* ${APP_HOME}/

# Prefer requirements.txt if present (simple, reproducible)
# Otherwise, try installing from pyproject.toml with pip (PEP 517)
RUN set -eux; \
    if [ -f "requirements.txt" ]; then \
        python -m pip install --upgrade pip setuptools wheel; \
        pip install -r requirements.txt; \
    elif [ -f "pyproject.toml" ]; then \
        python -m pip install --upgrade pip setuptools wheel build; \
        pip install .; \
    else \
        echo "ERROR: Provide requirements.txt or pyproject.toml" && exit 1; \
    fi

# ============================================================
# Application code
# ============================================================
# Copy the rest of the repo
COPY ./src ./src
COPY ./scripts ./scripts
COPY ./experiments.md ./experiments.md 2>/dev/null || true
COPY ./README.md ./README.md 2>/dev/null || true

# Ensure module import path
ENV PYTHONPATH=${APP_HOME}/src

# Switch to non-root
USER appuser

# ============================================================
# Runtime defaults
# ============================================================
EXPOSE ${PORT}

# Simple healthcheck: assumes you implemented /healthz in Flask
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD curl -fsS "http://127.0.0.1:${PORT}/healthz" || exit 1

# ------------------------------------------------------------
# Default command: serve Flask app via Gunicorn
# Update the path below if your factory or module name differs.
# ------------------------------------------------------------
# App factory should be in: src/depressor/serving/flask_app/app.py -> create_app()
CMD ["bash", "-lc", "gunicorn -w 2 -k gthread --threads 4 --timeout 120 --bind 0.0.0.0:${PORT} 'depressor.serving.flask_app.app:create_app()'"]

# ============================================================
# Notes
# ------------------------------------------------------------
# 1) For CUDA builds:
#    - Use an NVIDIA CUDA runtime base (see commented FROM) and install
#      torch/torchvision/torchaudio CUDA wheels in requirements.txt.
#    - Run with NVIDIA Container Toolkit:
#         docker run --gpus all -p 8000:8000 depressor:cuda
#
# 2) Training:
#    docker run --rm -it \
#      -v $PWD/runs:/app/runs \
#      -v $PWD/data:/app/data \
#      -e TOKENIZERS_PARALLELISM=false \
#      depressor:cpu \
#      python scripts/train.py --task emotion --model_name distilbert-base-uncased --out runs/emotion/distilbert
#
# 3) Serving:
#    docker run --rm -p 8000:8000 \
#      -v $PWD/cache:/opt/hf \
#      depressor:cpu
#
# 4) If you rely on large model downloads at build time, consider
#    adding a "warm cache" step (optional):
#      RUN python -c "from transformers import AutoTokenizer, AutoModel; \
#           AutoTokenizer.from_pretrained('distilbert-base-uncased'); \
#           AutoModel.from_pretrained('distilbert-base-uncased')"
#    Keep it commented if you prefer on-demand downloads at runtime.
