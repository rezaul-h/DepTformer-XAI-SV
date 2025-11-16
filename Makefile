# =========================
# Project-wide Makefile
# =========================

SHELL := /bin/bash

# --- Paths & env ---
PYTHON ?= python3
PIP    ?= $(PYTHON) -m pip
VENV   ?= .venv
ACT    := source $(VENV)/bin/activate

PKG        := depressor
SRC_DIR    := src/$(PKG)
TESTS_DIR  := tests
DATA_DIR   := data
RUNS_DIR   := runs

# --- Serving defaults ---
HOST ?= 0.0.0.0
PORT ?= 8000
WORKERS ?= 2
THREADS ?= 4

# --- Training defaults ---
TASK ?= emotion                 # emotion | severity
MODEL ?= distilbert-base-uncased
OUT_DIR ?= $(RUNS_DIR)/$(TASK)/$(MODEL)

# --- Docker ---
IMAGE ?= depressor:cpu
USE_CUDA ?= false

# --- Tools (optional; installed via requirements-dev.txt or pyproject extras) ---
BLACK ?= black
RUFF ?= ruff
MYPY ?= mypy
PYTEST ?= pytest
COVER ?= --cov=$(PKG) --cov-report=term-missing

# -------------------------
# Help
# -------------------------
.PHONY: help
help:
	@echo ""
	@echo "Targets:"
	@echo "  make venv              # Create virtualenv (.venv)"
	@echo "  make install           # Install deps (requirements.txt / pyproject)"
	@echo "  make dev               # Install dev deps (ruff, black, pytest, mypy)"
	@echo "  make fmt               # Format code with black"
	@echo "  make lint              # Lint with ruff"
	@echo "  make typecheck         # Type-check with mypy"
	@echo "  make test              # Run unit tests with coverage"
	@echo "  make data              # Create standard data folders"
	@echo "  make train             # Train (TASK, MODEL, OUT_DIR configurable)"
	@echo "  make train-emotion     # Shortcut for emotion"
	@echo "  make train-severity    # Shortcut for severity"
	@echo "  make serve             # Serve Flask app via gunicorn"
	@echo "  make docker-build      # Build Docker image ($(IMAGE))"
	@echo "  make docker-run        # Run container on port $(PORT)"
	@echo "  make clean             # Remove caches, builds"
	@echo "  make deepclean         # Also remove .venv and runs/"
	@echo ""

# -------------------------
# Environment / install
# -------------------------
.PHONY: venv
venv:
	@test -d $(VENV) || $(PYTHON) -m venv $(VENV)
	@echo "✅ Created venv at $(VENV)"

.PHONY: install
install: venv
	@$(ACT) && \
	if [ -f requirements.txt ]; then \
	  $(PIP) install --upgrade pip setuptools wheel && \
	  $(PIP) install -r requirements.txt; \
	elif [ -f pyproject.toml ]; then \
	  $(PIP) install --upgrade pip setuptools wheel && \
	  $(PIP) install .; \
	else \
	  echo "No requirements.txt or pyproject.toml found" && exit 1; \
	fi
	@echo "✅ Installed project dependencies"

.PHONY: dev
dev: install
	@$(ACT) && \
	if [ -f requirements-dev.txt ]; then \
	  $(PIP) install -r requirements-dev.txt; \
	else \
	  $(PIP) install black ruff mypy pytest pytest-cov; \
	fi
	@echo "✅ Installed dev tools"

# -------------------------
# Code quality
# -------------------------
.PHONY: fmt
fmt:
	@$(ACT) && $(BLACK) src scripts $(TESTS_DIR)
	@echo "✅ Code formatted"

.PHONY: lint
lint:
	@$(ACT) && $(RUFF) check src scripts $(TESTS_DIR)
	@echo "✅ Ruff lint passed"

.PHONY: typecheck
typecheck:
	@$(ACT) && $(MYPY) src
	@echo "✅ Mypy checks passed"

.PHONY: test
test:
	@$(ACT) && $(PYTEST) $(TESTS_DIR) $(COVER)
	@echo "✅ Tests passed"

# -------------------------
# Data scaffolding
# -------------------------
.PHONY: data
data:
	@mkdir -p $(DATA_DIR)/raw $(DATA_DIR)/interim $(DATA_DIR)/processed
	@echo "✅ Created data directories under $(DATA_DIR)/"

# -------------------------
# Training
# -------------------------
.PHONY: train
train:
	@mkdir -p $(OUT_DIR)
	@$(ACT) && TOKENIZERS_PARALLELISM=false \
	$(PYTHON) scripts/train.py \
	  --task $(TASK) \
	  --model_name $(MODEL) \
	  --lr 2e-5 \
	  --batch_size 16 \
	  --max_epochs 10 \
	  --max_len 256 \
	  --weight_decay 0.01 \
	  --dropout 0.3 \
	  --warmup_pct 0.1 \
	  --patience 3 \
	  --search_budget 12 \
	  --out $(OUT_DIR)
	@echo "✅ Training complete -> $(OUT_DIR)"

.PHONY: train-emotion
train-emotion:
	@$(MAKE) train TASK=emotion OUT_DIR=$(RUNS_DIR)/emotion/$(MODEL)

.PHONY: train-severity
train-severity:
	@$(MAKE) train TASK=severity OUT_DIR=$(RUNS_DIR)/severity/$(MODEL)

# -------------------------
# Serving (Gunicorn)
# -------------------------
.PHONY: serve
serve:
	@$(ACT) && \
	gunicorn -w $(WORKERS) -k gthread --threads $(THREADS) --timeout 120 \
	  --bind $(HOST):$(PORT) \
	  'depressor.serving.flask_app.app:create_app()'

# -------------------------
# Docker
# -------------------------
.PHONY: docker-build
docker-build:
	@docker build --build-arg PYTHON_VERSION=3.10 --build-arg USE_CUDA=$(USE_CUDA) -t $(IMAGE) .

.PHONY: docker-run
docker-run:
	@docker run --rm -p $(PORT):8000 -v $$PWD/cache:/opt/hf $(IMAGE)

# -------------------------
# Cleaning
# -------------------------
.PHONY: clean
clean:
	@find . -name "__pycache__" -type d -exec rm -rf {} + || true
	@find . -name ".pytest_cache" -type d -exec rm -rf {} + || true
	@rm -rf .ruff_cache .mypy_cache build dist *.egg-info || true
	@echo "🧹 Cleaned caches and build artifacts"

.PHONY: deepclean
deepclean: clean
	@rm -rf $(VENV) $(RUNS_DIR) || true
	@echo "🧹 Removed venv and runs/"
