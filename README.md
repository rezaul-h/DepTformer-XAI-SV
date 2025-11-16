# Depressor Project Skeleton

This directory provides a structured scaffold for the Depression_New_Submit (5) experiments, aligning code, data, and documentation in one place. The codebase is organized for rigorous, reproducible experiments (macro/micro metrics, ablations, LOBO, XAI faithfulness) and a minimal Flask demo for interpretability. Not a clinical device. Research use only.

## Layout
- `requirements.txt` lists pinned runtime dependencies.
- `Makefile` offers shortcuts for environment setup, training, evaluation, and figure generation.
- `Dockerfile` captures a reproducible runtime image.
- `configs/` holds YAML configuration files for datasets, models, ensembles, and training defaults.
- `data/` separates raw sources, intermediate artifacts, processed splits, and external resources.
- `scripts/` contains command-line entrypoints for data prep, training, calibration, fusion, evaluation, significance testing, ablations, and explainability.
- `src/depressor/` is the Python package with utilities, data handling, preprocessing, models, training logic, evaluation metrics, explainability, visualization, and serving modules.
- `tests/` collects unit tests for preprocessing, stratification, metrics, thresholding, and explainability.
- `docs/` provides experiment reproduction guidance.

Refer to `docs/EXPERIMENTS.md` for instructions on reproducing tables and figures, and see the repository root README for the broader experimental outline.

## Installation
python -m venv .venv && source .venv/bin/activate

pip install -U pip

pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

pip install -e ".[dev]"


## Downloadable bundle

To produce a shareable ZIP of the entire `depressor/` project (including configs, scripts, source, and docs), run:

```
make dist
```

The archive will be written to `dist/depressor.zip` with the correct directory prefix so it can be unzipped directly anywhere.

## Reproducibility checklist

- Fixed random seeds (per fold & per trial)

-  Identical outer folds across models

-  Validation-only calibration (τ_c) and ensemble weights

-  No test leakage (oversampling on train folds only)

 - Metrics: macro-F1 (primary), micro-F1, per-class metrics

-  Paired tests and effect sizes in the paper

-  Scripts/Makefile to reproduce results & figures

## License

MIT License — see LICENSE. Datasets remain under their original licenses.

## Contact

Maintainer: Rezaul Haque — rezaulhh603@gmail.com

For issues or feature requests, open a GitHub issue in the repository.
