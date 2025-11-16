# src/depressor/ensemble/thresholds.py
from __future__ import annotations
from typing import List, Dict, Any, Tuple
import numpy as np
from .fusion import macro_f1_multilabel

def search_thresholds_grid(
    probs_val: np.ndarray,
    y_val_bin: np.ndarray,
    low: float = 0.30,
    high: float = 0.70,
    step: float = 0.05,
) -> Dict[str, Any]:
    """
    Per-class threshold grid search (independent).
    probs_val: [N, C]
    y_val_bin: [N, C]
    """
    N, C = probs_val.shape
    grid = np.arange(low, high + 1e-9, step, dtype=float)
    best_th = np.full(C, 0.5, dtype=float)
    best_scores = np.zeros(C, dtype=float)

    # independent per-class search
    for c in range(C):
        p = probs_val[:, c]
        y = y_val_bin[:, c]
        local_best = 0.0
        local_tau = 0.5
        for tau in grid:
            y_pred = (p >= tau).astype(int)
            # compute binary F1
            tp = ((y == 1) & (y_pred == 1)).sum()
            fp = ((y == 0) & (y_pred == 1)).sum()
            fn = ((y == 1) & (y_pred == 0)).sum()
            prec = tp / (tp + fp + 1e-12)
            rec = tp / (tp + fn + 1e-12)
            f1 = 2 * prec * rec / (prec + rec + 1e-12)
            if f1 > local_best:
                local_best = float(f1)
                local_tau = float(tau)
        best_th[c] = local_tau
        best_scores[c] = local_best

    # macro-F1 with chosen thresholds (sanity check)
    y_pred_all = (probs_val >= best_th[None, :]).astype(int)
    macro = macro_f1_multilabel(y_val_bin, y_pred_all)

    return {
        "thresholds": best_th.tolist(),
        "per_class_f1": best_scores.tolist(),
        "macro_f1_val": float(macro),
        "grid": {"low": low, "high": high, "step": step},
    }

def apply_thresholds(probs: np.ndarray, thresholds: List[float]) -> np.ndarray:
    th = np.array(thresholds, dtype=float)
    if probs.shape[1] != th.shape[0]:
        raise ValueError("Thresholds length mismatch.")
    return (probs >= th[None, :]).astype(int)
