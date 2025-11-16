# src/depressor/search/thresholds.py
from __future__ import annotations
import numpy as np
from typing import Tuple, Iterable

def _f1_macro(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    # y_true, y_pred: [N, C] in {0,1}
    eps = 1e-12
    tp = (y_true & y_pred).sum(axis=0).astype(float)
    fp = ((1 - y_true) & y_pred).sum(axis=0).astype(float)
    fn = (y_true & (1 - y_pred)).sum(axis=0).astype(float)
    prec = tp / (tp + fp + eps)
    rec = tp / (tp + fn + eps)
    f1 = 2 * prec * rec / (prec + rec + eps)
    return float(np.mean(f1))

def tune_thresholds_per_class(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    grid: Iterable[float] = np.arange(0.30, 0.70 + 1e-9, 0.05),
) -> Tuple[np.ndarray, float]:
    """
    Multi-label per-class threshold search maximizing macro-F1.
    Returns (thresholds[C], best_macro_f1).
    """
    y_true = y_true.astype(int)
    C = y_true.shape[1]
    best_tau = np.full(C, 0.50, dtype=float)
    best_f1 = -1.0
    # greedy coordinate ascent over classes
    tau = np.full(C, 0.50, dtype=float)
    improved = True
    while improved:
        improved = False
        for c in range(C):
            best_f1_c = best_f1
            best_tau_c = tau[c]
            for t in grid:
                tau_cand = tau.copy()
                tau_cand[c] = t
                y_pred = (y_prob >= tau_cand[None, :]).astype(int)
                f1 = _f1_macro(y_true, y_pred)
                if f1 > best_f1_c + 1e-12:
                    best_f1_c = f1
                    best_tau_c = t
            if best_tau_c != tau[c]:
                tau[c] = best_tau_c
                best_f1 = best_f1_c
                improved = True
    # final score if we never improved
    if best_f1 < 0:
        y_pred = (y_prob >= tau[None, :]).astype(int)
        best_f1 = _f1_macro(y_true, y_pred)
    return tau, float(best_f1)

def apply_thresholds(y_prob: np.ndarray, tau: np.ndarray) -> np.ndarray:
    return (y_prob >= tau[None, :]).astype(int)
