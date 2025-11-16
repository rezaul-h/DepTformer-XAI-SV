# src/depressor/data/thresholds.py
from __future__ import annotations
import numpy as np
from typing import Tuple


def calibrate_per_class_thresholds(
    y_true: np.ndarray,          # [N, C] in {0,1}
    y_prob: np.ndarray,          # [N, C] in [0,1]
    grid: np.ndarray,            # 1D thresholds to try, e.g., np.arange(0.30, 0.70+1e-9, 0.05)
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns best thresholds per class to maximize per-class F1 on validation split,
    plus the resulting per-class F1.
    """
    assert y_true.shape == y_prob.shape
    N, C = y_true.shape
    best_tau = np.zeros(C, dtype=float)
    best_f1 = np.zeros(C, dtype=float)

    eps = 1e-12
    for c in range(C):
        yt = y_true[:, c]
        yp = y_prob[:, c]
        tau_star, f1_star = 0.5, -1.0
        for t in grid:
            pred = (yp >= t).astype(int)
            tp = float((yt * pred).sum())
            fp = float(((1 - yt) * pred).sum())
            fn = float((yt * (1 - pred)).sum())
            prec = tp / (tp + fp + eps)
            rec = tp / (tp + fn + eps)
            f1 = 2 * prec * rec / (prec + rec + eps)
            if f1 > f1_star:
                tau_star, f1_star = float(t), float(f1)
        best_tau[c] = tau_star
        best_f1[c] = f1_star
    return best_tau, best_f1
