# src/depressor/data/class_weights.py
from __future__ import annotations
import numpy as np
from typing import Dict


def inverse_freq_weights(y: np.ndarray, normalize: bool = True) -> np.ndarray:
    """
    y: shape [N, C], entries in {0,1} for multi-label or one-hot for multi-class.
    Returns class weights of shape [C].
    """
    counts = y.sum(axis=0).astype(float)
    counts[counts == 0.0] = 1.0  # avoid div-zero
    inv = 1.0 / counts
    if normalize:
        inv = inv * (inv.size / inv.sum())
    return inv


def distribution(y: np.ndarray) -> Dict[str, float]:
    counts = y.sum(axis=0).astype(float)
    total = float(y.shape[0])
    return {"count": counts.tolist(), "support_pct": (counts / total * 100.0).tolist()}
