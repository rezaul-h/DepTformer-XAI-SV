# src/depressor/xai/consistency.py
from __future__ import annotations
from typing import List
import numpy as np

def _safe(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    if a.ndim != 1:
        a = a.reshape(-1)
    return a

def attribution_rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    """
    Spearman correlation of absolute attributions (rank stability).
    """
    a = np.abs(_safe(a))
    b = np.abs(_safe(b))
    if a.size != b.size or a.size == 0:
        return 0.0
    ra = a.argsort().argsort().astype(float)
    rb = b.argsort().argsort().astype(float)
    ra -= ra.mean(); rb -= rb.mean()
    denom = (np.sqrt((ra**2).sum()) * np.sqrt((rb**2).sum()) + 1e-12)
    return float((ra * rb).sum() / denom)

def attribution_cosine(a: np.ndarray, b: np.ndarray) -> float:
    """
    Cosine similarity on signed attributions (directional stability).
    """
    a = _safe(a); b = _safe(b)
    denom = (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
    return float(np.dot(a, b) / denom)
