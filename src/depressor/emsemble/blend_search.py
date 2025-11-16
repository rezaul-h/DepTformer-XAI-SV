# src/depressor/ensemble/blend_search.py
from __future__ import annotations
from typing import List, Iterable, Tuple, Optional
import itertools
import numpy as np
from ..search.thresholds import _f1_macro, tune_thresholds_per_class, apply_thresholds

def _normalize(w: np.ndarray) -> np.ndarray:
    s = w.sum()
    return w / (s + 1e-12)

def generate_weight_simplex(k: int, candidates: Iterable[float]) -> List[np.ndarray]:
    """
    Generate weight vectors of size k where each weight is from `candidates` and sums to 1 (within tol).
    """
    cand = list(candidates)
    out = []
    for combo in itertools.product(cand, repeat=k):
        if abs(sum(combo) - 1.0) <= 1e-6:
            out.append(np.array(combo, dtype=float))
    # If none matched exactly, fall back to normalized combos with coarse grid
    if not out:
        for combo in itertools.product(cand, repeat=k):
            out.append(_normalize(np.array(combo, dtype=float)))
    # Remove near-duplicates
    uniq = []
    for w in out:
        if not any(np.allclose(w, u, atol=1e-6) for u in uniq):
            uniq.append(w)
    return uniq

def blend_probabilities(probs_list: List[np.ndarray], weights: np.ndarray) -> np.ndarray:
    """
    probs_list: list of [N, C] arrays, same shape.
    weights: [M], non-negative, will be normalized.
    """
    w = _normalize(np.maximum(weights, 0))
    stacked = np.stack(probs_list, axis=0)  # [M, N, C]
    return (stacked * w[:, None, None]).sum(axis=0)

def search_blend_weights_multilabel(
    y_true: np.ndarray,
    probs_list: List[np.ndarray],
    candidate_weights: Optional[List[np.ndarray]] = None,
    threshold_grid: Iterable[float] = np.arange(0.30, 0.70 + 1e-9, 0.05),
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Returns (weights[M], thresholds[C], best_f1_macro)
    """
    M = len(probs_list)
    if candidate_weights is None:
        candidate_weights = generate_weight_simplex(M, candidates=[0.2, 0.3, 0.4, 0.5, 0.6])

    best_f1, best_w, best_tau = -1.0, None, None
    for w in candidate_weights:
        blended = blend_probabilities(probs_list, w)
        tau, f1 = tune_thresholds_per_class(y_true, blended, grid=threshold_grid)
        if f1 > best_f1 + 1e-9:
            best_f1, best_w, best_tau = f1, w, tau
    assert best_w is not None and best_tau is not None
    return best_w, best_tau, float(best_f1)

def search_blend_weights_multiclass(
    y_true_onehot: np.ndarray,
    probs_list: List[np.ndarray],
    candidate_weights: Optional[List[np.ndarray]] = None,
) -> Tuple[np.ndarray, float]:
    """
    Returns (weights[M], best_f1_macro)
    """
    M = len(probs_list)
    if candidate_weights is None:
        candidate_weights = generate_weight_simplex(M, candidates=[0.2, 0.3, 0.4, 0.5, 0.6])

    best_f1, best_w = -1.0, None
    for w in candidate_weights:
        blended = blend_probabilities(probs_list, w)
        y_pred = np.zeros_like(y_true_onehot)
        y_pred[np.arange(len(blended)), blended.argmax(axis=1)] = 1
        f1 = _f1_macro(y_true_onehot.astype(int), y_pred.astype(int))
        if f1 > best_f1 + 1e-9:
            best_f1, best_w = f1, w
    assert best_w is not None
    return best_w, float(best_f1)
