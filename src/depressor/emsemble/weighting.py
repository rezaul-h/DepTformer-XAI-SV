# src/depressor/ensemble/weighting.py
from __future__ import annotations
from typing import List, Literal
import numpy as np

VotingKind = Literal["softprob", "softprob_weighted"]

def weighted_softprob(probs_list: List[np.ndarray], weights: List[float]) -> np.ndarray:
    """
    probs_list: list of [N, C] arrays (sigmoid for multilabel / softmax for multiclass)
    weights: list of non-negative scalars; will be normalized.
    """
    assert len(probs_list) == len(weights)
    w = np.array(weights, dtype=float)
    w = w / (w.sum() + 1e-12)
    stacked = np.stack(probs_list, axis=0)  # [M, N, C]
    return (stacked * w[:, None, None]).sum(axis=0)

def unweighted_softprob(probs_list: List[np.ndarray]) -> np.ndarray:
    stacked = np.stack(probs_list, axis=0)
    return stacked.mean(axis=0)
