# src/depressor/utils/metrics.py
from __future__ import annotations
import numpy as np
from typing import Dict, Tuple


def _safe_div(n: float, d: float, eps: float = 1e-12) -> float:
    return float(n) / float(d + eps)


def per_class_prf(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-12) -> Dict[str, np.ndarray]:
    """
    Works for multi-label (shape [N, C]) or multi-class one-hot (same shape).
    Returns dict with per-class precision, recall, f1.
    """
    assert y_true.shape == y_pred.shape
    tp = (y_true * y_pred).sum(axis=0).astype(float)
    fp = ((1 - y_true) * y_pred).sum(axis=0).astype(float)
    fn = (y_true * (1 - y_pred)).sum(axis=0).astype(float)

    prec = tp / (tp + fp + eps)
    rec = tp / (tp + fn + eps)
    f1 = 2 * prec * rec / (prec + rec + eps)
    return {"precision": prec, "recall": rec, "f1": f1}


def macro_scores(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    pc = per_class_prf(y_true, y_pred)
    return {
        "precision_macro": float(pc["precision"].mean()),
        "recall_macro": float(pc["recall"].mean()),
        "f1_macro": float(pc["f1"].mean()),
    }


def micro_scores(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    assert y_true.shape == y_pred.shape
    tp = float((y_true * y_pred).sum())
    fp = float(((1 - y_true) * y_pred).sum())
    fn = float((y_true * (1 - y_pred)).sum())
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    return {"precision_micro": precision, "recall_micro": recall, "f1_micro": f1}
