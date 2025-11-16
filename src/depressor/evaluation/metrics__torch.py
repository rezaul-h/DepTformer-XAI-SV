# src/depressor/eval/metrics_torch.py
from __future__ import annotations
from typing import Dict, Optional
import torch
import numpy as np
from ..utils.metrics import macro_scores, micro_scores, per_class_prf

def evaluate_multilabel(y_true: torch.Tensor, y_prob: torch.Tensor, thresholds: Optional[np.ndarray] = None) -> Dict[str, float]:
    yt = y_true.detach().cpu().numpy().astype(np.int32)
    yp = y_prob.detach().cpu().numpy()
    if thresholds is None:
        thr = 0.5
        yhat = (yp >= thr).astype(np.int32)
    else:
        # per class
        thr = thresholds.reshape(1, -1)
        yhat = (yp >= thr).astype(np.int32)
    scores = {}
    scores.update(macro_scores(yt, yhat))
    scores.update(micro_scores(yt, yhat))
    return scores

def evaluate_multiclass(y_true_onehot: torch.Tensor, y_prob: torch.Tensor) -> Dict[str, float]:
    yt = y_true_onehot.detach().cpu().numpy().astype(np.int32)
    yhat = np.zeros_like(yt)
    yhat[np.arange(yt.shape[0]), y_prob.detach().cpu().numpy().argmax(axis=1)] = 1
    scores = {}
    scores.update(macro_scores(yt, yhat))
    scores.update(micro_scores(yt, yhat))
    return scores
