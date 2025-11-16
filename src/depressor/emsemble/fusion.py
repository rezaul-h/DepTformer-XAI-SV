# src/depressor/ensemble/fusion.py
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Optional, Tuple, Callable
import json
import os
import numpy as np

# ---------- Metrics ----------
def macro_f1_multiclass(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> float:
    """
    y_true: [N] int labels
    y_pred: [N] int labels
    """
    f1s = []
    for c in range(num_classes):
        tp = np.sum((y_true == c) & (y_pred == c))
        fp = np.sum((y_true != c) & (y_pred == c))
        fn = np.sum((y_true == c) & (y_pred != c))
        prec = tp / (tp + fp + 1e-12)
        rec = tp / (tp + fn + 1e-12)
        f1 = 2 * prec * rec / (prec + rec + 1e-12)
        f1s.append(f1)
    return float(np.mean(f1s))

def macro_f1_multilabel(y_true: np.ndarray, y_pred_bin: np.ndarray) -> float:
    """
    y_true: [N, C] binary ground-truth
    y_pred_bin: [N, C] binary predictions after thresholding
    """
    N, C = y_true.shape
    f1s = []
    for c in range(C):
        yt = y_true[:, c]
        yp = y_pred_bin[:, c]
        tp = np.sum((yt == 1) & (yp == 1))
        fp = np.sum((yt == 0) & (yp == 1))
        fn = np.sum((yt == 1) & (yp == 0))
        prec = tp / (tp + fp + 1e-12)
        rec = tp / (tp + fn + 1e-12)
        f1 = 2 * prec * rec / (prec + rec + 1e-12)
        f1s.append(f1)
    return float(np.mean(f1s))

# ---------- Config ----------
@dataclass
class EnsembleConfig:
    """Serializable configuration for runtime ensemble fusion."""
    # model ids map to checkpoint dirs you pass at runtime
    model_ids: List[str]
    # linear weights for probability fusion; will be renormalized to sum to 1.0
    weights: Optional[List[float]] = None
    # for multilabel tasks
    thresholds: Optional[List[float]] = None  # per-class thresholds
    # optional: use "average" (prob avg), "weighted_vote" (argmax + vote), or "stacking" (if available)
    strategy: str = "average"

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)

    @staticmethod
    def load(path: str) -> "EnsembleConfig":
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        return EnsembleConfig(**d)

# ---------- Fusion ----------
class EnsembleFusion:
    """
    Combines per-model probabilities into final outputs.
    Supports:
      - Multiclass (softmax): average or weighted average; optional vote.
      - Multilabel (sigmoid): average/weighted + per-class thresholds.
    """

    def __init__(self, config: EnsembleConfig):
        self.config = config

    @staticmethod
    def _normalize_weights(num_models: int, weights: Optional[List[float]]) -> np.ndarray:
        if weights is None:
            return np.ones(num_models, dtype=float) / num_models
        w = np.array(weights, dtype=float)
        if w.shape[0] != num_models:
            raise ValueError(f"Weight length {w.shape[0]} != num_models {num_models}")
        w = np.clip(w, 0.0, None)
        s = w.sum()
        if s <= 0:
            return np.ones(num_models, dtype=float) / num_models
        return w / s

    # ---- Multiclass ----
    def fuse_multiclass(self, probs_list: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        """
        probs_list: list of [N, C] per-model probabilities
        Returns: (probs_fused [N, C], y_pred [N])
        """
        num_models = len(probs_list)
        if num_models == 0:
            raise ValueError("No model probabilities provided.")

        shapes = [p.shape for p in probs_list]
        if len(set(shapes)) != 1:
            raise ValueError(f"Inconsistent prob shapes: {shapes}")
        N, C = probs_list[0].shape

        W = self._normalize_weights(num_models, self.config.weights)

        if self.config.strategy in ("average", "weighted"):
            # weighted mean of probabilities
            stack = np.stack(probs_list, axis=0)  # [M, N, C]
            fused = np.tensordot(W, stack, axes=(0, 0))  # [N, C]
            y_pred = np.argmax(fused, axis=1)
            return fused, y_pred

        elif self.config.strategy == "weighted_vote":
            # argmax each model, weighted votes to class bins
            votes = np.zeros((N, C), dtype=float)
            for m, pm in enumerate(probs_list):
                labels = np.argmax(pm, axis=1)  # [N]
                for n in range(N):
                    votes[n, labels[n]] += W[m]
            # convert votes to one-hot & build fused probabilities by averaging only models that voted that class
            y_pred = np.argmax(votes, axis=1)
            # For interpretability, also create fused probs via weighted average
            stack = np.stack(probs_list, axis=0)
            fused = np.tensordot(W, stack, axes=(0, 0))
            return fused, y_pred

        elif self.config.strategy == "stacking":
            # Delegate to stacking runtime if available; fall back to weighted average
            try:
                from .stacking import StackingRuntime
                st = StackingRuntime.from_config(self.config)
                fused, y_pred = st.predict_multiclass(probs_list)
                return fused, y_pred
            except Exception:
                stack = np.stack(probs_list, axis=0)
                fused = np.tensordot(W, stack, axes=(0, 0))
                y_pred = np.argmax(fused, axis=1)
                return fused, y_pred
        else:
            raise ValueError(f"Unknown strategy: {self.config.strategy}")

    # ---- Multilabel ----
    def fuse_multilabel(self, probs_list: List[np.ndarray], thresholds: Optional[List[float]] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        probs_list: list of [N, C] sigmoid probs per model
        thresholds: optional per-class thresholds to override config
        Returns: (probs_fused [N, C], y_pred_bin [N, C])
        """
        num_models = len(probs_list)
        if num_models == 0:
            raise ValueError("No model probabilities provided.")

        shapes = [p.shape for p in probs_list]
        if len(set(shapes)) != 1:
            raise ValueError(f"Inconsistent prob shapes: {shapes}")
        N, C = probs_list[0].shape

        W = self._normalize_weights(num_models, self.config.weights)
        stack = np.stack(probs_list, axis=0)  # [M, N, C]
        fused = np.tensordot(W, stack, axes=(0, 0))  # [N, C]

        th = np.array(thresholds if thresholds is not None else (self.config.thresholds or [0.5]*C), dtype=float)
        if th.shape[0] != C:
            raise ValueError(f"Threshold length {th.shape[0]} != num classes {C}")

        y_bin = (fused >= th[None, :]).astype(int)
        return fused, y_bin

# ---------- Random search for weights ----------
def weight_search_random(
    *,
    task: str,
    probs_val_per_model: List[np.ndarray],
    y_val: np.ndarray,
    eval_fn: Optional[Callable[..., float]] = None,
    num_trials: int = 12,
    rng_seed: int = 13,
    thresholds: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """
    Random search on simplex-like weights (non-negative, normalized) to maximize macro-F1.

    task: "severity_multiclass" | "emotion_multilabel"
    probs_val_per_model: list of [N, C]
    y_val:
      - multiclass: [N] int labels
      - multilabel: [N, C] binary
    thresholds: required for multilabel evaluation (per-class). If None, 0.5 is used (or pass best grid).
    """
    M = len(probs_val_per_model)
    if M == 0:
        raise ValueError("No model probabilities provided.")
    N, C = probs_val_per_model[0].shape
    shapes = [p.shape for p in probs_val_per_model]
    if len(set(shapes)) != 1:
        raise ValueError(f"Inconsistent prob shapes: {shapes}")

    rng = np.random.RandomState(rng_seed)
    best = {"score": -1.0, "weights": [1.0/M]*M}

    for _ in range(num_trials):
        w = rng.rand(M).astype(float)
        w = w / (w.sum() + 1e-12)
        stack = np.stack(probs_val_per_model, axis=0)  # [M, N, C]
        fused = np.tensordot(w, stack, axes=(0, 0))    # [N, C]

        if task == "severity_multiclass":
            y_hat = np.argmax(fused, axis=1)
            score = macro_f1_multiclass(y_val, y_hat, num_classes=C)
        else:
            th = np.array(thresholds if thresholds is not None else [0.5]*C, dtype=float)
            y_bin = (fused >= th[None, :]).astype(int)
            score = macro_f1_multilabel(y_val, y_bin)

        if score > best["score"]:
            best = {"score": float(score), "weights": w.tolist()}

    return best
