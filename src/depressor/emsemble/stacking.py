# src/depressor/ensemble/stacking.py
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np

SKLEARN_ERR = (
    "Stacking requires scikit-learn. Install with:\n"
    "  pip install scikit-learn"
)

@dataclass
class StackingConfig:
    # placeholder for future serialization if needed
    pass

class StackingRuntime:
    """
    Lightweight meta-learner on top of per-model probabilities.
    Uses multinomial logistic regression for multiclass,
    and one-vs-rest logistic regression for multilabel.
    """
    def __init__(self, clf, is_multilabel: bool = False):
        self.clf = clf
        self.is_multilabel = is_multilabel

    @staticmethod
    def _require_sklearn():
        try:
            from sklearn.linear_model import LogisticRegression
            from sklearn.multiclass import OneVsRestClassifier
            return LogisticRegression, OneVsRestClassifier
        except Exception:
            raise ImportError(SKLEARN_ERR)

    @classmethod
    def fit_multiclass(cls, probs_val_per_model: List[np.ndarray], y_val: np.ndarray) -> "StackingRuntime":
        LogisticRegression, _ = cls._require_sklearn()
        X = np.concatenate(probs_val_per_model, axis=1)  # [N, M*C]
        clf = LogisticRegression(
            multi_class="multinomial",
            max_iter=200,
            class_weight=None,
            solver="lbfgs",
        )
        clf.fit(X, y_val)
        return cls(clf, is_multilabel=False)

    @classmethod
    def fit_multilabel(cls, probs_val_per_model: List[np.ndarray], Y_val: np.ndarray) -> "StackingRuntime":
        LogisticRegression, OneVsRestClassifier = cls._require_sklearn()
        X = np.concatenate(probs_val_per_model, axis=1)
        base = LogisticRegression(max_iter=200, solver="lbfgs")
        clf = OneVsRestClassifier(base)
        clf.fit(X, Y_val)
        return cls(clf, is_multilabel=True)

    def predict_multiclass(self, probs_list: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        X = np.concatenate(probs_list, axis=1)
        prob = self.clf.predict_proba(X)  # [N, C]
        y = np.argmax(prob, axis=1)
        return prob, y

    def predict_multilabel(self, probs_list: List[np.ndarray]) -> np.ndarray:
        X = np.concatenate(probs_list, axis=1)
        # decision_function may not exist for all solvers; use predict_proba if available
        if hasattr(self.clf, "predict_proba"):
            P = self.clf.predict_proba(X)  # list of [N,2] per class in OvR; sklearn stacks into array-of-lists
            # Convert to [N, C] prob for positive class
            if isinstance(P, list):
                pos = [p[:, 1] for p in P]
                return np.stack(pos, axis=1)
            else:
                # already [N, C] in some implementations
                return np.asarray(P)
        # fallback: decision_function + sigmoid
        D = self.clf.decision_function(X)  # [N, C]
        return 1 / (1 + np.exp(-D))

    # Optional bridge for EnsembleFusion "stacking" strategy
    @classmethod
    def from_config(cls, _cfg) -> "StackingRuntime":
        raise RuntimeError("Load a pre-fitted StackingRuntime in your runtime wiring.")
