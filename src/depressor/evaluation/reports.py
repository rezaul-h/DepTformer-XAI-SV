# src/depressor/inference/ensemble_runtime.py
from __future__ import annotations
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from ..ensemble.fusion import EnsembleFusion, EnsembleConfig

class EnsembleRuntime:
    """
    Thin runtime that holds an EnsembleFusion and exposes simple helpers
    your Predictor can delegate to.
    """
    def __init__(self, config: EnsembleConfig):
        self.config = config
        self.fuser = EnsembleFusion(config)

    def multiclass(self, probs_per_model: List[np.ndarray]) -> Dict[str, Any]:
        fused, y = self.fuser.fuse_multiclass(probs_per_model)
        return {"proba": fused, "y_pred": y}

    def multilabel(self, probs_per_model: List[np.ndarray], thresholds: Optional[List[float]] = None) -> Dict[str, Any]:
        fused, yb = self.fuser.fuse_multilabel(probs_per_model, thresholds=thresholds)
        return {"proba": fused, "y_pred_bin": yb}

    @staticmethod
    def load_config(path: str) -> EnsembleConfig:
        return EnsembleConfig.load(path)
