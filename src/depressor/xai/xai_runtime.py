# src/depressor/xai/runtime.py
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple
import json
import os
import numpy as np

@dataclass
class XAIConfig:
    provider: str = "lime"          # "lime" | "shap"
    top_k: int = 20                 # how many tokens to keep in report visuals
    class_index: Optional[int] = None  # for multiclass: which class to explain; None=argmax
    normalize_attribution: bool = True # L1 normalize to sum=1 (abs weights)
    # SHAP-only options (ignored for LIME)
    shap_nsamples: str | int = "auto"
    shap_link: str = "identity"     # "identity" | "logit"

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)

    @staticmethod
    def load(path: str) -> "XAIConfig":
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        return XAIConfig(**d)

class XAIRuntime:
    """
    Thin wrapper exposing a single .explain() that returns token-level scores.
    It delegates to LIME (Phase-5) or SHAP (optional) while keeping a uniform schema.
    """
    def __init__(self, predictor, config: Optional[XAIConfig] = None):
        self.predictor = predictor
        self.cfg = config or XAIConfig()

        # Late import to avoid hard dependencies
        if self.cfg.provider == "lime":
            try:
                from ..explain.lime_explainer import LimeTextAttributor
            except Exception as e:
                raise ImportError(
                    "LIME provider selected but Phase-5 not available. "
                    "Ensure src/depressor/explain/lime_explainer.py exists."
                ) from e
            self._impl = LimeTextAttributor(self.predictor)
        elif self.cfg.provider == "shap":
            from .shap_explainer import ShapTextAttributor  # raises if shap missing
            self._impl = ShapTextAttributor(self.predictor,
                                            nsamples=self.cfg.shap_nsamples,
                                            link=self.cfg.shap_link)
        else:
            raise ValueError(f"Unknown provider: {self.cfg.provider}")

    def explain(
        self,
        text: str,
        task: str,
        class_index: Optional[int] = None,
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Returns:
          {
            "tokens": [t1,...,tN],
            "attr": [a1,...,aN],  # positive=pro, negative=contra
            "proba": [C] or [labels->prob] depending on predictor,
            "pred_idx": int or [binary] for multilabel,
            "meta": {...}
          }
        """
        ci = class_index if class_index is not None else self.cfg.class_index
        result = self._impl.explain(text=text, task=task, class_index=ci)
        tokens = result["tokens"]
        attr = np.asarray(result["attr"], dtype=float)

        if self.cfg.normalize_attribution:
            s = np.sum(np.abs(attr)) + 1e-12
            attr = attr / s

        # Keep top_k (by abs value) for compact downstream visuals
        k = self.cfg.top_k if max_tokens is None else max_tokens
        if k and len(attr) > k:
            idx = np.argsort(-np.abs(attr))[:k]
            idx = np.sort(idx)  # keep original order in text
            tokens = [tokens[i] for i in idx]
            attr = attr[idx]

        out = dict(result)
        out["tokens"] = tokens
        out["attr"] = attr.tolist()
        out["meta"] = {
            **result.get("meta", {}),
            "provider": self.cfg.provider,
            "top_k": k,
            "normalized": self.cfg.normalize_attribution,
        }
        return out
