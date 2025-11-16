# src/depressor/xai/faithfulness.py
from __future__ import annotations
from typing import List, Dict, Any, Tuple, Optional
import numpy as np

def deletion_curve(
    text: str,
    tokens: List[str],
    attributions: np.ndarray,
    predictor,
    task: str,
    class_index: Optional[int] = None,
    steps: int = 10,
    remove_token: str = "[MASK]",
) -> Dict[str, Any]:
    """
    Iteratively removes top-ranked tokens and tracks predicted probability for the explained class.
    Returns prob trajectory and indices removed.

    attributions: array of shape [T] (positive/negative scores).
    """
    T = len(tokens)
    if T == 0:
        return {"probs": [], "order": []}

    # Rank by absolute importance (high -> low)
    order = np.argsort(-np.abs(attributions))

    # Choose class to track
    p0 = predictor.predict_proba([" ".join(tokens)], task=task)[0]
    cls = int(np.argmax(p0)) if class_index is None else int(class_index)

    # Define cut points
    k_list = np.linspace(0, T, num=steps+1, dtype=int)  # 0..T
    probs = []
    for k in k_list:
        if k == 0:
            toks = tokens[:]
        else:
            mask = np.ones(T, dtype=bool)
            mask[order[:k]] = False
            toks = [tokens[i] if mask[i] else remove_token for i in range(T)]
        prob = predictor.predict_proba([" ".join(toks)], task=task)[0][cls]
        probs.append(float(prob))

    return {"class_index": cls, "probs": probs, "k_list": k_list.tolist(), "order": order.tolist()}

def deletion_auc(curve: Dict[str, Any]) -> float:
    """Compute normalized AUC (lower is better deletion faithfulness)."""
    probs = np.array(curve["probs"], dtype=float)
    k = np.array(curve["k_list"], dtype=float)
    if len(k) <= 1:
        return 0.0
    # Normalize x to [0,1] by fraction removed
    x = k / (k[-1] + 1e-12)
    # Trapezoidal AUC normalized to [0,1]
    auc = np.trapz(probs, x)
    # Also normalize probabilities by initial prob if > 0
    if probs[0] > 1e-12:
        auc /= probs[0]
    return float(np.clip(auc, 0.0, 1.5))
